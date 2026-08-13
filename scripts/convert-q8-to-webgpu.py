"""Create WebGPU-friendly FP32/FP16 graphs from Proofmark's locked Q8 graph.

The learned quantized weights are dequantized in place. The architecture, inputs,
head, and preprocessing remain unchanged; only the execution representation differs.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxconverter_common import float16


def consumers(graph):
    output = {}
    for node in graph.node:
        for name in node.input:
            output.setdefault(name, []).append(node)
    return output


def only_consumer(index, value, op_type):
    nodes = index.get(value, [])
    if len(nodes) != 1 or nodes[0].op_type != op_type:
        raise RuntimeError(f"Expected one {op_type} consumer for {value}; received {[node.op_type for node in nodes]}")
    return nodes[0]


def convert(source, fp32_path, fp16_path):
    model = onnx.load(source)
    graph = model.graph
    initializers = {value.name: value for value in graph.initializer}
    producer = {output: node for node in graph.node for output in node.output}
    index = consumers(graph)
    remove = set()
    replacements = {}
    converted = 0

    for node in list(graph.node):
        if node.op_type != "MatMulInteger":
            continue
        activation_quantizer = producer.get(node.input[0])
        if not activation_quantizer or activation_quantizer.op_type != "DynamicQuantizeLinear":
            raise RuntimeError(f"Unsupported activation quantizer for {node.name}")
        quantized_weight = numpy_helper.to_array(initializers[node.input[1]]).astype(np.float32)
        weight_zero_point = numpy_helper.to_array(initializers[node.input[3]]).astype(np.float32)
        weight_scale_name = node.input[1].removesuffix("_quantized") + "_scale"
        weight_scale = numpy_helper.to_array(initializers[weight_scale_name]).astype(np.float32)
        weight = (quantized_weight - weight_zero_point) * weight_scale
        weight_name = node.input[1] + "_webgpu_fp32"
        graph.initializer.append(numpy_helper.from_array(weight, weight_name))

        cast = only_consumer(index, node.output[0], "Cast")
        scale_mul = only_consumer(index, cast.output[0], "Mul")
        replacements[id(node)] = helper.make_node(
            "MatMul",
            [activation_quantizer.input[0], weight_name],
            [scale_mul.output[0]],
            name=node.name.removesuffix("_quant") + "_webgpu",
        )
        remove.update({id(node), id(cast), id(scale_mul)})
        converted += 1

    retained = []
    for node in graph.node:
        if id(node) in replacements:
            retained.append(replacements[id(node)])
        elif id(node) not in remove:
            retained.append(node)
    del graph.node[:]
    graph.node.extend(retained)
    onnx.checker.check_model(model)
    onnx.save(model, fp32_path)

    model_fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=False,
    )
    # ORT infers intermediate types itself. Removing converter-generated value
    # annotations avoids stale fp16 annotations on explicit Cast-to-fp32 nodes.
    del model_fp16.graph.value_info[:]
    onnx.checker.check_model(model_fp16)
    onnx.save(model_fp16, fp16_path)
    print(f"Converted {converted} dynamically quantized MatMul nodes")
    print(f"FP32: {fp32_path} ({fp32_path.stat().st_size} bytes)")
    print(f"FP16: {fp16_path} ({fp16_path.stat().st_size} bytes)")


parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("fp32", type=Path)
parser.add_argument("fp16", type=Path)
args = parser.parse_args()
args.fp32.parent.mkdir(parents=True, exist_ok=True)
args.fp16.parent.mkdir(parents=True, exist_ok=True)
convert(args.source, args.fp32, args.fp16)
