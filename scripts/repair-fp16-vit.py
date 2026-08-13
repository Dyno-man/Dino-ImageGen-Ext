"""Repair scalar attention casts left as FP32 by generic ONNX FP16 conversion."""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()

model = onnx.load(args.source)
repaired = 0
for node in model.graph.node:
    if node.op_type != "Cast" or "/attn/Cast" not in node.name:
        continue
    for attribute in node.attribute:
        if attribute.name == "to" and helper.get_attribute_value(attribute) == TensorProto.FLOAT:
            attribute.i = TensorProto.FLOAT16
            repaired += 1

live = {output.name for output in model.graph.output}
retained_reversed = []
for node in reversed(model.graph.node):
    if not any(output in live for output in node.output):
        continue
    retained_reversed.append(node)
    live.update(node.input)
retained = list(reversed(retained_reversed))
removed = len(model.graph.node) - len(retained)
del model.graph.node[:]
model.graph.node.extend(retained)

onnx.checker.check_model(model)
onnx.save(model, args.output)
print(f"Repaired {repaired} attention scalar casts and removed {removed} orphan quantizers in {args.output}")
