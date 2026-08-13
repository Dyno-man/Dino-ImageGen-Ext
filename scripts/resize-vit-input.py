"""Resize Proofmark's ViT input and interpolate its learned positional grid."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def resize_grid_bilinear(grid, target_size):
    source_size = grid.shape[0]
    coordinates = np.linspace(0, source_size - 1, target_size, dtype=np.float32)
    low = np.floor(coordinates).astype(np.int64)
    high = np.minimum(low + 1, source_size - 1)
    fraction = coordinates - low
    horizontal = grid[:, low] * (1 - fraction)[None, :, None] + grid[:, high] * fraction[None, :, None]
    return horizontal[low] * (1 - fraction)[:, None, None] + horizontal[high] * fraction[:, None, None]


parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--size", type=int, default=224)
args = parser.parse_args()
if args.size % 16:
    raise ValueError("ViT input size must be divisible by the 16px patch size")

model = onnx.load(args.source)
input_shape = model.graph.input[0].type.tensor_type.shape.dim
input_shape[2].dim_value = args.size
input_shape[3].dim_value = args.size

for index, initializer in enumerate(model.graph.initializer):
    if initializer.name != "vit.pos_embed":
        continue
    position = numpy_helper.to_array(initializer)
    class_token = position[:, :1]
    patch_grid = position[:, 1:].reshape(24, 24, position.shape[-1])
    resized = resize_grid_bilinear(patch_grid, args.size // 16)
    value = np.concatenate([class_token, resized.reshape(1, -1, position.shape[-1])], axis=1).astype(position.dtype)
    model.graph.initializer[index].CopyFrom(numpy_helper.from_array(value, initializer.name))
    break
else:
    raise RuntimeError("vit.pos_embed initializer was not found")

del model.graph.value_info[:]
onnx.checker.check_model(model)
args.output.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, args.output)
print(f"Wrote {args.output} with {args.size}x{args.size} input and {value.shape[1]} tokens")
