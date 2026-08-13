"""Export a shallower Community Forensics ViT for speed experiments."""

import argparse
from pathlib import Path

import timm
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file


class Detector(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False)
        self.vit.head = nn.Linear(384, 1)
        self.depth = depth

    def truncate(self):
        self.vit.blocks = self.vit.blocks[:self.depth]

    def forward(self, pixel_values):
        return self.vit(pixel_values)


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--depth", type=int, required=True)
args = parser.parse_args()

model = Detector(args.depth).eval()
model.load_state_dict(load_file(args.checkpoint), strict=True)
model.truncate()
args.output.parent.mkdir(parents=True, exist_ok=True)
fp32 = args.output.with_name("model_fp32.onnx")
torch.onnx.export(
    model,
    (torch.zeros(1, 3, 384, 384),),
    fp32,
    input_names=["pixel_values"],
    output_names=["logits"],
    dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=18,
    dynamo=False,
)
quantize_dynamic(fp32, args.output, op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8, per_channel=True)
fp32.unlink()
print(args.output)
