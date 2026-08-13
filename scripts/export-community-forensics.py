"""Reproduce Proofmark's browser ONNX file from the official CommFor checkpoint."""

import argparse
import hashlib
from pathlib import Path

import timm
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file


SOURCE_SHA256 = "b89f36275f3bf5e2b040eee36597a8f19db051bff9a473a9cf7b2466284fb387"


class ViTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model(
            "vit_small_patch16_384.augreg_in21k_ft_in1k",
            pretrained=False,
        )
        self.vit.head = nn.Linear(384, 1, bias=True)

    def forward(self, pixel_values):
        return self.vit(pixel_values)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path, help="Official model.safetensors file")
parser.add_argument("output", type=Path, help="Destination model_quantized.onnx")
args = parser.parse_args()

source_digest = sha256(args.checkpoint)
if source_digest != SOURCE_SHA256:
    raise RuntimeError(f"Checkpoint checksum mismatch: {source_digest}")

model = ViTClassifier().eval()
missing, unexpected = model.load_state_dict(load_file(args.checkpoint), strict=False)
if missing or unexpected:
    raise RuntimeError(f"Checkpoint mismatch. Missing={missing}; unexpected={unexpected}")

args.output.parent.mkdir(parents=True, exist_ok=True)
full_precision = args.output.with_name("model_fp32.onnx")
dummy = torch.zeros(1, 3, 384, 384, dtype=torch.float32)
torch.onnx.export(
    model,
    (dummy,),
    full_precision,
    input_names=["pixel_values"],
    output_names=["logits"],
    dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=18,
    dynamo=False,
)

# Keep Conv in fp32 because ONNX Runtime Web does not implement ConvInteger.
quantize_dynamic(
    full_precision,
    args.output,
    op_types_to_quantize=["MatMul"],
    weight_type=QuantType.QInt8,
    per_channel=True,
)
full_precision.unlink()
print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)")
print(f"SHA-256 {sha256(args.output)}")
