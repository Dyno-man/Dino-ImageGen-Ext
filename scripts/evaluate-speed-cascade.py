"""Evaluate a compact model and its confidence cascade on non-final data."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torchvision.transforms as T
from PIL import Image, ImageOps


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif"}


def rows(root):
    output = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUFFIXES:
            continue
        relative = path.relative_to(root).parts
        index = next((i for i, part in enumerate(relative) if part in {"ai", "real"}), None)
        if index is None:
            continue
        match = re.search(r"generator-([a-z0-9]+)", path.name.lower())
        domain = match.group(1) if match else (relative[index + 1] if len(relative) > index + 2 else relative[index])
        output.append((path, 1 if relative[index] == "ai" else 0, domain))
    return output


def predict(model, records, size, resize):
    transform = T.Compose([
        T.Resize(resize, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    scores = []
    for cursor in range(0, len(records), 16):
        images = []
        for path, _label, _domain in records[cursor:cursor + 16]:
            with Image.open(path) as source:
                images.append(transform(ImageOps.exif_transpose(source).convert("RGB")).numpy())
        logits = session.run(["logits"], {"pixel_values": np.stack(images)})[0].reshape(-1)
        scores.extend((1 / (1 + np.exp(-np.clip(logits, -30, 30)))).tolist())
        if cursor % 320 == 0:
            print(f"{model.name}: {min(cursor + 16, len(records))}/{len(records)}", flush=True)
    return np.asarray(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = rows(args.data)
    labels = np.asarray([row[1] for row in records]).astype(bool)
    student = predict(args.student, records, 224, 256)
    teacher = predict(args.teacher, records, 384, 440)

    best_student = None
    for threshold in np.unique(student):
        prediction = student >= threshold
        ai = prediction[labels].mean()
        real = (~prediction[~labels]).mean()
        candidate = ((ai + real) / 2, float(threshold), float(ai), float(real))
        if best_student is None or candidate > best_student:
            best_student = candidate

    teacher_threshold = 0.020887045509173325
    teacher_prediction = teacher >= teacher_threshold
    cascades = []
    threshold = best_student[1]
    for margin in np.linspace(0.02, 0.48, 47):
        confident = np.abs(student - threshold) >= margin
        prediction = np.where(confident, student >= threshold, teacher_prediction)
        ai = prediction[labels].mean()
        real = (~prediction[~labels]).mean()
        cascades.append({
            "margin": float(margin),
            "studentCoverage": float(confident.mean()),
            "fallbackRate": float((~confident).mean()),
            "balancedAccuracy": float((ai + real) / 2),
            "aiRecall": float(ai),
            "realRecall": float(real),
            "estimatedBrowserMs": float(38.6 + (~confident).mean() * 172.0),
        })
    report = {
        "images": len(records),
        "student": {"balancedAccuracy": best_student[0], "threshold": best_student[1], "aiRecall": best_student[2], "realRecall": best_student[3]},
        "teacher": {
            "balancedAccuracy": float((teacher_prediction[labels].mean() + (~teacher_prediction[~labels]).mean()) / 2),
            "aiRecall": float(teacher_prediction[labels].mean()),
            "realRecall": float((~teacher_prediction[~labels]).mean()),
        },
        "cascades": cascades,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
