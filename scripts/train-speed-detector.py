"""Train a compact detector without touching the frozen WebWild v3 final set."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import onnxruntime as ort
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif"}


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--calibration", type=Path, action="append", required=True)
    parser.add_argument("--development", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--teacher-cache", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=323)
    return parser.parse_args()


def records(roots):
    found = []
    seen = set()
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            relative = path.relative_to(root).parts
            label_index = next((i for i, part in enumerate(relative) if part in {"ai", "real"}), None)
            if label_index is None:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            label = 1.0 if relative[label_index] == "ai" else 0.0
            match = re.search(r"generator-([a-z0-9]+)", path.name.lower())
            domain = match.group(1) if match else (
                relative[label_index + 1] if len(relative) > label_index + 2 else relative[label_index]
            )
            found.append((path, label, domain, digest))
    return found


class Images(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label, domain, _ = self.rows[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            return self.transform(image), torch.tensor(label), domain, self.rows[index][3]


def transforms(input_size):
    train = T.Compose([
        T.RandomResizedCrop(input_size, scale=(0.68, 1.0), ratio=(0.86, 1.16), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.16, 0.16, 0.14, 0.025)], p=0.75),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.2, 1.1))], p=0.2),
        T.RandomRotation(3, interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.12, scale=(0.01, 0.07), ratio=(0.4, 2.5), value="random"),
    ])
    exact = T.Compose([
        T.Resize(round(input_size / 0.875), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(input_size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    return train, exact


def infer(model, loader, device):
    logits, labels, domains = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, batch_labels, batch_domains, _digests in loader:
            logits.extend(model(images.to(device)).squeeze(1).cpu().tolist())
            labels.extend(batch_labels.tolist())
            domains.extend(batch_domains)
    return np.asarray(logits), np.asarray(labels), np.asarray(domains)


def metric(logits, labels, domains, threshold):
    scores = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
    predicted = scores >= threshold
    ai = labels == 1
    real = ~ai
    ai_recall = float(predicted[ai].mean())
    real_recall = float((~predicted[real]).mean())
    per_domain = []
    for domain in sorted(set(domains.tolist())):
        mask = domains == domain
        per_domain.append({
            "domain": domain,
            "label": "ai" if labels[mask][0] else "real",
            "recall": float((predicted[mask] == labels[mask].astype(bool)).mean()),
            "total": int(mask.sum()),
        })
    return {
        "threshold": float(threshold),
        "balancedAccuracy": (ai_recall + real_recall) / 2,
        "aiRecall": ai_recall,
        "realRecall": real_recall,
        "minimumDomainRecall": min(row["recall"] for row in per_domain),
        "domains": per_domain,
    }


def choose_threshold(logits, labels, domains):
    scores = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
    ordered = np.unique(scores)
    thresholds = np.concatenate(([0.001], (ordered[:-1] + ordered[1:]) / 2, [0.999]))
    candidates = [metric(logits, labels, domains, threshold) for threshold in thresholds]
    eligible = [row for row in candidates if row["realRecall"] >= 0.9]
    return max(eligible or candidates, key=lambda row: (row["balancedAccuracy"], row["minimumDomainRecall"]))


def load_teacher_scores(rows, model_path, cache_path):
    if not model_path:
        return None
    if cache_path and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return dict(zip(cached["digests"].tolist(), cached["scores"].tolist()))
    teacher_transform = T.Compose([
        T.Resize(440, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(384),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    loader = DataLoader(Images(rows, teacher_transform), batch_size=32, shuffle=False, num_workers=0)
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    digests, scores = [], []
    for index, (images, _labels, _domains, batch_digests) in enumerate(loader):
        logits = session.run(["logits"], {"pixel_values": images.numpy()})[0].reshape(-1)
        scores.extend((1 / (1 + np.exp(-np.clip(logits, -30, 30)))).tolist())
        digests.extend(batch_digests)
        if index % 10 == 0:
            print(f"teacher {len(digests)}/{len(rows)}", flush=True)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, digests=np.asarray(digests), scores=np.asarray(scores, dtype=np.float32))
    return dict(zip(digests, scores))


def main():
    args = arguments()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device("cpu")

    train_rows = records(args.train)
    calibration_rows = records(args.calibration)
    development_rows = records(args.development)
    split_hashes = [set(row[3] for row in split) for split in (train_rows, calibration_rows, development_rows)]
    if split_hashes[0] & split_hashes[1] or split_hashes[0] & split_hashes[2] or split_hashes[1] & split_hashes[2]:
        raise RuntimeError("Exact image overlap found across train/calibration/development roles")

    train_transform, exact_transform = transforms(args.input_size)
    teacher_scores = load_teacher_scores(train_rows, args.teacher, args.teacher_cache)
    sample_weights = [
        4.0 if row[2] == "adm" else 2.0 if row[2] == "biggan" else 1.5 if row[2] == "midjourney" else 1.0
        for row in train_rows
    ]
    sampler = WeightedRandomSampler(sample_weights, len(train_rows), replacement=True, generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(Images(train_rows, train_transform), batch_size=args.batch_size, sampler=sampler, num_workers=0)
    calibration_loader = DataLoader(Images(calibration_rows, exact_transform), batch_size=args.batch_size, shuffle=False, num_workers=0)
    development_loader = DataLoader(Images(development_rows, exact_transform), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    if args.resume and (args.output / "best.pt").exists():
        model.load_state_dict(torch.load(args.output / "best.pt", map_location="cpu", weights_only=True))
    model.to(device)
    loss_function = nn.BCEWithLogitsLoss()
    history = []
    best = None
    args.output.mkdir(parents=True, exist_ok=True)

    optimizer = None
    for epoch in range(args.epochs):
        frozen = epoch == 0 and not args.resume
        for parameter in model.features.parameters():
            parameter.requires_grad = not frozen
        if optimizer is None or epoch == 1:
            optimizer = torch.optim.AdamW(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                lr=1e-3 if frozen else 3.5e-4,
                weight_decay=0.01,
            )
        model.train()
        losses = []
        for images, labels, _domains, digests in train_loader:
            logits = model(images.to(device)).squeeze(1)
            targets = labels.to(device)
            if teacher_scores is not None:
                teacher_targets = torch.tensor([teacher_scores[digest] for digest in digests], dtype=torch.float32, device=device)
                targets = 0.25 * targets + 0.75 * teacher_targets
            loss = loss_function(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        calibration = infer(model, calibration_loader, device)
        threshold = choose_threshold(*calibration)
        development = metric(*infer(model, development_loader, device), threshold["threshold"])
        objective = min(threshold["balancedAccuracy"], development["balancedAccuracy"])
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "objective": objective, "calibration": threshold, "development": development}
        history.append(row)
        print(json.dumps({
            "epoch": epoch + 1,
            "loss": round(row["loss"], 4),
            "calibration": round(threshold["balancedAccuracy"], 4),
            "development": round(development["balancedAccuracy"], 4),
            "aiRecall": round(development["aiRecall"], 4),
            "realRecall": round(development["realRecall"], 4),
        }), flush=True)
        rank = (objective, development["minimumDomainRecall"], development["aiRecall"])
        if best is None or rank > best[0]:
            best = (rank, row)
            torch.save(model.state_dict(), args.output / "best.pt")

    model.load_state_dict(torch.load(args.output / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    onnx_path = args.output / "model.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, args.input_size, args.input_size),),
        onnx_path,
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    report = {
        "seed": args.seed,
        "architecture": "torchvision/mobilenet_v3_small",
        "inputSize": args.input_size,
        "trainingImages": len(train_rows),
        "calibrationImages": len(calibration_rows),
        "developmentImages": len(development_rows),
        "exactCrossSplitOverlap": 0,
        "distilledFrom": str(args.teacher) if args.teacher else None,
        "selected": best[1],
        "history": history,
        "modelBytes": onnx_path.stat().st_size,
        "modelSha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
    }
    (args.output / "training-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": report["selected"], "modelSha256": report["modelSha256"], "modelBytes": report["modelBytes"]}, indent=2))


if __name__ == "__main__":
    main()
