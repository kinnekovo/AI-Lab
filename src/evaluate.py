import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F


@torch.inference_mode()
def evaluate(model, loader, device, class_names, output_dir: Path, max_errors: int = 24):
    model.eval()
    n = len(class_names)
    confusion = torch.zeros((n, n), dtype=torch.int64)
    total_loss = 0.0
    errors = []
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True))
        total_loss += F.cross_entropy(logits, targets.to(device, non_blocking=True), reduction="sum").item()
        predictions = logits.argmax(1).cpu()
        confusion += torch.bincount(targets * n + predictions, minlength=n*n).reshape(n, n)
        if len(errors) < max_errors:
            probabilities = logits.softmax(1).max(1).values.cpu()
            for image, true, pred, confidence in zip(images, targets, predictions, probabilities):
                if true != pred:
                    errors.append((image.clone(), int(true), int(pred), float(confidence)))
                    if len(errors) == max_errors:
                        break
    rows = confusion.sum(1)
    per_class = (confusion.diag().double() / rows.clamp_min(1)).tolist()
    results = {"total_accuracy": confusion.diag().sum().item() / confusion.sum().item(),
               "test_loss": total_loss / confusion.sum().item(),
               "per_class_accuracy": dict(zip(class_names, per_class)),
               "class_counts": dict(zip(class_names, rows.tolist())),
               "confusion_matrix": confusion.tolist()}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred", *class_names])
        for name, row in zip(class_names, confusion.tolist()):
            writer.writerow([name, *row])
    with (output_dir / "misclassified.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_in_gallery", "true", "predicted", "prediction_confidence"])
        for i, (_, true, pred, confidence) in enumerate(errors):
            writer.writerow([i, class_names[true], class_names[pred], confidence])
    return results, errors
