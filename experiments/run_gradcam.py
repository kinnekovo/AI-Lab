"""Analyze four completed CIFAR-10 models without training or changing their runs."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets

from src.data import CLASS_NAMES, build_test_dataset
from src.interpretability import CASE_NAMES, gradcam, select_cases
from src.model import build_model


RUNS = {
    "m0": ("baseline_cnn", Path("outputs/optimization/a3/t3")),
    "m1": ("cbam_cnn", Path("outputs/attention-manual/m1")),
    "m2": ("transformer_cnn", Path("outputs/attention-manual/m2")),
    "r2": ("resnet18", Path("outputs/resnet/r2")),
}
CASE_TITLES = {
    "all_correct": "All correct",
    "m0_wrong_m2_correct": "M0 wrong, M2 correct",
    "m2_wrong_r2_correct": "M2 wrong, R2 correct",
    "all_wrong": "All wrong (cat/dog priority)",
}
LAYER_DESCRIPTIONS = {
    "m0": "features[2][3] (last CNN block's second conv, before pooling)",
    "m1": "features[2][3] (last CBAM block's second conv, before CBAM and pooling)",
    "m2": "features[2][3] (last CNN block's second conv, before Transformer tokens)",
    "r2": "backbone.layer4[-1].conv1 (first conv in final ResNet residual block)",
}


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def predict_full(model, dataset, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    predictions, confidences = [], []
    model.eval()
    with torch.inference_mode():
        for images, _ in loader:
            probabilities = model(images.to(device, non_blocking=True)).softmax(1)
            confidence, prediction = probabilities.max(1)
            predictions.append(prediction.cpu().numpy())
            confidences.append(confidence.cpu().numpy())
    return np.concatenate(predictions), np.concatenate(confidences)


def load_run(key, name, path, device, data_dir):
    for filename in ("best_model.pt", "run_config.json", "data_metadata.json", "test_metrics.json"):
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    config = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
    meta = json.loads((path / "data_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((path / "test_metrics.json").read_text(encoding="utf-8"))
    if config["model_name"] != name or tuple(meta["classes"]) != CLASS_NAMES:
        raise ValueError(f"{key}: incompatible model or class order")
    if key == "r2" and not (config.get("pretrained") and config.get("pretrained_verified")):
        raise ValueError("R2 is not a verified pretrained run")
    model = build_model(name, pretrained=False)
    checkpoint = torch.load(path / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    size = int(meta.get("input_size", 32))
    dataset = build_test_dataset(data_dir, size, meta["mean"], meta["std"])
    return dict(model=model, dataset=dataset, config=config, metadata=meta,
                metrics=metrics, path=path, checkpoint_epoch=int(checkpoint["epoch"]))


def check_predictions(labels, predictions, runs):
    for key, pred in predictions.items():
        matrix = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
        expected = np.asarray(runs[key]["metrics"]["confusion_matrix"])
        if not np.array_equal(matrix, expected):
            raise ValueError(f"{key}: recomputed test confusion matrix differs from saved evaluation")


def confusion_rows(labels, predictions, confidences):
    rows = []
    for key, pred in predictions.items():
        matrix = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
        pairs = [(int(matrix[true, guess]), true, guess) for true in range(10)
                 for guess in range(10) if true != guess and matrix[true, guess] > 0]
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        for rank, (count, true, guess) in enumerate(pairs[:5], 1):
            indices = np.flatnonzero((labels == true) & (pred == guess))
            # Highest-confidence error is a concrete, reproducible example of this pair.
            example = int(indices[np.argmax(confidences[key][indices])])
            rows.append(dict(model=key.upper(), rank=rank, true_class=CLASS_NAMES[true],
                             predicted_class=CLASS_NAMES[guess], count=count,
                             example_index=example,
                             example_prediction_confidence=float(confidences[key][example])))
    return rows


def render_figure(selected, labels, predictions, confidences, cams, raw, output_path):
    fig, axes = plt.subplots(4, 5, figsize=(13.5, 11), squeeze=False)
    display_size = (128, 128)
    for row, case in enumerate(CASE_NAMES):
        index = selected[case]
        original = Image.fromarray(raw.data[index]).resize(display_size, Image.Resampling.BILINEAR)
        pixels = np.asarray(original) / 255.0
        axes[row, 0].imshow(pixels)
        axes[row, 0].set_title(f"Original | true: {CLASS_NAMES[labels[index]]}\n#{index} · {CASE_TITLES[case]}", fontsize=9)
        for column, key in enumerate(RUNS, 1):
            ax = axes[row, column]
            ax.imshow(pixels)
            ax.imshow(Image.fromarray(np.uint8(cams[case][key] * 255)).resize(display_size,
                      Image.Resampling.BILINEAR), cmap="turbo", vmin=0, vmax=255, alpha=0.42)
            predicted = CLASS_NAMES[predictions[key][index]]
            marker = "✓" if predictions[key][index] == labels[index] else "✗"
            ax.set_title(f"{key.upper()} {marker} | {predicted} {confidences[key][index]:.1%}", fontsize=9)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.text(0.5, 0.005, "All heatmaps target the true class · turbo colormap · opacity 0.42", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=1.4)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def analyze(data_dir: Path, output_dir: Path, device: str, seed: int, batch_size: int):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Analysis output already exists: {output_dir}")
    hardware = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                            "cpu" if device == "auto" else device)
    runs = {key: load_run(key, *spec, hardware, data_dir) for key, spec in RUNS.items()}
    raw = datasets.CIFAR10(root=str(data_dir), train=False, download=False)
    labels = np.asarray(raw.targets)
    predictions, confidences = {}, {}
    for key, run in runs.items():
        pred, confidence = predict_full(run["model"], run["dataset"], hardware, batch_size)
        predictions[key], confidences[key] = pred, confidence
        print(f"{key.upper()}: {np.mean(pred == labels):.2%} test accuracy; checked against saved confusion matrix", flush=True)
    check_predictions(labels, predictions, runs)
    selected, candidate_counts = select_cases(labels, predictions, seed)
    cams, sample_rows = {}, []
    for case, index in selected.items():
        cams[case] = {}
        for key, run in runs.items():
            image, target = run["dataset"][index]
            if target != labels[index]:
                raise ValueError("Test indices are not aligned")
            target_layer = (run["model"].backbone.layer4[-1].conv1 if key == "r2"
                            else run["model"].gradcam_target_layer)
            cams[case][key] = gradcam(run["model"], image[None].to(hardware),
                                     int(target), target_layer)
            sample_rows.append(dict(case=case, test_index=index, true_class=CLASS_NAMES[target],
                                    model=key.upper(), predicted_class=CLASS_NAMES[predictions[key][index]],
                                    prediction_confidence=float(confidences[key][index]),
                                    correct=bool(predictions[key][index] == target),
                                    gradcam_target_class=CLASS_NAMES[target],
                                    target_layer=LAYER_DESCRIPTIONS[key],
                                    input_size=run["metadata"].get("input_size", 32),
                                    cam_max=float(cams[case][key].max())))
        print(f"{case}: test index {index}, true {CLASS_NAMES[labels[index]]}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "selected_predictions.csv", sample_rows, list(sample_rows[0]))
    confusion = confusion_rows(labels, predictions, confidences)
    write_csv(output_dir / "confusion_summary.csv", confusion, list(confusion[0]))
    render_figure(selected, labels, predictions, confidences, cams, raw,
                  output_dir / "gradcam_comparison.png")
    provenance = dict(seed=seed, device=str(hardware), data_dir=str(data_dir.resolve()),
                      selection_rule="uniform seeded choice among prediction-defined candidates; cat/dog true class preferred for all_wrong",
                      selected_test_indices=selected, candidate_counts=candidate_counts,
                      gradcam_target="true class", colormap="turbo", overlay_alpha=0.42,
                      display_size=128,
                      runs={key: dict(path=str(run["path"].resolve()), model=run["config"]["model_name"],
                                      best_epoch=run["checkpoint_epoch"], input_size=run["metadata"].get("input_size", 32),
                                      normalization=run["metadata"].get("normalization", "cifar_train"),
                                      mean=run["metadata"]["mean"], std=run["metadata"]["std"],
                                      target_layer=LAYER_DESCRIPTIONS[key]) for key, run in runs.items()})
    (output_dir / "analysis_config.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/interpretability"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    print(f"Saved analysis to {analyze(args.data_dir, args.output_dir, args.device, args.seed, args.batch_size)}")


if __name__ == "__main__":
    main()
