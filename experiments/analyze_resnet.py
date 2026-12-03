"""Summarize completed R0-R2 runs without changing their saved results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.analyze_attention import load_run, plot_results
from src.complexity import FLOP_CONVENTION, profile_model
from src.data import IMAGENET_MEAN, IMAGENET_STD
from src.model import build_model


def validate_runs(runs):
    r0, r1, r2 = (runs[name] for name in ("r0", "r1", "r2"))
    c0, c1, c2 = (run["config"] for run in (r0, r1, r2))
    if not (c0["model_name"] == "transformer_cnn" and c0["augmentation"] == "a3"
            and c0["cosine"] and c0["label_smoothing"] and c0["smoothing_epsilon"] == 0.05
            and c0["epochs"] == 30):
        raise ValueError("R0 must reuse the completed M2 with T3 training strategy")
    shared = ("seed", "val_per_class", "batch_size", "epochs", "learning_rate", "weight_decay",
              "num_workers", "augmentation", "cosine", "label_smoothing", "smoothing_epsilon",
              "t_max", "eta_min", "device", "input_size", "normalization", "model_name")
    if any(c1[key] != c2[key] for key in shared):
        raise ValueError("R1/R2 differ in a control other than pretrained initialization")
    if (c1["model_name"] != "resnet18" or c1["input_size"] != 128 or
            c1["normalization"] != "imagenet" or c1["pretrained"] or not c2["pretrained"] or
            c1["epochs"] != 30 or c1["augmentation"] != "a3" or not c1["cosine"] or
            not c1["label_smoothing"] or c1["smoothing_epsilon"] != 0.05):
        raise ValueError("R1/R2 do not match the planned ResNet-18 experiment")
    if c1["augmentation_parameters"] != c2["augmentation_parameters"]:
        raise ValueError("R1/R2 use different augmentation parameters")
    if (c2.get("pretrained_weights_name") is None or not c2.get("pretrained_verified") or
            c1.get("pretrained_weights_name") is not None or c1.get("pretrained_verified")):
        raise ValueError("R2 pretrained loading was not verified")
    for run in (r1, r2):
        if any(run["config"][key] != c0[key] for key in
               ("seed", "val_per_class", "epochs", "weight_decay", "augmentation", "cosine",
                "label_smoothing", "smoothing_epsilon", "t_max", "eta_min", "device")):
            raise ValueError("R0 and ResNet runs differ in a shared training control")
        if any(not np.array_equal(run["split"][j], r0["split"][j]) for j in (0, 1)):
            raise ValueError("Train/validation split differs from R0")
        if run["config"]["augmentation_parameters"] != c0["augmentation_parameters"]:
            raise ValueError("Data augmentation differs from R0")
        if not np.allclose(run["metadata"]["mean"], IMAGENET_MEAN) or not np.allclose(run["metadata"]["std"], IMAGENET_STD):
            raise ValueError("ResNet run does not use ImageNet normalization")
        if run["metadata"].get("input_size") != 128 or run["metadata"].get("normalization") != "imagenet":
            raise ValueError("ResNet data pipeline does not match its 128x128 ImageNet configuration")


def analyze(r0_dir: Path, output_root: Path):
    paths = {"r0": r0_dir, "r1": output_root / "r1", "r2": output_root / "r2"}
    runs = {name: load_run(path, name) for name, path in paths.items()}
    validate_runs(runs)
    out = output_root / "analysis"
    if (out / "resnet_comparison.csv").exists():
        raise FileExistsError(f"ResNet analysis already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, run in runs.items():
        config = run["config"]
        input_size = config.get("input_size", 32)
        model = build_model(config["model_name"], pretrained=False)
        parameters, flops = profile_model(model, input_size)
        best = max(run["history"], key=lambda row: float(row["val_accuracy"]))
        rows.append({"experiment": name.upper(), "model": config["model_name"],
                     "initialization": "ImageNet pretrained" if name == "r2" else "random",
                     "input_size": input_size, "normalization": config.get("normalization", "cifar_train"),
                     "learning_rate": config["learning_rate"],
                     "best_epoch": int(best["epoch"]),
                     "best_val_accuracy": float(best["val_accuracy"]),
                     "test_accuracy": run["metrics"]["total_accuracy"],
                     "test_loss": run["metrics"]["test_loss"],
                     "trainable_parameters": parameters, "forward_flops": flops,
                     "train_seconds": sum(float(row["epoch_seconds"]) for row in run["history"]),
                     "delta_test_vs_r0_pp": 0.0, "delta_test_vs_r1_pp": 0.0})
    for row in rows:
        row["delta_test_vs_r0_pp"] = 100 * (row["test_accuracy"] - rows[0]["test_accuracy"])
        row["delta_test_vs_r1_pp"] = 100 * (row["test_accuracy"] - rows[1]["test_accuracy"])
    with (out / "resnet_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "analysis_config.json").write_text(json.dumps({
        "r0_source": str(r0_dir), "r1_r2_learning_rate_rationale":
        "AdamW 3e-4 is a fixed compromise for full fine-tuning and random initialization; no search was performed.",
        "flop_convention": FLOP_CONVENTION,
        "comparison_limit": "R0 uses 32x32 and CIFAR normalization; R1/R2 use 128x128 and ImageNet normalization. Parameter counts and learning rates also differ. R0 vs R1 is an end-to-end comparison, not an isolated architecture effect.",
        "train_time_note": "Sum of epoch_seconds; excludes dataset setup, checkpoint saving, and final testing.",
        "selection_note": "Best checkpoints were selected by validation accuracy; test was evaluated afterward."
    }, indent=2), encoding="utf-8")
    plot_results(runs, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r0-dir", type=Path, default=Path("outputs/attention-manual/m2"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/resnet"))
    args = parser.parse_args()
    print(analyze(args.r0_dir, args.output_root))


if __name__ == "__main__":
    main()
