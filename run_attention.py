"""Reuse T3 as M0; train M1/M2 with its exact configuration and summarize."""
import argparse
import subprocess
import sys
from pathlib import Path

from analyze_attention import MODEL_NAMES, analyze, load_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all", "m0", "m1", "m2"), default="all")
    parser.add_argument("--m0-dir", type=Path, default=Path("outputs/optimization/a3/t3"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/attention"))
    args = parser.parse_args()
    m0 = load_run(args.m0_dir, "m0")
    config = m0["config"]
    required = {"model_name": "baseline_cnn", "augmentation": "a3", "experiment": "t3",
                "cosine": True, "label_smoothing": True, "smoothing_epsilon": 0.05,
                "t_max": 30, "eta_min": 1e-5, "epochs": 30}
    if any(config.get(key) != value for key, value in required.items()):
        parser.error("M0 must be the completed T3 run with the planned configuration")
    if args.experiment == "m0":
        print(f"M0 reused: {args.m0_dir}")
        return
    names = ("m1", "m2") if args.experiment == "all" else (args.experiment,)
    for name in names:
        cmd = [sys.executable, str(Path(__file__).with_name("train.py")),
               "--model", MODEL_NAMES[name], "--augmentation", config["augmentation"],
               "--cosine", "--label-smoothing",
               "--smoothing-epsilon", str(config["smoothing_epsilon"]),
               "--t-max", str(config["t_max"]), "--eta-min", str(config["eta_min"]),
               "--epochs", str(config["epochs"]), "--batch-size", str(config["batch_size"]),
               "--seed", str(config["seed"]), "--val-per-class", str(config["val_per_class"]),
               "--learning-rate", str(config["learning_rate"]),
               "--weight-decay", str(config["weight_decay"]),
               "--num-workers", str(config["num_workers"]),
               "--device", config["device"],
               "--output-dir", str(args.output_root / name)]
        print(f"Starting {name.upper()} using T3 controls", flush=True)
        subprocess.run(cmd, check=True)
    if args.experiment == "all":
        print(f"Saved comparison: {analyze(args.m0_dir, args.output_root)}")


if __name__ == "__main__":
    main()
