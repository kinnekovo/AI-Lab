"""Run selected T experiment(s) using the existing trainer, then analyze offline stops."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from analyze_optimization import analyze
from src.augment import STRATEGIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--augmentation", choices=STRATEGIES, required=True)
    parser.add_argument("--t0-dir", type=Path, required=True,
                        help="Completed first-stage run chosen only by validation accuracy")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--experiment", choices=("all", *(f"t{i}" for i in range(8))), default="all")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--smoothing-epsilon", type=float, default=None,
                        help="Default 0.1; 0.05 for Mixup/CutMix")
    parser.add_argument("--t-max", type=int, default=30)
    parser.add_argument("--eta-min", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.0)
    args = parser.parse_args()
    if args.num_workers < 0 or args.t_max < 1 or args.eta_min < 0 or args.patience < 1 or args.min_delta < 0:
        parser.error("Invalid worker, scheduler, or early-stopping parameter")
    epsilon = args.smoothing_epsilon
    if epsilon is None:
        epsilon = 0.05 if args.augmentation in ("a3", "a4") else 0.1
    if not 0 <= epsilon < 1:
        parser.error("smoothing-epsilon must be in [0, 1)")
    config_path = args.t0_dir / "run_config.json"
    if not config_path.exists() or not (args.t0_dir / "test_metrics.json").exists():
        parser.error("T0 must be a completed first-stage run")
    t0_config = json.loads(config_path.read_text(encoding="utf-8"))
    if t0_config.get("augmentation", "a0") != args.augmentation:
        parser.error("T0 augmentation does not match --augmentation")
    requested_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if requested_device != t0_config["device"]:
        parser.error("T0 and T1-T3 must use the same device; choose a matching T0 run")
    if any(t0_config[key] != expected for key, expected in
           (("seed", 42), ("val_per_class", 500), ("batch_size", 128),
            ("epochs", 30), ("learning_rate", 1e-3), ("weight_decay", 1e-4),
            ("model_name", "baseline_cnn"))):
        parser.error("T0 does not use the planned controlled training configuration")
    output_root = args.output_root or Path("outputs/optimization") / args.augmentation
    if args.experiment == "t0":
        print(f"T0 reused: {args.t0_dir}")
        return
    train_names = ("t1", "t2", "t3") if args.experiment == "all" else (
        (args.experiment,) if args.experiment in ("t1", "t2", "t3") else ())
    for name in train_names:
        cmd = [sys.executable, str(Path(__file__).with_name("train.py")),
               "--augmentation", args.augmentation, "--experiment", name,
               "--data-dir", str(args.data_dir),
               "--output-dir", str(output_root / name), "--device", args.device,
               "--num-workers", str(args.num_workers), "--smoothing-epsilon", str(epsilon),
               "--t-max", str(args.t_max), "--eta-min", str(args.eta_min)]
        print(f"Starting {name.upper()} with {args.augmentation.upper()}", flush=True)
        subprocess.run(cmd, check=True)
    if args.experiment == "all" or args.experiment in ("t4", "t5", "t6", "t7"):
        directory = analyze(args.augmentation, args.t0_dir, output_root,
                            patience=args.patience, min_delta=args.min_delta, data_dir=args.data_dir)
        print(f"Saved offline analysis: {directory}")


if __name__ == "__main__":
    main()
