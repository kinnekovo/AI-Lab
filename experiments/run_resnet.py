"""Reuse R0=M2; run R1/R2 with identical controls except weight initialization."""
import argparse
import subprocess
import sys
from pathlib import Path

from experiments.analyze_attention import load_run
from experiments.analyze_resnet import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all", "r0", "r1", "r2"), default="all")
    parser.add_argument("--r0-dir", type=Path, default=Path("outputs/attention-manual/m2"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/resnet"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.learning_rate <= 1e-5 or args.input_size != 128 or args.batch_size < 1:
        parser.error("Require LR > eta_min, input-size 128, and positive batch size")
    r0 = load_run(args.r0_dir, "r0")
    config = r0["config"]
    required = {"model_name": "transformer_cnn", "augmentation": "a3", "cosine": True,
                "label_smoothing": True, "smoothing_epsilon": 0.05, "epochs": 30}
    if any(config.get(key) != value for key, value in required.items()):
        parser.error("R0 must be the completed M2 run with T3 training strategy")
    if args.experiment == "r0":
        print(f"R0 reused: {args.r0_dir}")
        return
    names = ("r1", "r2") if args.experiment == "all" else (args.experiment,)
    for name in names:
        cmd = [sys.executable, "-m", "experiments.train",
               "--data-dir", str(args.data_dir), "--output-dir", str(args.output_root / name),
               "--model", "resnet18", "--input-size", str(args.input_size),
               "--normalization", "imagenet", "--augmentation", config["augmentation"],
               "--cosine", "--label-smoothing",
               "--smoothing-epsilon", str(config["smoothing_epsilon"]),
               "--t-max", str(config["t_max"]), "--eta-min", str(config["eta_min"]),
               "--epochs", str(config["epochs"]), "--batch-size", str(args.batch_size),
               "--seed", str(config["seed"]), "--val-per-class", str(config["val_per_class"]),
               "--learning-rate", str(args.learning_rate),
               "--weight-decay", str(config["weight_decay"]),
               "--num-workers", str(config["num_workers"]), "--device", config["device"]]
        if name == "r2":
            cmd.append("--pretrained")
        print(f"Starting {name.upper()} with {'ImageNet weights' if name == 'r2' else 'random weights'}", flush=True)
        subprocess.run(cmd, check=True)
    if args.experiment == "all":
        print(f"Saved comparison: {analyze(args.r0_dir, args.output_root)}")


if __name__ == "__main__":
    main()
