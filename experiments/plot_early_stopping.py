"""Make a compact report figure from existing T3 logs and offline simulations."""

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "outputs/optimization/a3/t3/history.csv"
SIMULATIONS = ROOT / "outputs/optimization/a3/analysis/early_stopping_analysis.csv"
OUTPUT = ROOT / "outputs/optimization/a3/analysis/early_stopping_figure.png"


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with HISTORY.open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    with SIMULATIONS.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["source_experiment"] == "T3"]
    cases = {int(row["patience"]): row for row in rows}
    if len(history) != 30 or not {3, 5}.issubset(cases):
        raise ValueError("Need complete T3 history and patience=3/5 simulations")
    epochs = [int(row["epoch"]) for row in history]
    accuracy = [100 * float(row["val_accuracy"]) for row in history]
    p3, p5 = cases[3], cases[5]
    stop = int(p3["stop_epoch"])
    best = int(p3["best_epoch_before_stop"])
    full_best = max(range(len(accuracy)), key=accuracy.__getitem__) + 1

    fig, ax = plt.subplots(figsize=(7.1, 3.7))
    ax.plot(epochs, accuracy, color="#245a81", linewidth=2, label="T3 validation accuracy")
    ax.axvspan(stop, 30, color="#dba753", alpha=0.12, label=f"{30-stop} epochs saved (p=3)")
    ax.axvline(stop, color="#b56427", linestyle="--", linewidth=1.5)
    ax.scatter([best, full_best], [accuracy[best-1], accuracy[full_best-1]],
               color=["#b56427", "#27785a"], marker="*", s=120, zorder=3)
    ax.annotate(f"p=3: stop {stop}, best {best}\n{accuracy[best-1]:.2f}%",
                (best, accuracy[best-1]), xytext=(-5, -46), textcoords="offset points",
                fontsize=8, color="#914d1e", ha="left",
                arrowprops={"arrowstyle": "-", "color": "#914d1e"})
    ax.annotate(f"Full run / p=5: epoch {full_best}\n{accuracy[full_best-1]:.2f}%",
                (full_best, accuracy[full_best-1]), xytext=(-113, -48), textcoords="offset points",
                fontsize=8, color="#1b6748", ha="left",
                arrowprops={"arrowstyle": "-", "color": "#1b6748"})
    ax.set(xlim=(1, 31), ylim=(59, 96), xlabel="Epoch", ylabel="Validation accuracy (%)",
           title="T3 early stopping: offline simulation")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=8)
    fig.text(0.5, 0.005, "p = patience; simulated stops have no separately measured test accuracy",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(OUTPUT, dpi=200)
    plt.close(fig)
    print(OUTPUT)
    print(f"p=3: stop {stop}, save {30-stop}/30 epochs, best {accuracy[best-1]:.2f}%; "
          f"p=5: stop {p5['stop_epoch']}, best {100*float(p5['best_val_accuracy_before_stop']):.2f}%")


if __name__ == "__main__":
    main()
