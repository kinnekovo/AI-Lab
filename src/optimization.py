"""Optimization experiment definitions and offline early-stop accounting."""

EXPERIMENTS = {
    "t0": (False, False),
    "t1": (True, False),
    "t2": (False, True),
    "t3": (True, True),
}
DEFAULT_PATIENCES = (3, 5, 8)


def simulate_early_stopping(history, patience: int, min_delta: float = 0.0):
    """Replay validation accuracies; no checkpoint or test metric is inferred."""
    if patience < 1 or min_delta < 0 or not history:
        raise ValueError("Require nonempty history, positive patience, nonnegative min_delta")
    monitor_best = best_accuracy = float("-inf")
    best_epoch = stale = 0
    stop_epoch = int(history[-1]["epoch"])
    for row in history:
        accuracy = float(row["val_accuracy"])
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, int(row["epoch"])
        if accuracy > monitor_best + min_delta:
            monitor_best, stale = accuracy, 0
        else:
            stale += 1
            if stale >= patience:
                stop_epoch = int(row["epoch"])
                break
    full_best = max(float(row["val_accuracy"]) for row in history)
    saved_rows = [row for row in history if int(row["epoch"]) > stop_epoch]
    durations = [row.get("epoch_seconds") for row in saved_rows]
    saved_seconds = (sum(float(value) for value in durations)
                     if all(value not in (None, "") for value in durations) else None)
    budget = int(history[-1]["epoch"])
    return {
        "stop_epoch": stop_epoch,
        "best_epoch_before_stop": best_epoch,
        "best_val_accuracy_before_stop": best_accuracy,
        "saved_epochs": budget - stop_epoch,
        "saved_fraction": (budget - stop_epoch) / budget,
        "estimated_saved_seconds": saved_seconds,
        "full_best_val_accuracy": full_best,
        "val_change_pp": 100 * (best_accuracy - full_best),
    }
