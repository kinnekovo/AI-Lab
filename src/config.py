from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    val_per_class: int = 500
    batch_size: int = 128
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 2
    model_name: str = "baseline_cnn"

    def to_dict(self) -> dict:
        return asdict(self)
