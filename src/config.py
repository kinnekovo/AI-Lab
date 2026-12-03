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
    augmentation: str = "a0"
    experiment: str | None = None
    cosine: bool = False
    label_smoothing: bool = False
    smoothing_epsilon: float = 0.1
    t_max: int = 30
    eta_min: float = 1e-5
    input_size: int = 32
    normalization: str = "cifar_train"
    pretrained: bool = False

    def to_dict(self) -> dict:
        return asdict(self)
