from dataclasses import dataclass


@dataclass
class FALConfig:
    dataset: str
    model: str

    trainer: str
    attack: str | None

    fl_algorithm: str

    num_rounds: int
    num_clients: int

    eps: float | None = None