from core.experiment import Experiment

# Ensure dataset modules are imported so their DatasetFactory.register(...) side-effects run.
from datasets import mnist, fashion_mnist  # noqa: F401

from factories.dataset_factory import DatasetFactory
from factories.model_factory import ModelFactory
from factories.trainer_factory import TrainerFactory
from factories.attack_factory import AttackFactory
from adapters.art.estimators.estimator_factory import EstimatorFactory
from adapters.art.attacks.attack_factory import ARTAttackFactory
from adapters.flower.strategy_adapter import FedAvgStrategyAdapter

# Force import dataset modules to populate DatasetFactory registry.
# Note: uses absolute module paths to avoid ambiguity with top-level `datasets`.
from datasets import fashion_mnist as _fashion_mnist  # noqa: F401
from datasets import mnist as _mnist  # noqa: F401



class ExperimentBuilder:

    def __init__(self, config):
        self.config = config

    def build(self):

        dataset = DatasetFactory.create(
            self.config.dataset,
            num_clients=self.config.num_clients
        )

        model_wrapper = ModelFactory.create(
            self.config.model
        )

        estimator = EstimatorFactory.create(
            model_wrapper
        )

        classifier = estimator.get_classifier()

        attack = None

        if self.config.attack:
            attack = ARTAttackFactory.create(
                attack_name=self.config.attack,
                classifier=classifier,
                eps=self.config.eps
            )

        trainer = TrainerFactory.create(
            self.config.trainer,
            model_wrapper=model_wrapper,
            attack=attack
        )

        strategy = FedAvgStrategyAdapter(
            trainer_factory=TrainerFactory,
            dataset_factory=DatasetFactory,
            model_factory=ModelFactory,
            attack_factory=ARTAttackFactory,
            config=self.config
        )

        return Experiment(
            dataset=dataset,
            model=model_wrapper,
            trainer=trainer,
            attack=attack,
            strategy=strategy,
            config=self.config
        )