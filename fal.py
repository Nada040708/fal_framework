from core.config import FALConfig
from core.experiment import Experiment
from core.experiment_builder import ExperimentBuilder

from factories.dataset_factory import DatasetFactory
from factories.model_factory import ModelFactory
from factories.trainer_factory import TrainerFactory
from factories.attack_factory import AttackFactory
from factories.strategy_factory import StrategyFactory


class FAL:

    def __init__(
        self,
        dataset,
        model,
        fl_algorithm,
        num_rounds,
        num_clients,
        trainer,
        attack=None,
        eps=None
    ):

        self.config = FALConfig(
            dataset=dataset,
            model=model,
            fl_algorithm=fl_algorithm,
            num_rounds=num_rounds,
            num_clients=num_clients,
            trainer=trainer,
            attack=attack,
            eps=eps
        )

    def run(self):

        builder = ExperimentBuilder(self.config)

        experiment = builder.build()

        experiment.run()