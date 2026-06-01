import flwr as fl
from adapters.flower.client_adapter import FlowerClientAdapter


class FedAvgStrategyAdapter:

    def __init__(
        self,
        trainer_factory,
        dataset_factory,
        model_factory,
        attack_factory,
        config
    ):

        self.trainer_factory = trainer_factory
        self.dataset_factory = dataset_factory
        self.model_factory = model_factory
        self.attack_factory = attack_factory

        self.config = config

    def client_fn(self, cid: str):

        dataset = self.dataset_factory.create(
            self.config.dataset,
            num_clients=self.config.num_clients
        )

        model_wrapper = self.model_factory.create(
            self.config.model
        )

        estimator = self.attack_factory.estimator_factory.create(
            model_wrapper
        )

        classifier = estimator.get_classifier()

        attack = None

        if self.config.attack:
            attack = self.attack_factory.create(
                self.config.attack,
                classifier=classifier,
                eps=self.config.eps
            )

        trainer = self.trainer_factory.create(
            self.config.trainer,
            model_wrapper=model_wrapper,
            attack=attack
        )

        return FlowerClientAdapter(trainer, dataset)