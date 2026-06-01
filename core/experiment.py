from adapters.flower.server_adapter import FlowerServerAdapter
from adapters.flower.strategy_adapter import FedAvgStrategyAdapter


class Experiment:

    def __init__(
        self,
        dataset,
        model,
        trainer,
        attack,
        strategy,
        config
    ):

        self.dataset = dataset
        self.model = model
        self.trainer = trainer
        self.attack = attack
        self.strategy = strategy
        self.config = config

    def run(self):

        print("\n==============================")
        print(" FAL EXPERIMENT STARTED")
        print("==============================\n")

        print(f"Dataset      : {self.config.dataset}")
        print(f"Model        : {self.config.model}")
        print(f"FL Algorithm : {self.config.fl_algorithm}")
        print(f"Trainer      : {self.config.trainer}")
        print(f"Attack       : {self.config.attack}")
        print(f"Clients      : {self.config.num_clients}")
        print(f"Rounds       : {self.config.num_rounds}")

        print("\nLaunching Federated Learning...\n")

        server = FlowerServerAdapter(
            strategy=self.strategy,
            num_rounds=self.config.num_rounds
        )

        server.start()