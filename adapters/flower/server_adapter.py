import flwr as fl


class FlowerServerAdapter:

    def __init__(
        self,
        strategy,
        num_rounds
    ):

        self.strategy = strategy
        self.num_rounds = num_rounds

    def start(self):

        fl.simulation.start_simulation(
            client_fn=self.strategy.client_fn,
            num_clients=self.strategy.num_clients,
            config=fl.server.ServerConfig(
                num_rounds=self.num_rounds
            )
        )