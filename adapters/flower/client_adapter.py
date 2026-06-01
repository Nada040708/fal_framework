import torch
import flwr as fl


class FlowerClientAdapter(fl.client.NumPyClient):

    def __init__(self, trainer, dataset):

        self.trainer = trainer
        self.dataset = dataset

        self.train_loaders = dataset.get_client_loaders()
        self.test_loader = dataset.get_test_loader()

        self.device = "cpu"

    def get_parameters(self, config):
        return [val.detach().cpu().numpy() for val in self.trainer.model.parameters()]

    def set_parameters(self, parameters):

        for param, new_val in zip(self.trainer.model.parameters(), parameters):
            param.data = torch.tensor(new_val, device=self.device)

    def fit(self, parameters, config):

        self.set_parameters(parameters)

        loss = self.trainer.train(self.train_loaders[0])

        return self.get_parameters(config), len(self.train_loaders[0]), {"loss": loss}

    def evaluate(self, parameters, config):

        self.set_parameters(parameters)

        acc = self.trainer.evaluate(self.test_loader)

        return float(1 - acc), len(self.test_loader), {"accuracy": acc}