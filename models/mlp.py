


import torch.nn as nn
import torch.optim as optim
import torch.nn as nn

from models.base_model import BaseModel
from factories.model_factory import ModelFactory

class MLPNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)

class MLPModel(BaseModel):

    def __init__(self, lr=0.001):

        self.model = MLPNetwork()

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr
        )

        self.loss = nn.CrossEntropyLoss()

    def get_model(self):
        return self.model

    def get_optimizer(self):
        return self.optimizer

    def get_loss(self):
        return self.loss
    
ModelFactory.register(
    "mlp",
    MLPModel
)