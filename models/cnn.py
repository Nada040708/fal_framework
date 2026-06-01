import torch.nn as nn
import torch.optim as optim
import torch.nn as nn

from models.base_model import BaseModel
from factories.model_factory import ModelFactory

class CNNNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)
    
class CNNModel(BaseModel):

    def __init__(self, lr=0.001):

        self.model = CNNNetwork()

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
    "cnn",
    CNNModel
)