from abc import ABC, abstractmethod


class BaseTrainer(ABC):

    def __init__(self, model_wrapper, device="cpu"):
        self.model_wrapper = model_wrapper
        self.model = model_wrapper.get_model()
        self.optimizer = model_wrapper.get_optimizer()
        self.criterion = model_wrapper.get_loss()
        self.device = device

    @abstractmethod
    def train(self, dataloader):
        pass

    @abstractmethod
    def evaluate(self, dataloader):
        pass