from abc import ABC, abstractmethod


class BaseModel(ABC):

    @abstractmethod
    def get_model(self):
        pass

    @abstractmethod
    def get_optimizer(self):
        pass

    @abstractmethod
    def get_loss(self):
        pass