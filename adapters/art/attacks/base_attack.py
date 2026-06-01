from abc import ABC, abstractmethod


class Attack(ABC):

    @abstractmethod
    def generate(self, model, x):
        pass