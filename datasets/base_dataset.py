from abc import ABC, abstractmethod


class BaseDataset(ABC):

    @abstractmethod
    def get_client_loaders(self):
        pass

    @abstractmethod
    def get_test_loader(self):
        pass