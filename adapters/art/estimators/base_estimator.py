from abc import ABC, abstractmethod


class BaseEstimator(ABC):

    @abstractmethod
    def get_classifier(self):
        pass