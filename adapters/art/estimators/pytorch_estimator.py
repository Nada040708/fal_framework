from art.estimators.classification import PyTorchClassifier

from adapters.art.estimators.base_estimator import BaseEstimator


class PyTorchEstimator(BaseEstimator):

    def __init__(
        self,
        model_wrapper,
        input_shape=(1, 28, 28),
        nb_classes=10,
        clip_values=(0.0, 1.0)
    ):

        self.model_wrapper = model_wrapper

        self.classifier = PyTorchClassifier(
            model=model_wrapper.get_model(),
            loss=model_wrapper.get_loss(),
            optimizer=model_wrapper.get_optimizer(),
            input_shape=input_shape,
            nb_classes=nb_classes,
            clip_values=clip_values
        )

    def get_classifier(self):
        return self.classifier