from adapters.art.estimators.pytorch_estimator import PyTorchEstimator


class EstimatorFactory:

    @staticmethod
    def create(
        model_wrapper,
        estimator_type="pytorch",
        **kwargs
    ):

        estimator_type = estimator_type.lower()

        if estimator_type == "pytorch":
            return PyTorchEstimator(
                model_wrapper=model_wrapper,
                **kwargs
            )

        raise ValueError(
            f"Unknown estimator type: {estimator_type}"
        )