class DatasetFactory:

    _registry = {}

    @classmethod
    def register(cls, name, dataset_cls):
        cls._registry[name.lower()] = dataset_cls

    @classmethod
    def create(cls, name, **kwargs):

        name = name.lower()

        if name not in cls._registry:
            raise ValueError(
                f"Unknown dataset '{name}'"
            )

        return cls._registry[name](**kwargs)