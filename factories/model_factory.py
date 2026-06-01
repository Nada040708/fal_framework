class ModelFactory:

    _registry = {}

    @classmethod
    def register(cls, name, model_cls):
        cls._registry[name.lower()] = model_cls

    @classmethod
    def create(cls, name, **kwargs):

        name = name.lower()

        if name not in cls._registry:
            raise ValueError(
                f"Unknown model '{name}'"
            )

        return cls._registry[name](**kwargs)