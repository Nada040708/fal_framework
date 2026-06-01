class TrainerFactory:

    _registry = {}

    @classmethod
    def register(cls, name, trainer_cls):
        cls._registry[name.lower()] = trainer_cls

    @classmethod
    def create(cls, name, **kwargs):

        name = name.lower()

        if name not in cls._registry:
            raise ValueError(
                f"Unknown trainer '{name}'"
            )

        return cls._registry[name](**kwargs)