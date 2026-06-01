class StrategyFactory:

    _registry = {}

    @classmethod
    def register(cls, name, strategy_cls):
        cls._registry[name.lower()] = strategy_cls

    @classmethod
    def create(cls, name, **kwargs):

        name = name.lower()

        if name not in cls._registry:
            raise ValueError(
                f"Unknown strategy '{name}'"
            )

        return cls._registry[name](**kwargs)