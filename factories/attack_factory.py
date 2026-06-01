from adapters.art.attack_factory import AttackAdapterFactory


class AttackFactory:

    _registry = {}

    @classmethod
    def register(cls, name, attack_cls):
        cls._registry[name.lower()] = attack_cls

    @classmethod
    def create(cls, name, **kwargs):

        if name is None:
            return None

        name = name.lower()

        # si déjà enregistré (future extensibility)
        if name in cls._registry:
            return cls._registry[name](**kwargs)

        # sinon fallback ART
        return AttackAdapterFactory.create(name, **kwargs)