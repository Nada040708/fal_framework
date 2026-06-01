"""ART adapter factory compatibility layer.

This project historically referenced `AttackAdapterFactory` from
`adapters.art.attack_factory`.

However, the implementation class is `AttackFactory`.

We expose `AttackAdapterFactory` as an alias to keep imports working.
"""

from adapters.art.attacks.attack_factory import ARTAttackFactory


class AttackFactory:
    """Fallback factory that delegates to the ART attack factory."""

    @classmethod
    def create(cls, name, **kwargs):
        if name is None:
            return None
        return ARTAttackFactory.create(attack_name=name, **kwargs)


# Backward-compatible alias expected by factories/attack_factory.py
AttackAdapterFactory = AttackFactory

