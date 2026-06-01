from adapters.art.attacks.fgsm_attack import ARTFGSMAttack
from adapters.art.attacks.pgd_attack import ARTPGDAttack


class ARTAttackFactory:

    @staticmethod
    def create(
        attack_name,
        classifier,
        **kwargs
    ):

        attack_name = attack_name.lower()

        if attack_name == "fgsm":
            return ARTFGSMAttack(
                classifier=classifier,
                **kwargs
            )

        if attack_name == "pgd":
            return ARTPGDAttack(
                classifier=classifier,
                **kwargs
            )

        raise ValueError(
            f"Unknown attack: {attack_name}"
        )