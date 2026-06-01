import torch

from art.attacks.evasion import FastGradientMethod

from adapters.art.attacks.base_attack import Attack


class ARTFGSMAttack(Attack):

    def __init__(
        self,
        classifier,
        eps=0.3
    ):

        self.attack = FastGradientMethod(
            estimator=classifier,
            eps=eps
        )

    def generate(
        self,
        model,
        x
    ):

        x_np = x.detach().cpu().numpy()

        x_adv = self.attack.generate(
            x=x_np
        )

        return torch.tensor(
            x_adv,
            dtype=torch.float32,
            device=x.device
        )