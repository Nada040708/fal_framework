import torch

from art.attacks.evasion import ProjectedGradientDescent

from adapters.art.attacks.base_attack import Attack


class ARTPGDAttack(Attack):

    def __init__(
        self,
        classifier,
        eps=0.3,
        eps_step=0.01,
        max_iter=40
    ):

        self.attack = ProjectedGradientDescent(
            estimator=classifier,
            eps=eps,
            eps_step=eps_step,
            max_iter=max_iter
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