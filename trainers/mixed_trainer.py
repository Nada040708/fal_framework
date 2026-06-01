import torch
from trainers.base_trainer import BaseTrainer
from factories.trainer_factory import TrainerFactory


class MixedTrainer(BaseTrainer):

    def __init__(self, model_wrapper, attack=None, alpha=0.5, device="cpu"):
        super().__init__(model_wrapper, device)
        self.attack = attack
        self.alpha = alpha

    def train(self, dataloader):

        self.model.train()

        total_loss = 0

        for x, y in dataloader:

            x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()

            # clean loss
            preds_clean = self.model(x)
            loss_clean = self.criterion(preds_clean, y)

            # adversarial loss
            if self.attack is not None:
                x_adv = self.attack.generate(x, y, self.model)
                preds_adv = self.model(x_adv)
                loss_adv = self.criterion(preds_adv, y)
            else:
                loss_adv = 0

            loss = (self.alpha * loss_clean) + ((1 - self.alpha) * loss_adv)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    def evaluate(self, dataloader):

        self.model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for x, y in dataloader:

                x, y = x.to(self.device), y.to(self.device)

                preds = self.model(x)

                _, predicted = torch.max(preds, 1)

                total += y.size(0)
                correct += (predicted == y).sum().item()

        return correct / total


# register
TrainerFactory.register("mixed", MixedTrainer)