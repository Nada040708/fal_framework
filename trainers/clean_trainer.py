import torch
from trainers.base_trainer import BaseTrainer
from factories.trainer_factory import TrainerFactory


class CleanTrainer(BaseTrainer):

    def train(self, dataloader):

        self.model.train()

        total_loss = 0

        for x, y in dataloader:

            x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()

            preds = self.model(x)
            loss = self.criterion(preds, y)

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
TrainerFactory.register("clean", CleanTrainer)