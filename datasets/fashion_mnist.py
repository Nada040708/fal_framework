from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

from datasets.base_dataset import BaseDataset


class FashionMNISTDataset(BaseDataset):

    def __init__(
        self,
        num_clients=3,
        batch_size=32
    ):

        self.num_clients = num_clients
        self.batch_size = batch_size

        self.transform = transforms.ToTensor()

        self.train_dataset = datasets.FashionMNIST(
            root="./data",
            train=True,
            download=True,
            transform=self.transform
        )

        self.test_dataset = datasets.FashionMNIST(
            root="./data",
            train=False,
            download=True,
            transform=self.transform
        )

    def get_client_loaders(self):

        dataset_size = len(self.train_dataset)

        partition_size = dataset_size // self.num_clients

        lengths = [partition_size] * self.num_clients

        lengths[-1] += (
            dataset_size - sum(lengths)
        )

        partitions = random_split(
            self.train_dataset,
            lengths
        )

        return [
            DataLoader(
                partition,
                batch_size=self.batch_size,
                shuffle=True
            )
            for partition in partitions
        ]

    def get_test_loader(self):

        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )
    
from factories.dataset_factory import DatasetFactory

DatasetFactory.register(
    "fashion_mnist",
    FashionMNISTDataset
)