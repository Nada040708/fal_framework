from fal import FAL


if __name__ == "__main__":

    experiment = FAL(
        dataset="fashion_mnist",
        model="mlp",
        fl_algorithm="fedavg",
        num_rounds=1,
        num_clients=3,
        attack="pgd",
        trainer="adversarial",
        eps=0.3
    )

    experiment.run()