
from pipeline.builder import VirusModelBuilder


class Trainer:

    def __init__(
        self,
        model=None,
        dataset=None,
        test_size=0.2,
        seed=42
    ):
        self.model = model
        self.dataset = dataset
        self.test_size = test_size
        self.seed = seed

        self.X_test = None
        self.y_test = None
        self.system = None

    def train(self):

        builder = VirusModelBuilder(
            test_size=self.test_size,
            seed=self.seed
        )

        self.system = (
            builder
            .load_data(self.dataset)
            .build_model(self.model)
            .split_data()
            .train_model()
            .evaluate_model()
            .build()
        )

        self.model = self.system.model
        self.dataset = self.system.dataset
        self.X_test = self.system.X_test
        self.y_test = self.system.y_test

        return self.model
