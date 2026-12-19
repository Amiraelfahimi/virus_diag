
from core.dataset import PatientDataset
from core.logistic_regression import LogisticRegressionModel
from core.virus_diagnosis_system import VirusDiagnosisSystem
from pipeline.evaluator import Evaluator


class VirusModelBuilder:

    def __init__(self, test_size=0.2, seed=42):
        self.test_size = test_size
        self.seed = seed

        self.dataset = None
        self.model = None

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.evaluation = None

    def load_data(self, dataset=None):
        self.dataset = dataset or PatientDataset()
        return self

    def build_model(self, model=None):
        self.model = model or LogisticRegressionModel()
        return self

    def split_data(self):
        if self.dataset is None:
            raise ValueError("Les données doivent être chargées.")

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = self.dataset.split(self.test_size, self.seed)

        return self

    def train_model(self):
        if self.model is None:
            raise ValueError("Le modèle doit être construit.")

        if self.X_train is None:
            raise ValueError("Les données doivent être séparées.")

        self.model.fit(self.X_train, self.y_train)

        return self

    def evaluate_model(self):
        if self.model is None or self.X_test is None:
            raise ValueError("Le modèle doit être entraîné.")

        evaluator = Evaluator(self.model)

        self.evaluation = evaluator.evaluate(
            self.X_test,
            self.y_test
        )

        return self

    def build(self):
        if self.dataset is None:
            raise ValueError("Dataset manquant.")

        if self.model is None:
            raise ValueError("Modèle manquant.")

        if self.evaluation is None:
            raise ValueError("Le modèle doit être évalué.")

        return VirusDiagnosisSystem(
            model=self.model,
            dataset=self.dataset,
            X_test=self.X_test,
            y_test=self.y_test,
            evaluation=self.evaluation
        )
