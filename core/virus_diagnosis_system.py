
from core.clinical_predictor import ClinicalPredictor


class VirusDiagnosisSystem:
    def __init__(
        self,
        model,
        dataset,
        X_test,
        y_test,
        evaluation=None
    ):
        self.model = model
        self.dataset = dataset
        self.X_test = X_test
        self.y_test = y_test
        self.evaluation = evaluation

        self.predictor = ClinicalPredictor(model)

    def diagnose(self, patient_data):
        return self.predictor.diagnose(patient_data)

    def get_evaluation(self):
        return self.evaluation
