
from pipeline.builder import VirusModelBuilder

builder = VirusModelBuilder()

system = (
    builder
    .load_data()
    .build_model()
    .split_data()
    .train_model()
    .evaluate_model()
    .build()
)

print("Construction réussie !")
print(system.get_evaluation())
