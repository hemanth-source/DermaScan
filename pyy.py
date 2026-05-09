import torch
from model import SkinDiseaseModel  # your model class

model = SkinDiseaseModel()
model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))
model.eval()

example_input = torch.rand(1, 3, 224, 224)

traced_model = torch.jit.trace(model, example_input)
traced_model.save("best_model.pt")

print("Model converted successfully!")
