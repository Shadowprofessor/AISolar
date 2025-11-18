import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# ===============================
# 1️⃣ Settings
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 6

model_path = r"C:\Users\Dell\OneDrive\Documents\sachit\Grp8 ET201WEB\solar1\best_model.pth"
data_dir   = r"C:\Users\Dell\OneDrive\Documents\sachit\Grp8 ET201WEB\solar1\Faulty_solar_panel\train"

# ===============================
# 2️⃣ Load Class Names
# ===============================
from torchvision.datasets import ImageFolder
dummy = ImageFolder(data_dir, transform=transforms.ToTensor())
class_names = dummy.classes
print("Loaded Classes:", class_names)

# ===============================
# 3️⃣ Load Model
# ===============================
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

# Replace classifier head
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

# Load weights
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

print("Model loaded successfully!")

# ===============================
# 4️⃣ Define Transform
# ===============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ===============================
# 5️⃣ Prediction Function
# ===============================
def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)[0]

    top_prob, top_class = torch.max(probs, dim=0)

    print("\n====================================")
    print(f"Image: {image_path}")
    print(f"Predicted Class ➤ {class_names[top_class.item()]}")
    print(f"Confidence     ➤ {top_prob.item() * 100:.2f}%")
    print("====================================")

    print("\n🔍 Full Probability Vector:")
    for i, prob in enumerate(probs):
        print(f"{class_names[i]}: {prob.item() * 100:.2f}%")

    return class_names[top_class.item()], top_prob.item() * 100

# ===============================
# 6️⃣ Run Test
# ===============================
image_path = r"C:\Users\Dell\OneDrive\Documents\sachit\Grp8 ET201WEB\solar1\Faulty_solar_panel\train\Electrical-damage\Electrical (8).jpg"
predict_image(image_path)
