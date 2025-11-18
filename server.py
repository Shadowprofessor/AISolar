from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os

app = Flask(__name__)
CORS(app)

# Settings
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 6

# Adjust the path if needed
MODEL_PATH = r"C:\Users\Dell\OneDrive\Documents\sachit\Grp8 ET201WEB\solar1\best_model.pth"
DATA_DIR = r"C:\Users\Dell\OneDrive\Documents\sachit\Grp8 ET201WEB\solar1\Faulty_solar_panel\train"

# Load class names from the dataset folder structure
from torchvision.datasets import ImageFolder
_dummy = ImageFolder(DATA_DIR, transform=transforms.ToTensor())
CLASS_NAMES = _dummy.classes
print("Classes:", CLASS_NAMES)

# Build model (mirror testing of e3.py)
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()
print("Model loaded in Flask app")

# Transform (same as testing script)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({ 'error': 'no image provided' }), 400

    file = request.files['image']
    try:
        img = Image.open(file.stream).convert('RGB')
    except Exception as e:
        return jsonify({ 'error': 'cannot open image', 'detail': str(e) }), 400

    input_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)[0]

    top_prob, top_class = torch.max(probs, dim=0)
    top_idx = top_class.item()
    top_prob_val = float(top_prob.item())

    probs_dict = { CLASS_NAMES[i]: float(probs[i].item()) for i in range(len(CLASS_NAMES)) }

    return jsonify({
        'predicted_class': CLASS_NAMES[top_idx],
        'confidence': top_prob_val,
        'probabilities': probs_dict
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
