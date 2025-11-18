import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import os

# ===============================
# 1️⃣ CONFIGURATION
# ===============================
data_dir = r"C:\Users\Dell\OneDrive\Documents\sachit\Grp8 ET201WEB\solar1\Faulty_solar_panel"
batch_size = 16
num_epochs = 25   # increased for better learning
num_classes = 6
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# ===============================
# 2️⃣ DATA AUGMENTATION (VERY IMPORTANT)
# ===============================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.25, contrast=0.25),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Load dataset
train_data = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
val_data = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_transform)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

class_names = train_data.classes
print("Classes:", class_names)

# ===============================
# 3️⃣ LOAD EfficientNet-B0 MODEL
# ===============================
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

# 🔥 UNFREEZE LAST 3 BLOCKS (Fix wrong predictions)
for param in model.features[-3:].parameters():
    param.requires_grad = True

# Replace classifier head
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

model = model.to(device)

# ===============================
# 4️⃣ LOSS, OPTIMIZER, SCHEDULER
# ===============================
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.8)

# ===============================
# 5️⃣ TRAINING LOOP
# ===============================
best_acc = 0.0
save_path = r"C:\Users\Dell\OneDrive\Documents\sachit\Grp8 ET201WEB\solar1\best_model.pth"

for epoch in range(num_epochs):

    # ---------- TRAIN ----------
    model.train()
    running_loss = 0.0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # ---------- VALIDATION ----------
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(probs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    epoch_loss = running_loss / len(train_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {epoch_loss:.4f} | Accuracy: {acc:.2f}%")

    # ---------- SAVE BEST MODEL ----------
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), save_path)
        print(f"💾 Saved new best model: {best_acc:.2f}%")

    scheduler.step()

print("\n🎉 TRAINING COMPLETE!")
print(f"🏆 Best Accuracy: {best_acc:.2f}%")
print(f"📁 Model saved at: {save_path}")
