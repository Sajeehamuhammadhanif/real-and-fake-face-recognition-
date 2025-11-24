import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# =====================================================
# Step 1: Dataset and transforms
# =====================================================
data_dir = r"C:\Users\HP\Documents\AI lab\real_and_fake_face_detection\real_and_fake_face"

transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(root=data_dir, transform=transform)
print(f"✅ Loaded {len(dataset)} total images across {len(dataset.classes)} classes: {dataset.classes}")

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# =====================================================
# Step 2: Define CNN Model
# =====================================================
class FaceCNN(nn.Module):
    def __init__(self):
        super(FaceCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 12 * 12, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 2)

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        out = self.fc2(x)
        return out, x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FaceCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =====================================================
# Step 3: Train the CNN and record metrics
# =====================================================
train_losses, train_accuracies = [], []

print("\n🚀 Training CNN model...")
for epoch in range(5):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs, _ = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)
    print(f"Epoch [{epoch+1}/5] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

# =====================================================
# Step 4: CNN Testing
# =====================================================
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs, _ = model(imgs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

cnn_acc = accuracy_score(all_labels, all_preds)
print(f"\n✅ CNN Test Accuracy: {cnn_acc * 100:.2f}%")

# =====================================================
# Step 5: Constraint Filtering (Cosine Similarity)
# =====================================================
def extract_features(dataloader):
    model.eval()
    features, labels = [], []
    with torch.no_grad():
        for imgs, lbls in dataloader:
            imgs = imgs.to(device)
            _, feats = model(imgs)
            features.append(feats.cpu().numpy())
            labels.extend(lbls.numpy())
    return np.concatenate(features), np.array(labels)

train_features, train_labels = extract_features(train_loader)
test_features, test_labels = extract_features(test_loader)

predictions = []
for test_feat in test_features:
    sims = cosine_similarity([test_feat], train_features)
    best_match_idx = np.argmax(sims)
    predictions.append(train_labels[best_match_idx])

match_acc = accuracy_score(test_labels, predictions)
print(f"✅ Constraint Filtering Accuracy: {match_acc * 100:.2f}%")

# =====================================================
# Step 6: Reports
# =====================================================
print("\n📊 Classification Report:")
print(classification_report(test_labels, predictions, target_names=dataset.classes))

print("\n📉 Confusion Matrix:")
print(confusion_matrix(test_labels, predictions))

# =====================================================
# Step 7: Visualization / Graphs
# =====================================================

# --- Graph 1: Training Accuracy and Loss ---
plt.figure(figsize=(8,5))
plt.plot(train_accuracies, label="Training Accuracy", marker='o')
plt.plot(train_losses, label="Training Loss", marker='x')
plt.title("CNN Model Training Progress")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.savefig("training_graph.png")
plt.show()

# --- Graph 2: Per-Test Accuracy ---
plt.figure(figsize=(8,4))
correct_flags = np.array(test_labels) == np.array(all_preds)
plt.bar(range(len(correct_flags)), correct_flags.astype(int), color=['green' if c else 'red' for c in correct_flags])
plt.title("Per-Test Image Prediction Accuracy (1=Correct, 0=Wrong)")
plt.xlabel("Test Sample Index")
plt.ylabel("Correct (1) / Wrong (0)")
plt.savefig("per_test_accuracy.png")
plt.show()

# --- Graph 3: CNN vs Constraint Filtering Accuracy ---
plt.figure(figsize=(6,5))
plt.bar(["CNN Model", "Constraint Filtering"], [cnn_acc*100, match_acc*100], color=['skyblue', 'orange'])
plt.ylabel("Accuracy (%)")
plt.title("Comparison: CNN vs Constraint Filtering")
plt.savefig("accuracy_comparison.png")
plt.show()

print("\n✅ Graphs saved as:")
print(" - training_graph.png")
print(" - per_test_accuracy.png")
print(" - accuracy_comparison.png")