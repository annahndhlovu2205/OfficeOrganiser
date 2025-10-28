"""
Office-Goods Classifier
-----------------------
Trains a MobileNetV2 model to classify office items.
Supports:
- Training, validation, and test evaluation
- Single image prediction
- Live camera prediction
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import cv2
from sklearn.metrics import confusion_matrix, f1_score, classification_report
import numpy as np

# ------------------ Paths ------------------
train_dir = r"C:\Users\Annah Ndhlovu\Desktop\OfficeOrganiser\Dataset\Train"
val_dir   = r"C:\Users\Annah Ndhlovu\Desktop\OfficeOrganiser\Dataset\Validate"
test_dir  = r"C:\Users\Annah Ndhlovu\Desktop\OfficeOrganiser\Dataset\Test"
model_dir = r"C:\Users\Annah Ndhlovu\Desktop\OfficeOrganiser\models"
os.makedirs(model_dir, exist_ok=True)

# ------------------ Device ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ------------------ Transforms ------------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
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

# ------------------ Datasets ------------------
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset   = datasets.ImageFolder(val_dir, transform=val_transform)
test_dataset  = datasets.ImageFolder(test_dir, transform=val_transform)

print(f"Train samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=4, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=4, shuffle=False)

class_names = train_dataset.classes
num_classes = len(class_names)

# ------------------ Model ------------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)
num_epochs = 10

# ------------------ Training ------------------
for epoch in range(num_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_acc = correct / total if total > 0 else 0

    # Validation at each epoch
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    val_acc = val_correct / val_total if val_total > 0 else 0

    print(f"Epoch [{epoch+1}/{num_epochs}] | "
          f"Train Loss: {running_loss:.4f} | Train Acc: {train_acc:.4f} | "
          f"Val Acc: {val_acc:.4f}")

# ------------------ Save Model ------------------
model_path = os.path.join(model_dir, "mobilenet_office.pth")
torch.save(model.state_dict(), model_path)
print(f"Model saved to {model_path}")

# ------------------ Test Evaluation ------------------
all_labels, all_preds = [], []

model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

cm = confusion_matrix(all_labels, all_preds)
macro_f1 = f1_score(all_labels, all_preds, average='macro')
print("\nConfusion Matrix:\n", cm)
print(f"\nMacro-F1 Score: {macro_f1:.4f}")
print("\nClassification Report:\n", classification_report(all_labels, all_preds, target_names=class_names))

# ------------------ Inference Functions ------------------
def predict_image(image):
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_pil = transforms.ToPILImage()(img_rgb)
    input_tensor = val_transform(img_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
    return class_names[pred.item()], conf.item()

def predict_from_file(file_path):
    image = cv2.imread(file_path)
    if image is None:
        print("Error: cannot read image.")
        return
    label, confidence = predict_image(image)
    print(f"Predicted: {label}, Confidence: {confidence:.2f}")

def predict_from_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Cannot open camera")
        return

    print("🎥 Camera started — show one item at a time. Press 'q' to quit.")

    prev_label = ""
    prev_conf = 0.0
    stable_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Center crop to a square
        h, w, _ = frame.shape
        min_dim = min(h, w)
        start_x = (w - min_dim) // 2
        start_y = (h - min_dim) // 2
        cropped = frame[start_y:start_y + min_dim, start_x:start_x + min_dim]

        # Predict class
        label, confidence = predict_image(cropped)

        # Simple stability filter (to reduce flickering)
        if label == prev_label:
            stable_frames += 1
        else:
            stable_frames = 0
        prev_label = label
        prev_conf = confidence

        # Draw centered bounding box
        box_size = min_dim // 2
        x1 = (w - box_size) // 2
        y1 = (h - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Add prediction text
        cv2.putText(frame, f"{label} ({confidence*100:.1f}%)", (x1 + 10, y1 - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Add quit instruction
        cv2.putText(frame, "Press 'q' to Quit", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Office Item Classifier (Live)", frame)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🟢 Camera stopped.")


# ------------------ Interactive Mode ------------------
if __name__ == "__main__":
    mode = input("Select mode (file/camera/none): ").strip().lower()
    if mode == "file":
        path = input("Enter image file path: ")
        predict_from_file(path)
    elif mode == "camera":
        predict_from_camera()
    else:
        print("No inference mode selected. Training and evaluation completed.")

