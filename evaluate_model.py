import torch
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, f1_score, classification_report
import os

# ------------------ Paths ------------------
test_dir = r"C:\Users\Annah Ndhlovu\Desktop\OfficeOrganiser\Dataset\Test"
model_path = r"C:\Users\Annah Ndhlovu\Desktop\OfficeOrganiser\models\mobilenet_office.pth"

# ------------------ Device ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ------------------ Transforms ------------------
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], 
                         [0.229, 0.224, 0.225])
])

# ------------------ Dataset ------------------
test_dataset = datasets.ImageFolder(test_dir, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
class_names = test_dataset.classes
num_classes = len(class_names)

# ------------------ Model ------------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier[1] = torch.nn.Linear(model.last_channel, num_classes)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ------------------ Evaluation ------------------
all_labels, all_preds = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

cm = confusion_matrix(all_labels, all_preds)
macro_f1 = f1_score(all_labels, all_preds, average='macro')
accuracy = sum([cm[i,i] for i in range(len(cm))]) / cm.sum()

print("Confusion Matrix:\n", cm)
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro-F1 Score: {macro_f1:.4f}")
print("\nClassification Report:\n", classification_report(all_labels, all_preds, target_names=class_names))
