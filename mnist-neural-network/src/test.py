import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
from model import ANN

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data loading
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_dataset = datasets.MNIST(root='../data', train=False, transform=transform, download=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

# Load model
model = ANN().to(device)
model.load_state_dict(torch.load('../models/mnist_ann.pth'))
model.eval()

# Evaluation
correct = 0
total = 0
all_predictions = []
all_targets = []

print(f"Testing on {device}")
with torch.no_grad():
    for data, targets in test_loader:
        data = data.to(device)
        targets = targets.to(device)
        
        outputs = model(data)
        _, predicted = outputs.max(1)
        
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        all_predictions.extend(predicted.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

accuracy = 100. * correct / total
print(f'Test Accuracy: {accuracy:.2f}%')

# Save evaluation results
os.makedirs('../evaluation', exist_ok=True)

# Confusion matrix visualization
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(all_targets, all_predictions)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - Accuracy: {accuracy:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('../evaluation/confusion_matrix.png', bbox_inches='tight')
print("Saved confusion matrix to ../evaluation/confusion_matrix.png")

# Visualize some predictions
test_dataset_raw = datasets.MNIST(root='../data', train=False, transform=transforms.ToTensor(), download=True)
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Sample Predictions', fontsize=16)

model.eval()
for i, ax in enumerate(axes.flat):
    img, label = test_dataset_raw[i]
    img_normalized = transforms.Normalize((0.1307,), (0.3081,))(img)
    
    with torch.no_grad():
        output = model(img_normalized.unsqueeze(0).to(device))
        pred = output.argmax(1).item()
    
    ax.imshow(img.squeeze(), cmap='gray')
    color = 'green' if pred == label else 'red'
    ax.set_title(f'Pred: {pred}, True: {label}', color=color)
    ax.axis('off')

plt.tight_layout()
plt.savefig('../evaluation/sample_predictions.png', bbox_inches='tight')
print("Saved sample predictions to ../evaluation/sample_predictions.png")
