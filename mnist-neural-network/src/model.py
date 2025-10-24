import torch
import torch.nn as nn
import torch.nn.functional as F

class ANN(nn.Module):
    def __init__(self):
        super(ANN, self).__init__()
        # Fully connected layers
        self.fc1 = nn.Linear(28 * 28, 128)  # Input: 784 pixels
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)  # Output: 10 classes
        
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        # Flatten input
        x = x.view(-1, 28 * 28)
        
        # FC1 -> ReLU -> Dropout
        x = self.dropout(F.relu(self.fc1(x)))
        
        # FC2 -> ReLU -> Dropout
        x = self.dropout(F.relu(self.fc2(x)))
        
        # FC3 (output)
        x = self.fc3(x)
        
        return x
