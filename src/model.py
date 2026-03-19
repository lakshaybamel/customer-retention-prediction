import torch
import torch.nn as nn
import torch.nn.functional as F


class ChurnANN(nn.Module):
    def __init__(self, input_size):
        super(ChurnANN, self).__init__()

        # Fully connected layers
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # First hidden layer
        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        # Second hidden layer
        x = F.relu(self.fc2(x))
        x = self.dropout(x)

        # Output layer (binary classification)
        x = self.fc3(x)

        return x