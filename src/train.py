import torch
import torch.nn as nn
import torch.optim as optim

from src.preprocessing import load_and_preprocess_data
from src.model import ChurnANN


def train_model():

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()

    # Convert to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

    y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)
    y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1).to(device)

    # Get input size
    input_size = X_train.shape[1]

    # Initialize model
    model = ChurnANN(input_size).to(device)

    # Loss function and optimizer
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    pos_weight = pos_weight.clone().detach().to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    epochs = 50
    losses = []

    for epoch in range(epochs):
        model.train()

        # Forward pass
        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

    print("Training complete!")

    return model, X_test, y_test, losses