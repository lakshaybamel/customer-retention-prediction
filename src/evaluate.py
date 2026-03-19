import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

def evaluate_model(model, X_test, y_test, losses):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(X_test)
        outputs = torch.sigmoid(outputs)  # apply sigmoid AFTER forward pass

        # Convert probabilities to binary predictions
        predictions = (outputs >= 0.5).float()

    # Move to CPU for sklearn
    y_test_cpu = y_test.cpu().numpy()
    preds_cpu = predictions.cpu().numpy()

    # Calculate metrics
    accuracy = accuracy_score(y_test_cpu, preds_cpu)
    precision = precision_score(y_test_cpu, preds_cpu)
    recall = recall_score(y_test_cpu, preds_cpu)
    f1 = f1_score(y_test_cpu, preds_cpu)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Plot training loss
    plt.figure()
    plt.plot(losses)
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid()
    plt.show()
