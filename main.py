from src.train import train_model
from src.evaluate import evaluate_model


def main():
    # Train the model
    model, X_test, y_test, losses = train_model()

    print("\nModel Evaluation\n")

    # Evaluate the model
    evaluate_model(model, X_test, y_test, losses)


if __name__ == "__main__":
    main()