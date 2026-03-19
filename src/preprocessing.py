import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_and_preprocess_data(path="data/churn.csv"):

    # Load dataset
    df = pd.read_csv(path)

    # Drop unnecessary columns
    df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

    # Encode categorical variables
    # Gender (binary)
    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])

    # Geography (multi-class → one-hot encoding)
    df = pd.get_dummies(df, columns=["Geography"], drop_first=True)

    # Split features and target
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Feature scaling (VERY IMPORTANT for ANN)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train.values, y_test.values