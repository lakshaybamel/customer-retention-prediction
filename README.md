# 📊 Customer Retention Prediction (Churn Analysis using ANN)

A real-world machine learning project that predicts whether a customer will leave (churn) using an Artificial Neural Network (ANN) on structured/tabular data.

---

## 📌 Project Overview

Customer churn prediction is a critical business problem in industries like banking, telecom, and SaaS.

This project:

* Performs **Exploratory Data Analysis (EDA)**
* Applies **data preprocessing and feature engineering**
* Builds an **ANN model using PyTorch**
* Handles **class imbalance using weighted loss**
* Evaluates using **precision, recall, and F1-score**

---

## 📂 Project Structure
```
customer-retention-prediction/
│ 
├── data/
│   └── churn.csv
│ 
├── src/
│   ├── preprocessing.py      # data cleaning, encoding, scaling
│   ├── model.py              # ANN model
│   ├── train.py              # training pipeline
│   ├── evaluate.py           # evaluation metrics
│ 
├── notebook/
│   └── eda.ipynb             # EDA and insights
│ 
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```
---

## 📊 Dataset Details

* **Dataset Name:** Churn Modelling Dataset
* **Source (Kaggle):**
  https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling

### Description

Each row represents a bank customer with features such as:

* CreditScore
* Geography
* Gender
* Age
* Tenure
* Balance
* NumOfProducts
* HasCrCard
* IsActiveMember
* EstimatedSalary

### Target Variable

* **Exited**

  * 1 → Customer churned
  * 0 → Customer retained

---

## 🧠 Problem Type

* Binary Classification
* Structured (Tabular) Data

---

## ⚙️ Key Concepts Implemented

* Data preprocessing (encoding + scaling)
* Feature engineering
* ANN for tabular data
* Handling class imbalance using weighted loss
* Evaluation using multiple metrics

---

## 📈 Model Architecture

Artificial Neural Network (ANN):

* Input Layer → number of features
* Hidden Layer 1 → 64 neurons
* Hidden Layer 2 → 32 neurons
* Output Layer → 1 neuron (sigmoid)

---

## 📊 Results

| Metric    | Value      |
| --------- | ---------- |
| Accuracy  | ~70–72%    |
| Precision | ~37–38%    |
| Recall    | ~73–75%    |
| F1 Score  | ~0.49–0.50 |

---

## 🔍 Key Insights (EDA)

* Dataset is imbalanced (more non-churn customers)
* Customers from Germany show higher churn
* Older customers are more likely to churn
* Higher balance customers tend to churn more
* No strong linear correlations between features

---

## 🧠 Model Insights

* Initial model predicted only majority class
* Class imbalance handled using weighted loss
* Recall improved significantly after adjustment
* Accuracy alone is misleading for imbalanced datasets

---

## ⚖️ Why Deep Learning is Not Always Better

This project demonstrates that:

* ANN does not always outperform traditional ML models
* Tree-based models (Random Forest, XGBoost) often perform better on tabular data
* Deep learning requires more tuning and computational cost
* Interpretability is lower compared to ML models

---

## ▶️ How to Run

### 1. Clone Repository

```bash
git clone https://github.com/lakshaybamel/customer-retention-prediction.git
cd customer-retention-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Project

```bash
python main.py
```

---

## 📊 Notebook

Open the EDA notebook:

notebook/eda.ipynb

Includes:

* Data visualization
* Feature analysis
* Business insights

---

## 🛠️ Tech Stack

* Python
* PyTorch
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

---

## 🚫 Notes

* No GPU required
* Designed for learning and demonstration

---

## 🎯 Conclusion

* Handling class imbalance is critical
* Recall is more important than accuracy in churn prediction
* ANN can model non-linear relationships but is not always optimal
* Traditional ML models may perform better on structured data

---

## 👨‍💻 Author

Lakshay Bamel
