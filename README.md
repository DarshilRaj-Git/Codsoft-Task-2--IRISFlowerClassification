# Iris Flower Classification

This project implements a machine learning classification model to identify the species of Iris flowers based on their sepal and petal measurements.

## 🎯 Objective

Develop a machine learning model that classifies Iris flowers into their respective species:
- Setosa
- Versicolor
- Virginica

Using supervised learning techniques on labeled data and evaluating the model's performance using appropriate metrics.

## 📂 Project Structure

```
IRIS Flower Classification/
│
├── data/
│   ├── iris.csv          # Original dataset
│   └── iris_cleaned.csv  # Cleaned dataset
├── models/
│   ├── best_iris_classifier.pkl  # Trained model
│   └── scaler.pkl               # Feature scaler
├── iris_classification_pipeline.py  # Main pipeline implementation
├── iris_classification_notebook.ipynb  # Jupyter notebook with analysis
├── demo_prediction.py  # Demo script for making predictions
└── README.md
```

## 🧠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / Seaborn (for visualization)
- Jupyter Notebook

## 📊 Dataset

The dataset contains sepal and petal measurements of Iris flowers:
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

It is a standard dataset widely used for introductory classification tasks.

## ⚙️ How to Run

### Prerequisites

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter joblib
```

### Running the Analysis

1. **Run the main pipeline:**
   ```bash
   python iris_classification_pipeline.py
   ```

2. **Open the Jupyter notebook for detailed analysis:**
   ```bash
   jupyter notebook iris_classification_notebook.ipynb
   ```

3. **Try the demo prediction:**
   ```bash
   python demo_prediction.py
   ```

## 🏆 Model Performance

The project evaluates multiple classification algorithms:
- Logistic Regression
- K-Nearest Neighbors (Best performing)
- Decision Tree
- Support Vector Machine
- Random Forest

The K-Nearest Neighbors model achieved the highest accuracy of 100% on the test set.

## 📈 Key Features

- Complete ML pipeline from data loading to model deployment
- Comprehensive data exploration and visualization
- Multiple model comparison and evaluation
- Proper train/test split with stratification
- Feature scaling for improved performance
- Model persistence for future predictions
- Interactive demo for trying new predictions

## 🎯 Expected Outcome

A trained ML model capable of predicting the species of an Iris flower with high accuracy, clear evaluation metrics showing model performance, and a structured and well-documented machine learning pipeline.