"""
Iris Flower Classification Pipeline
===================================

This module implements a complete machine learning pipeline for classifying
Iris flower species based on sepal and petal measurements.

The pipeline includes:
- Data loading and preprocessing
- Feature engineering
- Model training and evaluation
- Prediction functionality

Models evaluated:
- Logistic Regression
- K-Nearest Neighbors (Best performing)
- Decision Tree
- Support Vector Machine
- Random Forest

Dataset: Iris flower dataset with 3 species (setosa, versicolor, virginica)
Features: sepal length, sepal width, petal length, petal width
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import joblib
import os


class IrisClassifier:
    """
    A class to handle the complete Iris flower classification pipeline.
    """
    
    def __init__(self, model_type='knn'):
        """
        Initialize the classifier with a specific model type.
        
        Args:
            model_type (str): Type of model to use ('logistic', 'knn', 'tree', 'svm', 'forest')
        """
        self.model_type = model_type
        self.model = self._initialize_model(model_type)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def _initialize_model(self, model_type):
        """
        Initialize the specified model.
        
        Args:
            model_type (str): Type of model to initialize
            
        Returns:
            model: Initialized model instance
        """
        models = {
            'logistic': LogisticRegression(random_state=42),
            'knn': KNeighborsClassifier(n_neighbors=3),
            'tree': DecisionTreeClassifier(random_state=42),
            'svm': SVC(random_state=42),
            'forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        if model_type not in models:
            raise ValueError(f"Model type '{model_type}' not recognized. Use one of {list(models.keys())}")
            
        return models[model_type]
    
    def load_data(self, file_path='data/iris_cleaned.csv'):
        """
        Load the Iris dataset.
        
        Args:
            file_path (str): Path to the CSV file containing the dataset
            
        Returns:
            tuple: Features (X) and target (y)
        """
        df = pd.read_csv(file_path)
        
        # Extract features and target
        feature_columns = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
        X = df[feature_columns]
        y = df['species']
        
        return X, y
    
    def preprocess_data(self, X_train, X_test=None):
        """
        Preprocess the data by scaling features.
        
        Args:
            X_train (DataFrame): Training features
            X_test (DataFrame, optional): Test features
            
        Returns:
            tuple: Scaled training features and optionally scaled test features
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Train the model on the provided data.
        
        Args:
            X (DataFrame): Features
            y (Series): Target variable
            test_size (float): Proportion of data to use for testing
            random_state (int): Random state for reproducibility
            
        Returns:
            dict: Training results including metrics and predictions
        """
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Preprocess the data
        X_train_scaled, X_test_scaled = self.preprocess_data(X_train, X_test)
        
        # Train the model
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Store results
        results = {
            'model_type': self.model_type,
            'accuracy': accuracy,
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'y_test': y_test,
            'y_pred': y_pred,
            'X_test': X_test_scaled
        }
        
        return results
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X (array-like): Features for prediction
            
        Returns:
            array: Predicted classes
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions.")
        
        # Scale the input data
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """
        Make probability predictions on new data.
        
        Args:
            X (array-like): Features for prediction
            
        Returns:
            array: Prediction probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions.")
        
        # Scale the input data
        X_scaled = self.scaler.transform(X)
        
        # Get prediction probabilities if the model supports it
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_scaled)
        else:
            raise AttributeError(f"The {self.model_type} model does not support probability predictions.")
    
    def save_model(self, filepath):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path where to save the model
        """
        model_package = {
            'model': self.model,
            'scaler': self.scaler,
            'model_type': self.model_type,
            'is_trained': self.is_trained
        }
        joblib.dump(model_package, filepath)
    
    def load_model(self, filepath):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path from where to load the model
        """
        model_package = joblib.load(filepath)
        self.model = model_package['model']
        self.scaler = model_package['scaler']
        self.model_type = model_package['model_type']
        self.is_trained = model_package['is_trained']


def evaluate_multiple_models(file_path='data/iris_cleaned.csv'):
    """
    Evaluate multiple models and return their performance metrics.
    
    Args:
        file_path (str): Path to the dataset file
        
    Returns:
        dict: Performance metrics for all models
    """
    # Initialize classifier
    X, y = load_data(file_path)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize models
    models = {
        'Logistic Regression': IrisClassifier('logistic'),
        'K-Nearest Neighbors': IrisClassifier('knn'),
        'Decision Tree': IrisClassifier('tree'),
        'Support Vector Machine': IrisClassifier('svm'),
        'Random Forest': IrisClassifier('forest')
    }
    
    results = {}
    
    for name, classifier in models.items():
        # Preprocess the data
        X_train_scaled, X_test_scaled = classifier.preprocess_data(X_train, X_test)
        
        # Train the model
        classifier.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = classifier.model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'accuracy': accuracy,
            'classifier': classifier
        }
    
    return results


def load_data(file_path='data/iris_cleaned.csv'):
    """
    Helper function to load data directly.
    
    Args:
        file_path (str): Path to the dataset file
        
    Returns:
        tuple: Features (X) and target (y)
    """
    df = pd.read_csv(file_path)
    
    # Extract features and target
    feature_columns = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    X = df[feature_columns]
    y = df['species']
    
    return X, y


def main():
    """
    Main function to demonstrate the complete pipeline.
    """
    print("Iris Flower Classification Pipeline")
    print("=" * 40)
    
    # Create an instance of the classifier with the best performing model (KNN)
    classifier = IrisClassifier(model_type='knn')
    
    # Load the data
    print("\nLoading data...")
    X, y = classifier.load_data()
    print(f"Dataset shape: {X.shape}")
    print(f"Target classes: {y.unique()}")
    
    # Train the model
    print("\nTraining the model...")
    results = classifier.train(X, y)
    
    print(f"\nModel: {results['model_type']}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"\nClassification Report:\n{results['classification_report']}")
    
    # Evaluate multiple models for comparison
    print("\nEvaluating all models for comparison...")
    all_results = evaluate_multiple_models()
    
    print("\nModel Comparison:")
    print("-" * 30)
    for model_name, result in sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        print(f"{model_name:<25}: {result['accuracy']:.4f}")
    
    # Save the best model
    model_path = 'models/best_iris_classifier.pkl'
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    classifier.save_model(model_path)
    print(f"\nBest model saved to: {model_path}")
    
    # Demonstrate prediction on new data
    print("\nDemonstration: Making predictions on sample data...")
    sample_data = np.array([[5.1, 3.5, 1.4, 0.2],  # Likely setosa
                           [6.2, 2.8, 4.8, 1.8],  # Likely versicolor
                           [7.2, 3.0, 5.8, 1.6]]) # Likely virginica
    
    predictions = classifier.predict(sample_data)
    print("Sample predictions:")
    for i, pred in enumerate(predictions):
        print(f"  Sample {i+1}: {pred}")


if __name__ == "__main__":
    main()