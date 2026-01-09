"""
Demo script to showcase the Iris classifier predictions
"""

import numpy as np
import joblib
import pandas as pd

def load_trained_model():
    """
    Load the trained model and scaler from disk
    """
    try:
        # Load the model and scaler
        model = joblib.load('models/best_iris_classifier.pkl')
        scaler = joblib.load('models/scaler.pkl')
        print("Model and scaler loaded successfully!")
        return model, scaler
    except FileNotFoundError:
        print("Model files not found. Please run the training script first.")
        return None, None

def predict_iris_species(sepal_length, sepal_width, petal_length, petal_width):
    """
    Predict the species of an iris flower based on its measurements
    """
    model, scaler = load_trained_model()
    
    if model is None or scaler is None:
        return None
    
    # Prepare the input data
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Scale the input data
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    
    # Get prediction probabilities
    probabilities = model.predict_proba(input_scaled)[0]
    
    return prediction, probabilities

def main():
    print("Iris Flower Species Classifier Demo")
    print("=" * 40)
    
    # Example predictions
    examples = [
        [5.1, 3.5, 1.4, 0.2],  # Likely setosa
        [6.2, 2.8, 4.8, 1.8],  # Likely versicolor
        [7.2, 3.0, 5.8, 1.6]   # Likely virginica
    ]
    
    species_names = ['setosa', 'versicolor', 'virginica']
    
    print("\nMaking predictions on sample data:")
    for i, (sl, sw, pl, pw) in enumerate(examples):
        result = predict_iris_species(sl, sw, pl, pw)
        if result:
            prediction, probabilities = result
            print(f"\nSample {i+1}:")
            print(f"  Measurements: Sepal Length={sl}cm, Sepal Width={sw}cm, Petal Length={pl}cm, Petal Width={pw}cm")
            print(f"  Predicted Species: {prediction}")
            print("  Probabilities:")
            for j, species in enumerate(species_names):
                print(f"    {species}: {probabilities[j]:.4f}")

    print("\n" + "=" * 40)
    print("You can also try your own measurements!")
    print("Enter flower measurements to predict the species:")

    try:
        sl = float(input("Sepal Length (cm): "))
        sw = float(input("Sepal Width (cm): "))
        pl = float(input("Petal Length (cm): "))
        pw = float(input("Petal Width (cm): "))
        
        result = predict_iris_species(sl, sw, pl, pw)
        if result:
            prediction, probabilities = result
            print(f"\nPredicted Species: {prediction}")
            print("Probabilities:")
            for j, species in enumerate(species_names):
                print(f"  {species}: {probabilities[j]:.4f}")
    except ValueError:
        print("Invalid input. Please enter numeric values.")
    except KeyboardInterrupt:
        print("\nDemo ended by user.")

if __name__ == "__main__":
    main()