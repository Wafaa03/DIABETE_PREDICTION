# ml_model/train_model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

def train_and_save_model():
    # Load data

    df = pd.read_csv("ml_model/diabetes.csv")
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Train
    scaler = StandardScaler().fit(X)
    model = RandomForestClassifier().fit(scaler.transform(X), y)
    
    # Save
    joblib.dump(model, 'ml_model/diabetes_model.pkl')
    joblib.dump(scaler, 'ml_model/scaler.pkl')
    print("Model trained and saved!")

if __name__ == '__main__':
    train_and_save_model()