import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from config import Config

class TireClassifier:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    
    def train(self, X_train, y_train):
        print("Training Tire Classifier (Random Forest)...")
        self.model.fit(X_train, y_train)
        
    def save(self, path=None):
        if path is None:
            path = os.path.join(Config.MODEL_DIR, "tire_classifier.pkl")
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Tire model saved to {path}")
        
    def load(self, path=None):
        if path is None:
            path = os.path.join(Config.MODEL_DIR, "tire_classifier.pkl")
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.model = pickle.load(f)
            print("Tire Model loaded.")
        else:
            print(f"Tire Model file not found at {path}")

    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)
