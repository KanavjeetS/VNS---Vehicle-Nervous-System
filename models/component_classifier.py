import xgboost as xgb
import psutil
import os
import pickle
from config import Config

class ComponentClassifier:
    def __init__(self):
        self.model = xgb.XGBClassifier(
            objective='binary:logistic',
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            use_label_encoder=False,
            eval_metric='logloss'
        )
    
    def train(self, X_train, y_train):
        print("Training Component Classifier (XGBoost)...")
        self.model.fit(X_train, y_train)
        
    def save(self, path=None):
        if path is None:
            path = os.path.join(Config.MODEL_DIR, "component_classifier.json")
        self.model.save_model(path)
        print(f"Model saved to {path}")
        
    def load(self, path=None):
        if path is None:
            path = os.path.join(Config.MODEL_DIR, "component_classifier.json")
        if os.path.exists(path):
            self.model.load_model(path)
            print("Model loaded.")
        else:
            print(f"Model file not found at {path}")

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
