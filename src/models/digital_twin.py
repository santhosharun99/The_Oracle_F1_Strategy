import xgboost as xgb
import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from typing import Dict, Any

logger = logging.getLogger(__name__)

class DigitalTwinModel:
    def __init__(self):
        self.model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=6,
            early_stopping_rounds=50,
            device="cpu" # Use "mps" if available and supported by xgboost version, else cpu/cuda
        )
        # XGBoost MPS support is experimental/limited. CPU is fine for this size, or 'cuda' if NVIDIA.
        # On Mac M2, 'cpu' is fast enough for small F1 datasets (few thousand rows).

    def prepare_features(self, df: pd.DataFrame):
        """
        Convert categorical columns to numeric/one-hot.
        """
        # Features: tyre_age, fuel_load, track_temperature, gap_ahead, drag_coefficient, air_density, compound (one-hot)
        # Features: tyre_age, fuel_load, track_temperature, gap_ahead, drag_coefficient, air_density
        # New God-Tier Features: cloud_cover, combustion_loss, coriolis_force, eotvos_effect, slosh_stability
        
        # Ensure columns exist (defaults)
        defaults = {
            'gap_ahead': 10.0,
            'drag_coefficient': 1.0,
            'air_density': 1.225,
            'cloud_cover': 0.0,
            'combustion_loss': 1.0,
            'coriolis_force': 0.0,
            'eotvos_effect': 0.0,
            'slosh_stability': 0.0
        }
        
        for col, val in defaults.items():
            if col not in df.columns:
                df[col] = val
                
        feature_cols = ['tyre_age', 'fuel_load', 'track_temperature', 'gap_ahead', 
                        'drag_coefficient', 'air_density', 'cloud_cover', 'combustion_loss', 
                        'coriolis_force', 'eotvos_effect', 'slosh_stability', 'compound']
                        
        features = df[feature_cols].copy()
        features = pd.get_dummies(features, columns=['compound'], drop_first=True)
        return features

    def train(self, df: pd.DataFrame):
        """
        Train the model on historical lap data.
        """
        X = self.prepare_features(df)
        self.feature_columns = X.columns.tolist() # Save columns
        y = df['lap_duration']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        logger.info(f"Training on {len(X_train)} samples...")
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=100
        )
        
        preds = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        logger.info(f"Model MAE: {mae:.3f} seconds")
        
        return self.model

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """
        Batch prediction. Ensures features match training columns.
        """
        # Encode features
        X = self.prepare_features(features)
        
        # Align columns
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_columns]
        
        return self.model.predict(X)

    def save_model(self, path: str):
        import pickle
        # Save XGBoost model
        self.model.save_model(path)
        # Save columns
        with open(path + ".cols", "wb") as f:
            pickle.dump(self.feature_columns, f)

    def load_model(self, path: str):
        import pickle
        self.model.load_model(path)
        with open(path + ".cols", "rb") as f:
            self.feature_columns = pickle.load(f)
