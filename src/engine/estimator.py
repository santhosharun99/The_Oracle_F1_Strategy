import numpy as np
from dataclasses import dataclass

@dataclass
class FilterState:
    degradation_factor: float # Multiplier for tyre degradation (1.0 = nominal)
    pace_offset: float        # Constant time offset (e.g. driver is just slow today)
    covariance: np.ndarray

class ParameterEstimator:
    """
    Estimates hidden state (Tyre Deg, Pace Offset) using a Kalman Filter.
    """
    def __init__(self):
        # State: [deg_factor, pace_offset]
        # Initial estimate: factor=1.0, offset=0.0
        self.state = np.array([1.0, 0.0])
        
        # Initial covariance (High uncertainty)
        self.P = np.eye(2) * 0.1
        
        # Process Noise (Q): How much the state changes naturally per lap
        # Deg factor changes slowly (0.001 variance), Offset changes little (0.01)
        self.Q = np.diag([0.001, 0.01])
        
        # Measurement Noise (R): How noisy is a single lap time?
        # A driver's consistency is usually within 0.1s - 0.3s
        self.R = 0.2

    def predict(self):
        # State transition: x_k = x_{k-1} (Constant model)
        # P = P + Q
        self.P = self.P + self.Q

    def update(self, actual_lap_time: float, predicted_lap_time: float, tyre_age_delta: float):
        """
        Update state based on measurement residual.
        
        We assume a simplified linear observation model:
        LapTime = Predicted_Base + (DegFactor * Deg_Per_Lap * Age) + Offset
        
        Residual (y) = Actual - Predicted_Nominal
        H (Jacobian) = [ d(LapTime)/d(Deg), d(LapTime)/d(Offset) ]
        
        But 'predicted_lap_time' from XGBoost already includes 'nominal deg'.
        So: Predicted_Nominal = Base + 1.0 * Deg_Effect
        Actual = Base + Factor * Deg_Effect + Offset
        Actual - Predicted_Nominal = (Factor - 1.0) * Deg_Effect + Offset
        
        We need 'Deg_Effect' (how much time 1 lap of scrub adds). 
        Approx 0.08s/lap (Softs) to 0.02s/lap (Hards).
        """
        # Approx deg effect per lap magnitude (Sensitivity)
        # This is a bit hacky without exact gradients from XGBoost, but sufficient for estimation.
        deg_sensitivity = 0.05 * tyre_age_delta # estimated impact of tyre age on laptime
        
        # H = [deg_sensitivity, 1.0]
        H = np.array([deg_sensitivity, 1.0])
        
        # Residual
        y = actual_lap_time - predicted_lap_time
        
        # Kalman Gain
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T / S
        
        # Update State
        self.state = self.state + K * y
        
        # Update Covariance
        I = np.eye(2)
        self.P = (I - np.outer(K, H)) @ self.P
        
        return self.state

    def get_adjusted_prediction(self, nominal_prediction: float, tyre_age_delta: float) -> float:
        """
        Apply estimated parameters to a nominal prediction.
        """
        deg_factor, offset = self.state
        # Adjustment = (Factor - 1.0) * Deg_Effect + Offset
        deg_sensitivity = 0.05 * tyre_age_delta
        adjustment = (deg_factor - 1.0) * deg_sensitivity + offset
        
        return nominal_prediction + adjustment
