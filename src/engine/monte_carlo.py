import numpy as np
import pandas as pd
from src.models.digital_twin import DigitalTwinModel
from src.engine.estimator import ParameterEstimator
from src.core.physics_engine import PhysicsEngine
import logging

logger = logging.getLogger(__name__)

class StrategySolver:
    def __init__(self, model_path: str = "data/digital_twin.json"):
        self.digital_twin = DigitalTwinModel()
        try:
            self.digital_twin.load_model(model_path)
            logger.info("Loaded Digital Twin model.")
        except Exception as e:
            logger.warning(f"Could not load Digital Twin model: {e}")
        
    def run_simulation(self, 
                       current_lap: int, 
                       total_laps: int, 
                       current_tyre_age: int, 
                       current_compound: str,
                       estimator_state: ParameterEstimator,
                       pit_loss: float = 22.0,
                       driver_drag_coeff: float = 1.0,
                       air_density: float = 1.225,
                       cloud_cover: float = 0.0,
                       combustion_loss: float = 1.0,
                       n_sims: int = 100) -> dict: # Reduced sims for MVP speed
        
        remaining_laps = total_laps - current_lap
        if remaining_laps <= 0:
            return {}

        strategies = [
            {"name": "No Stop", "pit_lap": -1, "next_compound": current_compound},
            {"name": "Box Now (Soft)", "pit_lap": current_lap, "next_compound": "SOFT"},
            {"name": "Box Now (Medium)", "pit_lap": current_lap, "next_compound": "MEDIUM"},
            {"name": "Box Now (Hard)", "pit_lap": current_lap, "next_compound": "HARD"},
        ]
        
        results = {}
        
        for strat in strategies:
            # Deterministic Simulation + Noise
            # We construct a DataFrame representing the future laps for this strategy
            laps_data = []
            
            curr_age = current_tyre_age
            curr_comp = current_compound
            cumulative_penalty = 0.0
            
            if strat["pit_lap"] == current_lap:
                cumulative_penalty += pit_loss
                curr_age = 0
                curr_comp = strat["next_compound"]
            
            for l in range(remaining_laps):
                lap_idx = current_lap + l + 1
                fuel_load = PhysicsEngine.calculate_fuel_load(lap_idx, total_laps)
                
                # Estimate dynamic forces (Conservative averages for strategy planning)
                # Coriolis/Eotvos/Slosh are effectively noise/track-constants at stint scale
                
                laps_data.append({
                    'tyre_age': curr_age,
                    'fuel_load': fuel_load,
                    'track_temperature': 30.0, # Placeholder
                    'air_temperature': 25.0,
                    'gap_ahead': 10.0, 
                    'drag_coefficient': driver_drag_coeff,
                    'air_density': air_density,
                    'cloud_cover': cloud_cover,
                    'combustion_loss': combustion_loss,
                    'coriolis_force': 0.05, # Representative small non-zero
                    'eotvos_effect': 0.0,
                    'slosh_stability': 0.1, # Moderate slosh
                    'compound': curr_comp
                })
                curr_age += 1
            
            if not laps_data:
                continue
                
            future_df = pd.DataFrame(laps_data)
            
            # Batch Predict
            base_preds = self.digital_twin.predict(future_df)
            
            # Apply Estimator
            adjusted_preds = []
            for i, pred in enumerate(base_preds):
                age = future_df.iloc[i]['tyre_age']
                comp = future_df.iloc[i]['compound']
                
                # Baseline Prediction
                adj = estimator_state.get_adjusted_prediction(pred, age)
                
                # --- TYRE CLIFF ENFORCER ---
                # XGBoost models often fail to predict the "cliff" where performance collapses
                # We enforce this with a heuristic penalty based on Pirelli guidelines
                
                max_life = 50 # Default (Hard)
                if comp == "SOFT": max_life = 25
                elif comp == "MEDIUM": max_life = 35
                
                if age > max_life:
                    # Exponential penalty: (Age - MaxLife)^2 * 0.1s
                    # e.g., 5 laps over = 2.5s penalty
                    excess = age - max_life
                    cliff_penalty = (excess ** 2) * 0.1
                    adj += cliff_penalty
                    
                adjusted_preds.append(adj)
            
            total_time = np.sum(adjusted_preds) + cumulative_penalty
            results[strat["name"]] = total_time
            
        return results
