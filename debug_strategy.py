import sys
import os
import pandas as pd
import logging

# Add project root
sys.path.append(os.getcwd())

from src.engine.monte_carlo import StrategySolver
from src.engine.estimator import ParameterEstimator

# Mocking State for Carlos Sainz (Ferrari) - Bahrain 2023
# Lap 15: He is on Softs (Start tyre). 
# Reality: He pits Lap 17 for Hards. (2 stop strategy: S -> H -> H)
# If Model says "No Stop" (stay on Softs till end), it's WRONG.

def debug_strategy():
    print("=== Strategy Bias Debug ===")
    
    current_lap = 14
    total_laps = 57
    start_tyre_age = 14
    compound = "SOFT"
    pit_loss = 23.0 # Bahrain avg
    
    solver = StrategySolver()
    estimator = ParameterEstimator()
    
    print(f"Scenario: Lap {current_lap}/{total_laps} | Compound: {compound} | Age: {start_tyre_age}")
    print(f"Pit Loss Penalty: {pit_loss}s")
    
    # Run Simulation
    results = solver.run_simulation(
        current_lap=current_lap,
        total_laps=total_laps,
        current_tyre_age=start_tyre_age,
        current_compound=compound,
        estimator_state=estimator,
        pit_loss=pit_loss,
        n_sims=50 # Low for debug speed
    )
    
    print("\nResults:")
    for k, v in results.items():
        print(f"{k}: {v:.2f}s")
        
    # Check logic
    no_stop_time = results.get("No Stop", 0)
    stop_soft_time = results.get("Box Now (Soft)", 99999)
    stop_hard_time = results.get("Box Now (Hard)", 99999)
    
    if no_stop_time < stop_hard_time:
        print("\n❌ FAIL: Model prefers No Stop (Running Softs for 57 laps?!?)")
        print("Diagnosis: Tyre Degradation model is likely under-penalizing high age.")
    else:
        print("\n✅ PASS: Model correctly suggests Boxing.")

if __name__ == "__main__":
    debug_strategy()
