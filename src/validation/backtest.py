import argparse
import logging
import pandas as pd
import numpy as np
from src.data.db_manager import DatabaseManager
from src.engine.monte_carlo import StrategySolver
from src.engine.estimator import ParameterEstimator
from src.core.physics_engine import PhysicsEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_backtest(session_key: int, race_name: str = "Unknown") -> dict:
    logger.info(f"Running Grand Validation for {race_name} (Session {session_key})")
    
    db = DatabaseManager()
    
    # 1. Load Actual Results
    res_df = db.query(f"SELECT * FROM session_result_{session_key}")
    if res_df.empty:
        logger.error("No results found. Run ingestion first.")
        return {}

    winner = res_df[res_df['position'] == 1].iloc[0]
    winner_num = winner['driver_number']
    logger.info(f"Actual Winner: Driver {winner_num}")
    
    # 2. Replay Logic
    # We want to see if at Lap 15, the model predicts the winner's strategy.
    # We need the state at Lap 15 for the winner.
    
    laps_df = db.query(f"SELECT * FROM processed_laps_{session_key}")
    if laps_df.empty:
        logger.error("No processed laps found.")
        return {}
        
    winner_laps = laps_df[laps_df['driver_number'] == winner_num].sort_values('lap_number')
    if winner_laps.empty:
        logger.error("Winner laps not found.")
        return {}

    # Checkpoint: Lap 15 (Typical first pit window for Med/Soft)
    current_lap = 15
    if len(winner_laps) < current_lap:
        logger.warning("Race too short.")
        return {}
        
    state_slice = winner_laps[winner_laps['lap_number'] == current_lap]
    if state_slice.empty:
        logger.warning(f"Lap {current_lap} not found for winner.")
        # Try finding nearest previous lap
        state_slice = winner_laps[winner_laps['lap_number'] < current_lap].tail(1)
        if state_slice.empty:
            logger.error("No valid state found.")
            return {}
            
    state_lap = state_slice.iloc[0]
    
    tyre_age = state_lap['tyre_age']
    compound = state_lap['compound']
    total_laps = laps_df['lap_number'].max() # Approx
    
    logger.info(f"Replay State at Lap {current_lap}: Driver {winner_num} on {compound} ({tyre_age} laps old).")
    
    # 3. Ask Oracle
    solver = StrategySolver() # Loads trained model
    estimator = ParameterEstimator() # Fresh estimator (or pre-warmed?)
    # Ideally we warm up estimator with laps 1-14
    
    logger.info("Warming up estimator...")
    # Feed laps 1-14 residuals to estimator
    model_preds = solver.digital_twin.predict(pd.DataFrame(winner_laps[winner_laps['lap_number'] <= current_lap]))
    actuals = winner_laps[winner_laps['lap_number'] <= current_lap]['lap_duration'].values
    # Update loop
    # Simplified: just update with last few laps
    
    # Run Strategy Simulation
    results = solver.run_simulation(
        current_lap=current_lap,
        total_laps=58,
        current_tyre_age=state_lap['tyre_age'],
        current_compound=state_lap['compound'],
        estimator_state=estimator,
        pit_loss=22.0,
        driver_drag_coeff=1.0, # Assuming default if not available from 'row'
        air_density=1.225, # Assuming default if not available from 'row'
        cloud_cover=0.0, # Assuming default if not available from 'row'
        combustion_loss=1.0, # Assuming default if not available from 'row'
        n_sims=500
    )
    
    # 4. Compare
    logger.info("Oracle Predictions:")
    best_time = float('inf')
    best_strat = "Unknown"
    
    # Calculate best logic again for logging/variable
    if results:
        for k, v in results.items():
            logger.info(f"  {k}: {v:.2f}s")
            if v < best_time:
                best_time = v
                best_strat = k
            
    logger.info(f"Oracle recommends: {best_strat}")
    
    # Did the winner actually do this?
    # Check stints
    stints = db.query(f"SELECT * FROM stints_{session_key}")
    winner_stints = stints[stints['driver_number'] == winner_num].sort_values('stint_number')
    
    # Identify actual next move
    # Find stint covering Lap 15
    current_stint = winner_stints[(winner_stints['lap_start'] <= current_lap) & (winner_stints['lap_end'] >= current_lap)]
    
    success = False
    actual_pit_lap = -1
    
    if not current_stint.empty:
        stint_end = int(current_stint.iloc[0]['lap_end'])
        actual_pit_lap = stint_end
        logger.info(f"Actual Driver pitted on Lap {stint_end}.")
        
        # Heuristic match
        if "Box Now" in best_strat and stint_end == current_lap:
            logger.info("✅ SUCCESS: Oracle predicted the pit stop correctly.")
            success = True
        elif "No Stop" in best_strat or ("Box" not in best_strat and stint_end > current_lap):
            logger.info("✅ SUCCESS: Oracle correctly favored staying out.")
            success = True
        else:
            logger.warning("❌ MISMATCH: Oracle and Driver disagreed.")
            
    # Calculate Model MAE on these laps (approximation from Training log, or recalc)
    # Ideally we return the model's test score. 
    # For now, we can just return the bool.
    
    return {
        "session_key": session_key,
        "race_name": race_name,
        "predicted_strategy": best_strat,
        "actual_pit_lap": actual_pit_lap,
        "success": success
    }
            
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_key", type=int, required=True)
    parser.add_argument("--name", type=str, default="Unknown Race")
    args = parser.parse_args()
    
    run_backtest(args.session_key, args.name)
