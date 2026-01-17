import fastf1
import pandas as pd
import numpy as np
import logging
from src.engine.monte_carlo import StrategySolver
from src.engine.estimator import ParameterEstimator

logger = logging.getLogger(__name__)

class HistoricalAnalyzer:
    def __init__(self, cache_dir="/tmp/fastf1_cache"):
        self.solver = StrategySolver()
        self.estimator = ParameterEstimator()
        fastf1.Cache.enable_cache(cache_dir)
        
    def analyze_driver_race(self, year: int, circuit: str, driver_code: str):
        """
        Fetches race data and compares Actual vs Oracle strategy.
        """
        try:
            # 1. Fetch Session
            session = fastf1.get_session(year, circuit, 'R')
            session.load(telemetry=False, laps=True, weather=False)
            
            # 2. Get Driver Laps
            laps = session.laps.pick_driver(driver_code)
            if laps.empty:
                return {"error": f"No data for driver {driver_code}"}
                
            # 3. Identify Pit Stops
            pit_laps = laps[laps['PitOutTime'].notna()]['LapNumber'].tolist()
            actual_strategies = []
            
            # Group stints
            stints = laps.groupby('Stint')
            for stint_id, stint_data in stints:
                actual_strategies.append({
                    "compound": stint_data['Compound'].iloc[0],
                    "start_lap": int(stint_data['LapNumber'].min()),
                    "end_lap": int(stint_data['LapNumber'].max()),
                    "length": len(stint_data)
                })
            
            # 4. Oracle Simulation at First Pit Window
            # We assume the decision point is 2 laps before the actual pit
            decision_lap = int(pit_laps[0] - 2) if pit_laps else 15
            if decision_lap < 1: decision_lap = 10
            
            # Get state at decision lap
            state_slice = laps[laps['LapNumber'] == decision_lap]
            if state_slice.empty: # Fallback
                current_age = 15
                current_comp = "MEDIUM"
            else:
                current_age = int(state_slice['TyreLife'].iloc[0])
                current_comp = state_slice['Compound'].iloc[0]
                
            # Run Oracle
            total_laps = int(session.total_laps)
            pit_loss = 22.0 # Generic avg
            
            oracle_results = self.solver.run_simulation(
                current_lap=decision_lap,
                total_laps=total_laps,
                current_tyre_age=current_age,
                current_compound=current_comp,
                estimator_state=self.estimator,
                pit_loss=pit_loss,
                n_sims=100
            )
            
            # Determine Best Oracle Strategy
            best_strat_name = min(oracle_results, key=oracle_results.get)
            
            return {
                "driver": driver_code,
                "race": circuit,
                "actual_pits": pit_laps,
                "stint_history": actual_strategies,
                "oracle_decision_lap": decision_lap,
                "oracle_recommendation": best_strat_name,
                "oracle_data": oracle_results
            }
            
        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            return {"error": str(e)}

    def get_drivers(self, year, circuit):
        try:
            session = fastf1.get_session(year, circuit, 'R')
            session.load(telemetry=False, laps=False, weather=False)
            return sorted(session.results['Abbreviation'].unique().tolist())
        except:
            return ["VER", "LEC", "HAM", "NOR", "SAI", "RUS", "ALO", "PIA"]
