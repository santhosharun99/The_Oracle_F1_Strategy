import argparse
import logging
import pandas as pd
import time
import os
from src.data.openf1_client import OpenF1Client
from src.data.ingest_race import ingest_race
from src.data.update_weather import update_weather
from src.data.processor import DataProcessor
from src.models.train_digital_twin import train_digital_twin_model
from src.validation.backtest import run_backtest

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_season_benchmark(year: int, limit: int = None):
    logger.info(f"Starting Season Benchmark for {year}...")
    
    # 1. Fetch All Sessions
    client = OpenF1Client()
    sessions = client._get("sessions", params={"year": year, "session_name": "Race"})
    
    # Filter for unique sessions (sometimes duplicates exist)
    # Convert to DF for easier handling
    sdf = pd.DataFrame(sessions)
    if sdf.empty:
        logger.error("No sessions found.")
        return
        
    sdf = sdf.sort_values('date_start')
    
    results = []
    
    count = 0
    for idx, row in sdf.iterrows():
        if limit and count >= limit:
            break
            
        session_key = row['session_key']
        country = row['country_name']
        circuit = row['circuit_short_name']
        logger.info(f"=== Processing Race {count+1}: {country} ({circuit}) - Session {session_key} ===")
        
        try:
            # A. Ingestion
            logger.info("STEP 1: Ingestion")
            # Check if car_data table exists (simple heuristic for idempotency)
            from src.data.db_manager import DatabaseManager
            db = DatabaseManager()
            try:
                # If we have car data for this session, assume ingestion is done
                # We can refine this to check row counts, but exactence is a good start for a restart.
                test = db.query(f"SELECT 1 FROM car_data_{session_key} LIMIT 1")
                if not test.empty:
                    logger.info("Data already ingested. Skipping download.")
                else:
                    ingest_race(year=year, country=country, session_name="Race")
            except:
                 ingest_race(year=year, country=country, session_name="Race")
            
            # B. Weather Update (God-Tier Physics)
            logger.info("STEP 2: Weather Update")
            update_weather(session_key=session_key, country=country, date_str=row['date_start'].split("T")[0])
            
            # C. Processing
            logger.info("STEP 3: Processing & Features")
            proc = DataProcessor(session_key)
            proc.load_raw_data()
            proc.process_laps()
            proc.save_processed()
            
            # D. Training
            logger.info("STEP 4: model Training")
            train_digital_twin_model(session_key)
            
            # E. Validation
            logger.info("STEP 5: Backtest")
            bt_res = run_backtest(session_key, race_name=f"{country} {year}")
            
            if bt_res:
                bt_res['circuit'] = circuit
                bt_res['country'] = country
                results.append(bt_res)
                logger.info(f"Race Result: {bt_res}")
            else:
                 logger.warning("Backtest returned no results.")
                 
        except Exception as e:
            logger.error(f"FAILED Race {country}: {e}", exc_info=True)
            
        count += 1
        time.sleep(2) # Ease API limits
        
    # Generate Report
    if results:
        df_res = pd.DataFrame(results)
        df_res.to_csv(f"data/season_benchmark_{year}.csv", index=False)
        
        success_rate = df_res['success'].mean() * 100
        total_races = len(df_res)
        wins = df_res['success'].sum()
        
        report = f"""# Season Benchmark Report ({year})
**Total Races Processed**: {total_races}
**Strategy Win Rate**: {success_rate:.1f}% ({wins}/{total_races})

## Detailed Results
| Race | Circuit | Prediction | Actual Pit Lap | Success |
|------|---------|------------|----------------|---------|
"""
        for _, r in df_res.iterrows():
            status = "✅" if r['success'] else "❌"
            report += f"| {r['country']} | {r['circuit']} | {r['predicted_strategy']} | {r['actual_pit_lap']} | {status} |\n"
            
        with open(f"data/season_report_{year}.md", "w") as f:
            f.write(report)
            
        logger.info(f"Benchmark Complete. Win Rate: {success_rate:.1f}%")
        logger.info(f"Report saved to data/season_report_{year}.md")
    else:
        logger.error("No results generated.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--limit", type=int, default=None)
    
    args = parser.parse_args()
    run_season_benchmark(args.year, args.limit)
