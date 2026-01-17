
import argparse
import logging
from src.data.db_manager import DatabaseManager
from src.models.digital_twin import DigitalTwinModel
import pickle
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_digital_twin_model(session_key: int):
    # 1. Load Data
    db = DatabaseManager()
    laps_table = f"processed_laps_{session_key}"
    
    logger.info(f"Loading training data from {laps_table}...")
    try:
        df = db.query(f"SELECT * FROM {laps_table}")
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return

    if df.empty:
        logger.error("No data found.")
        return
        
    logger.info(f"Loaded {len(df)} samples.")
    
    # 2. Train Model
    model = DigitalTwinModel()
    model.train(df)
    
    # 3. Save Model
    model.save_model("data/digital_twin.json")
    logger.info("Model saved to data/digital_twin.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_key", type=int, required=True)
    args = parser.parse_args()
    
    train_model(args.session_key)
