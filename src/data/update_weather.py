from src.data.open_meteo_client import OpenMeteoClient, TRACK_COORDINATES
from src.data.db_manager import DatabaseManager
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def update_weather(session_key=9197, country="Abu Dhabi", date_str="2023-11-26"):
    logger.info("Updating weather with new features (Cloud Cover)...")
    meteo = OpenMeteoClient()
    db = DatabaseManager()
    
    coords = TRACK_COORDINATES.get(country)
    if not coords:
        logger.error("Coords not found")
        return

    df = meteo.get_historical_weather(
        latitude=coords["latitude"],
        longitude=coords["longitude"],
        date=date_str
    )
    
    if not df.empty:
        db.save_dataframe(df, f"weather_historical_{session_key}")
        logger.info("Weather updated successfully.")
    else:
        logger.error("Empty weather df")

if __name__ == "__main__":
    update_weather()
