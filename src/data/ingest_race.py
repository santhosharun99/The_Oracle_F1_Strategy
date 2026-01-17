import argparse
import logging
import pandas as pd
from datetime import datetime
from src.data.openf1_client import OpenF1Client
from src.data.open_meteo_client import OpenMeteoClient, TRACK_COORDINATES
from src.data.db_manager import DatabaseManager

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def ingest_race(year: int, country: str, session_name: str = "Race"):
    logger.info(f"Starting ingestion for {country} {year} - {session_name}")
    
    # Initialize clients
    f1_client = OpenF1Client()
    meteo_client = OpenMeteoClient()
    db = DatabaseManager()
    
    # 1. Get Session Info
    session = f1_client.get_session(year=year, session_name=session_name)
    # Filter by country if provided (OpenF1 get_session by year returns all sessions for that year if we don't handle it precisely)
    # But my client 'get_session' only took year and session_name. I should update it or handle filtering here.
    # Actually, OpenF1 sessions?year=... returns a list. My client returns the first one. 
    # This is a bit risky. I should verify the country.
    
    # Let's re-fetch with country filter if possible or just filter locally.
    # OpenF1 params: country_name (case sensitive?)
    # Let's adjust usage of client or update client.
    # Updating client usage pattern: passing extra params to _get is generic.
    # But `get_session` method in client was specific.
    # Let's just fetch all sessions for the year and filter.
    
    all_sessions = f1_client._get("sessions", params={"year": year, "session_name": session_name})
    target_session = None
    for s in all_sessions:
        if s.get("country_name") == country:
            target_session = s
            break
            
    if not target_session:
        logger.error(f"Session not found for {country} {year}.")
        return

    session_key = target_session["session_key"]
    meeting_key = target_session["meeting_key"]
    circuit_key = target_session["circuit_key"]
    date_start = target_session["date_start"]
    logger.info(f"Found session {session_key} (Meeting: {meeting_key}) at {target_session['circuit_short_name']}")
    
    # Save session info
    db.save_dataframe(pd.DataFrame([target_session]), "sessions", if_exists="append")

    # 2. Fetch Data
    logger.info("Fetching laps...")
    laps_df = f1_client.get_laps(session_key)
    db.save_dataframe(laps_df, f"laps_{session_key}")

    logger.info("Fetching weather...")
    weather_df = f1_client.get_weather(session_key)
    db.save_dataframe(weather_df, f"weather_{session_key}")
    
    logger.info("Fetching stents...")
    stints_df = f1_client.get_stints(session_key)
    db.save_dataframe(stints_df, f"stints_{session_key}")
    
    logger.info("Fetching pit stops...")
    pit_df = f1_client.get_pit_stops(session_key)
    db.save_dataframe(pit_df, f"pit_stops_{session_key}")
    
    logger.info("Fetching intervals...")
    intervals_df = f1_client.get_intervals(session_key)
    db.save_dataframe(intervals_df, f"intervals_{session_key}")

    logger.info("Fetching race control...")
    rc_df = f1_client.get_race_control(session_key)
    db.save_dataframe(rc_df, f"race_control_{session_key}")

    logger.info("Fetching session results...")
    res_df = f1_client.get_session_result(session_key)
    db.save_dataframe(res_df, f"session_result_{session_key}")

    logger.info("Fetching starting grid...")
    grid_df = f1_client.get_starting_grid(session_key)
    db.save_dataframe(grid_df, f"starting_grid_{session_key}")

    logger.info("Fetching overtakes...")
    overtakes_df = f1_client.get_overtakes(session_key)
    db.save_dataframe(overtakes_df, f"overtakes_{session_key}")

    logger.info("Fetching team radio...")
    radio_df = f1_client.get_team_radio(session_key)
    db.save_dataframe(radio_df, f"team_radio_{session_key}")
    
    # Position data is high frequency? Check docs. "Provides driver positions throughout a session".
    # Docs say sample URL has position<=3. It's time-series.
    logger.info("Fetching position data...")
    pos_df = f1_client.get_position(session_key)
    db.save_dataframe(pos_df, f"position_{session_key}")

    # 3. Fetch Car Data & Location (Large Datasets)
    # We might want to iterate by driver to break it down, or just fetch all?
    # OpenF1: "Some data about each car... sample rate 3.7Hz".
    # For a full race, it's heavy. Let's fetch by driver.
    
    drivers_df = f1_client.get_drivers(session_key)
    db.save_dataframe(drivers_df, f"drivers_{session_key}")
    
    if not drivers_df.empty and "driver_number" in drivers_df.columns:
        driver_numbers = drivers_df["driver_number"].unique()
    else:
        logger.warning("Driver numbers not found in dataframe - Trying fallback or skipping detailed car data.")
        driver_numbers = []
    logger.info(f"Fetching car data for {len(driver_numbers)} drivers...")
    
    logger.info(f"Fetching car data for {len(driver_numbers)} drivers...")
    
    for driver in driver_numbers:
        logger.info(f"  Fetching for Driver {driver}...")
        try:
            cd = f1_client.get_car_data(session_key, driver_number=driver)
            if not cd.empty:
                db.save_dataframe(cd, f"car_data_{session_key}", if_exists="append")
                
            loc = f1_client.get_location(session_key, driver_number=driver)
            if not loc.empty:
                db.save_dataframe(loc, f"location_{session_key}", if_exists="append")
        except Exception as e:
            logger.error(f"Failed to fetch/save data for driver {driver}: {e}")

    # 4. Fetch Historical Weather (OpenMeteo)
    # Find matching track in TRACK_COORDINATES
    # Need fuzzy match or a mapping. target_session["location"] or "country_name"
    # Using 'country' passed to function for now, or match from dict keys.
    
    matched_coords = None
    # Try country name
    if country in TRACK_COORDINATES:
        matched_coords = TRACK_COORDINATES[country]
    else:
        # Try finding key in location
        loc_name = target_session.get("location", "")
        for k, v in TRACK_COORDINATES.items():
            if k in loc_name:
                matched_coords = v
                break
    
    if matched_coords:
        logger.info(f"Fetching historical weather from OpenMeteo for {country}...")
        # OpenF1 date is ISO8601, e.g., 2023-09-17T12:00:00
        # OpenMeteo needs YYYY-MM-DD
        date_str = date_start.split("T")[0]
        
        hist_weather = meteo_client.get_historical_weather(
            latitude=matched_coords["latitude"],
            longitude=matched_coords["longitude"],
            date=date_str
        )
        db.save_dataframe(hist_weather, f"weather_historical_{session_key}")
    else:
        logger.warning(f"No coordinates found for {country}. Skipping OpenMeteo.")

    logger.info("Ingestion complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest F1 Race Data")
    parser.add_argument("--year", type=int, required=True, help="Race Year")
    parser.add_argument("--country", type=str, required=True, help="Country Name (e.g., Bahrain, Singapore)")
    parser.add_argument("--session", type=str, default="Race", help="Session Name")
    
    args = parser.parse_args()
    
    ingest_race(args.year, args.country, args.session)
