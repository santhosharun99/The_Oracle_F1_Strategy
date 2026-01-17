import requests
import pandas as pd
from typing import Optional, Dict, Any, List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OpenMeteoClient:
    """
    Client for interacting with the Open-Meteo API to fetch historical weather data.
    """
    BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

    def __init__(self):
        self.session = requests.Session()

    def get_historical_weather(self, latitude: float, longitude: float, date: str) -> pd.DataFrame:
        """
        Fetch hourly historical weather data for a specific location and date.
        Date should be in 'YYYY-MM-DD' format.
        """
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": date,
            "end_date": date,
            "hourly": "temperature_2m,relative_humidity_2m,rain,surface_pressure,wind_speed_10m,wind_direction_10m,soil_temperature_0cm,cloud_cover"
        }
        
        try:
            response = self.session.get(self.BASE_URL, params=params)
            response.raise_for_status()
            data = response.json()
            
            hourly = data.get("hourly", {})
            df = pd.DataFrame(hourly)
            
            # The API returns 'time' as a list of strings. Convert to datetime.
            if "time" in df.columns:
                df["time"] = pd.to_datetime(df["time"])
                
            return df
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching weather data: {e}")
            return pd.DataFrame()

# Example coordinates for some F1 tracks
TRACK_COORDINATES = {
    "Bahrain": {"latitude": 26.0325, "longitude": 50.5106},
    "Jeddah": {"latitude": 21.6319, "longitude": 39.1044},
    "Australia": {"latitude": -37.8497, "longitude": 144.968},
    "Baku": {"latitude": 40.3725, "longitude": 49.8533},
    "Miami": {"latitude": 25.958, "longitude": -80.2389},
    "Monaco": {"latitude": 43.7347, "longitude": 7.4206},
    "Spain": {"latitude": 41.57, "longitude": 2.2611},
    "Canada": {"latitude": 45.5, "longitude": -73.5228},
    "Austria": {"latitude": 47.2197, "longitude": 14.7647},
    "Silverstone": {"latitude": 52.0786, "longitude": -1.0169},
    "Hungary": {"latitude": 47.5789, "longitude": 19.2486},
    "Spa": {"latitude": 50.4372, "longitude": 5.9714},
    "Zandvoort": {"latitude": 52.3888, "longitude": 4.5409},
    "Monza": {"latitude": 45.6156, "longitude": 9.2811},
    "Singapore": {"latitude": 1.2914, "longitude": 103.864},
    "Suzuka": {"latitude": 34.8431, "longitude": 136.541},
    "Qatar": {"latitude": 25.49, "longitude": 51.4542},
    "Austin": {"latitude": 30.1328, "longitude": -97.6411},
    "Mexico": {"latitude": 19.4042, "longitude": -99.0907},
    "Brazil": {"latitude": -23.7036, "longitude": -46.6997},
    "Las Vegas": {"latitude": 36.1147, "longitude": -115.173},
    "Abu Dhabi": {"latitude": 24.4672, "longitude": 54.6031},
    # Country Aliases
    "Saudi Arabia": {"latitude": 21.6319, "longitude": 39.1044},
    "United Arab Emirates": {"latitude": 24.4672, "longitude": 54.6031},
    "Great Britain": {"latitude": 52.0786, "longitude": -1.0169},
    "Netherlands": {"latitude": 52.3888, "longitude": 4.5409},
    "Italy": {"latitude": 45.6156, "longitude": 9.2811},
    "United States": {"latitude": 30.1328, "longitude": -97.6411},
}
