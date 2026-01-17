import requests
import pandas as pd
from typing import Optional, Dict, Any, List, Union
import logging
from time import sleep

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OpenF1Client:
    """
    Client for interacting with the OpenF1 API to fetch Formula 1 data.
    """
    BASE_URL = "https://api.openf1.org/v1"

    def __init__(self, timeout: int = 30):
        self.session = requests.Session()
        self.timeout = timeout

    def _get(self, endpoint: str, params: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Internal method to handle GET requests to the API with retries.
        """
        url = f"{self.BASE_URL}/{endpoint}"
        retries = 3
        backoff = 1
        
        for i in range(retries):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                if response.status_code == 429:
                    logger.warning(f"Rate limited (429) at {endpoint}. Retrying in {backoff}s...")
                    sleep(backoff)
                    backoff *= 2
                    continue
                response.raise_for_status()
                return response.json()
            except requests.exceptions.RequestException as e:
                logger.error(f"Error fetching data from {endpoint}: {e}")
                if i < retries - 1:
                    sleep(backoff)
                    backoff *= 2
                else:
                    return []
        return []

    def get_session(self, year: int, session_name: str = "Race", meeting_key: Union[str, int] = "latest") -> Optional[Dict[str, Any]]:
        """
        Fetch a specific session.
        """
        params = {"year": year, "session_name": session_name}
        if meeting_key != "latest":
            params["meeting_key"] = meeting_key
        
        # OpenF1 sessions endpoint returns a list
        sessions = self._get("sessions", params=params)
        
        # If looking for 'latest' meeting, we might want the last one in the list? 
        # But usually meeting_key='latest' is not supported directly in 'sessions' filter by meeting_key logic if it's not known.
        # However, the user docs show `meeting_key` in attributes.
        # Let's trust the filter. 
        
        if sessions:
            return sessions[0] # Return the first match
        return None

    def get_car_data(self, session_key: int, driver_number: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch telemetry data (speed, rpm, throttle, brake, n_gear, drs) for a session.
        """
        params = {"session_key": session_key}
        if driver_number:
            params["driver_number"] = driver_number
            
        data = self._get("car_data", params=params)
        return pd.DataFrame(data)

    def get_location(self, session_key: int, driver_number: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch location data (x, y, z) for a session.
        """
        params = {"session_key": session_key}
        if driver_number:
            params["driver_number"] = driver_number
            
        data = self._get("location", params=params)
        return pd.DataFrame(data)

    def get_laps(self, session_key: int, driver_number: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch lap data.
        """
        params = {"session_key": session_key}
        if driver_number:
            params["driver_number"] = driver_number

        data = self._get("laps", params=params)
        return pd.DataFrame(data)

    def get_weather(self, session_key: int) -> pd.DataFrame:
        """
        Fetch weather data for the session.
        """
        params = {"session_key": session_key}
        data = self._get("weather", params=params)
        return pd.DataFrame(data)
    
    def get_intervals(self, session_key: int, driver_number: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch interval data.
        """
        params = {"session_key": session_key}
        if driver_number:
            params['driver_number'] = driver_number
        data = self._get("intervals", params=params)
        return pd.DataFrame(data)
        
    def get_stints(self, session_key: int) -> pd.DataFrame:
        """
        Fetch stint data (tyre compound info).
        """
        params = {"session_key": session_key}
        data = self._get("stints", params=params)
        return pd.DataFrame(data)

    def get_pit_stops(self, session_key: int) -> pd.DataFrame:
        """
        Fetch pit stop data.
        """
        params = {"session_key": session_key}
        data = self._get("pit", params=params)
        return pd.DataFrame(data)

    def get_race_control(self, session_key: int) -> pd.DataFrame:
        """
        Fetch race control messages (Flags, Safety Car).
        """
        params = {"session_key": session_key}
        data = self._get("race_control", params=params)
        return pd.DataFrame(data)

    def get_overtakes(self, session_key: int) -> pd.DataFrame:
        """
        Fetch overtakes data.
        """
        params = {"session_key": session_key}
        data = self._get("overtakes", params=params)
        return pd.DataFrame(data)

    def get_position(self, session_key: int, driver_number: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch position data.
        """
        params = {"session_key": session_key}
        if driver_number:
            params["driver_number"] = driver_number
        data = self._get("position", params=params)
        return pd.DataFrame(data)

    def get_starting_grid(self, session_key: int) -> pd.DataFrame:
        """
        Fetch starting grid.
        """
        params = {"session_key": session_key}
        data = self._get("starting_grid", params=params)
        return pd.DataFrame(data)

    def get_team_radio(self, session_key: int, driver_number: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch team radio metadata.
        """
        params = {"session_key": session_key}
        if driver_number:
            params["driver_number"] = driver_number
        data = self._get("team_radio", params=params)
        return pd.DataFrame(data)

    def get_session_result(self, session_key: int) -> pd.DataFrame:
        """
        Fetch final session results.
        """
        params = {"session_key": session_key}
        data = self._get("session_result", params=params)
        return pd.DataFrame(data)

    def get_championship_teams(self, session_key: int) -> pd.DataFrame:
        """
        Fetch constructors championship standings.
        """
        params = {"session_key": session_key}
        data = self._get("championship_teams", params=params)
        return pd.DataFrame(data)
    
    def get_championship_drivers(self, session_key: int) -> pd.DataFrame:
        """
        Fetch drivers championship standings.
        """
        params = {"session_key": session_key}
        data = self._get("championship_drivers", params=params)
        return pd.DataFrame(data)
    
    def get_drivers(self, session_key: int) -> pd.DataFrame:
        """
        Fetch driver info for the session.
        """
        params = {"session_key": session_key}
        data = self._get("drivers", params=params)
        return pd.DataFrame(data)
