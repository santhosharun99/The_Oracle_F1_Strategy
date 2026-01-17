import logging
import pandas as pd
import numpy as np
from src.data.db_manager import DatabaseManager
from src.core.physics_engine import PhysicsEngine
from src.data.open_meteo_client import TRACK_COORDINATES

logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self, session_key: int):
        self.session_key = session_key
        self.db = DatabaseManager()

    def load_raw_data(self):
        # Join Laps with Stints directly in SQL
        query = f"""
        SELECT l.*, s.compound, s.tyre_age_at_start + (l.lap_number - s.lap_start) as tyre_age
        FROM laps_{self.session_key} l
        LEFT JOIN stints_{self.session_key} s 
        ON l.driver_number = s.driver_number 
        AND l.lap_number >= s.lap_start 
        AND l.lap_number <= s.lap_end
        """
        self.laps = self.db.query(query)
        self.weather = self.db.query(f"SELECT * FROM weather_{self.session_key}")
        
        # Load historical weather for advanced features (Cloud Cover)
        try:
            self.weather_hist = self.db.query(f"SELECT * FROM weather_historical_{self.session_key}")
        except:
            self.weather_hist = pd.DataFrame()
            
        self.intervals = self.db.query(f"SELECT * FROM intervals_{self.session_key}")
        


    def process_laps(self):
        """
        Clean laps and add features.
        """
        df = self.laps.copy()
        
        # 1. Filter Invalid Laps
        df['is_pit_out_lap'] = df['is_pit_out_lap'].astype(str)
        df = df[~df['is_pit_out_lap'].isin(['True', '1', 'true'])]
        
        # 2. Handle missing stint info (fill NA)
        df['compound'] = df['compound'].fillna('UNKNOWN')
        df['tyre_age'] = df['tyre_age'].fillna(0)

        # 3. Add Weather
        df['date_start'] = pd.to_datetime(df['date_start'], errors='coerce')
        if df['date_start'].dt.tz is not None:
            df['date_start'] = df['date_start'].dt.tz_convert(None)
            
        df = df.dropna(subset=['date_start'])
        
        self.weather['date'] = pd.to_datetime(self.weather['date'], errors='coerce')
        if self.weather['date'].dt.tz is not None:
             self.weather['date'] = self.weather['date'].dt.tz_convert(None)
             
        self.weather = self.weather.dropna(subset=['date'])
        self.weather = self.weather.sort_values('date')
        df = df.sort_values('date_start')
        
        # Prepare historical weather if available
        if not self.weather_hist.empty and 'cloud_cover' in self.weather_hist.columns:
            self.weather_hist['time'] = pd.to_datetime(self.weather_hist['time'])
            if self.weather_hist['time'].dt.tz is not None:
                self.weather_hist['time'] = self.weather_hist['time'].dt.tz_convert(None)
            
            self.weather_hist = self.weather_hist.sort_values('time')
            
            # Ensure main weather is also tz-naive
            if self.weather['date'].dt.tz is not None:
                self.weather['date'] = self.weather['date'].dt.tz_convert(None)
                
            # Merge cloud_cover into main weather (interpolating)
            # Weather freq is high, Hist is hourly.
            # merge_asof hist -> weather
            w_merged = pd.merge_asof(self.weather, self.weather_hist[['time', 'cloud_cover']],
                                     left_on='date', right_on='time', direction='nearest', tolerance=pd.Timedelta("1h"))
            self.weather['cloud_cover'] = w_merged['cloud_cover']
        
        # Merge basic weather (incl cloud_cover if avail)
        # Check if cloud_cover exists in weather cols
        cols_to_merge = ['date', 'track_temperature', 'air_temperature', 'humidity', 'pressure']
        if 'cloud_cover' in self.weather.columns:
            cols_to_merge.append('cloud_cover')
            
        df = pd.merge_asof(df, self.weather[cols_to_merge], 
                           left_on='date_start', right_on='date', direction='nearest', tolerance=pd.Timedelta("1min"))
        
        # Fill missing cloud cover
        if 'cloud_cover' in df.columns:
            df['cloud_cover'] = df['cloud_cover'].fillna(0) # Assume clear if unknown
        else:
            df['cloud_cover'] = 0

        # Calculate Air Density
        df['air_density'] = df.apply(lambda x: PhysicsEngine.calculate_air_density(x.get('pressure'), x.get('air_temperature')), axis=1)
        
        # Calculate Combustion Loss
        df['combustion_loss'] = df['humidity'].apply(PhysicsEngine.calculate_combustion_loss)

        # 4. Add Traffic / Intervals (Gap Ahead)
        if not self.intervals.empty:
            self.intervals['date'] = pd.to_datetime(self.intervals['date'], errors='coerce')
            if self.intervals['date'].dt.tz is not None:
                self.intervals['date'] = self.intervals['date'].dt.tz_convert(None)
                
            self.intervals = self.intervals.dropna(subset=['date']) 
            self.intervals = self.intervals.sort_values('date')
            
            merged_dfs = []
            for driver in df['driver_number'].unique():
                d_laps = df[df['driver_number'] == driver].sort_values('date_start')
                d_intervals = self.intervals[self.intervals['driver_number'] == driver].sort_values('date')
                
                if d_intervals.empty:
                    d_laps['gap_ahead'] = 10.0 
                else:
                    merged = pd.merge_asof(d_laps, d_intervals[['date', 'interval']], 
                                          left_on='date_start', right_on='date', 
                                          direction='nearest', tolerance=pd.Timedelta("5s"))
                    d_laps['gap_ahead'] = merged['interval'].fillna(10.0)
                
                # Ensure float
                d_laps['gap_ahead'] = pd.to_numeric(d_laps['gap_ahead'], errors='coerce').fillna(10.0)
                merged_dfs.append(d_laps)
            
            df = pd.concat(merged_dfs)
        else:
            df['gap_ahead'] = 10.0

        # 5. Physics Features
        median_time = df['lap_duration'].median()
        df = df[df['lap_duration'] < median_time * 1.20] # Remove slow
        
        df['fuel_load'] = df['lap_number'].apply(PhysicsEngine.calculate_fuel_load)
        
        # 6. Inverse Dynamics & Telemetry Physics using High-Freq Data
        telemetry_features = self._process_telemetry_features(df)
        if not telemetry_features.empty:
            df = pd.merge(df, telemetry_features, on=['driver_number', 'lap_number'], how='left')
            
            # Fill NaNs for physics features
            df['coriolis_force'] = df['coriolis_force'].fillna(0)
            df['eotvos_effect'] = df['eotvos_effect'].fillna(0)
            df['slosh_stability'] = df['slosh_stability'].fillna(0)
            df['drag_coefficient'] = df['drag_coefficient'].fillna(1.0)
        else:
             # Fallback
            df['drag_coefficient'] = 1.0
            df['coriolis_force'] = 0.0
            df['eotvos_effect'] = 0.0
            df['slosh_stability'] = 0.0

        logger.info(f"Processed {len(df)} valid laps (from {len(self.laps)} total).")
        self.processed_laps = df
        return df

    def _process_telemetry_features(self, lap_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregates high-frequency telemetry (Car Data + Location) to calculate
        Coriolis, Eotvos, Slosh, and CdA per lap.
        """
        logger.info("Processing high-frequency telemetry for physics...")
        
        # 1. Load Tables
        try:
            car_data = self.db.query(f"SELECT * FROM car_data_{self.session_key}")
            location = self.db.query(f"SELECT * FROM location_{self.session_key}")
        except Exception:
            logger.warning("Telemetry tables not found. Skipping advanced physics.")
            return pd.DataFrame()
            
        if car_data.empty or location.empty:
            return pd.DataFrame()
            
        car_data['date'] = pd.to_datetime(car_data['date'], format='ISO8601')
        if car_data['date'].dt.tz is not None:
             car_data['date'] = car_data['date'].dt.tz_convert(None)
             
        location['date'] = pd.to_datetime(location['date'], format='ISO8601')
        if location['date'].dt.tz is not None:
             location['date'] = location['date'].dt.tz_convert(None)
             
        car_data = car_data.sort_values('date')
        location = location.sort_values('date')
        
        # 2. Calculate Heading from Location
        # Merge location into car_data? Or just calc heading on location and merge.
        # Location might be lower freq or imperfectly aligned.
        # Let's clean location first.
        location['dx'] = location.groupby('driver_number')['x'].diff()
        location['dy'] = location.groupby('driver_number')['y'].diff()
        location['heading'] = np.degrees(np.arctan2(location['dy'], location['dx']))
        # Normalize to 0-360? sin/cos takes any.
        
        # Merge Heading into Car Data
        # car_data has speed, brake, etc.
        merged = pd.merge_asof(car_data, location[['date', 'driver_number', 'heading']],
                               on='date', by='driver_number', 
                               direction='nearest', tolerance=pd.Timedelta("200ms"))
                               
        # 3. Get Latitude for this track
        # Try to find generic lat from TRACK_COORDINATES
        # We need a reverse lookup or just pass it.
        # Heuristic: Use 'Bahrain' if unknown? Or 0. 
        # Better: We have sessions data with 'location'.
        track_lat = 24.0 # Default (UAE/Bahrain-ish)
        try:
             session_info = self.db.query(f"SELECT location, country_name FROM sessions WHERE session_key={self.session_key}")
             if not session_info.empty:
                 country = session_info.iloc[0]['country_name']
                 if country in TRACK_COORDINATES:
                     track_lat = TRACK_COORDINATES[country]['latitude']
        except:
            pass
            
        # 4. Calculate Instantaneous Forces
        # Ensure numeric
        merged['speed'] = pd.to_numeric(merged['speed'], errors='coerce').fillna(0)
        merged['brake'] = pd.to_numeric(merged['brake'], errors='coerce').fillna(0)
        merged['heading'] = merged['heading'].fillna(0)
        
        # Coriolis
        merged['coriolis'] = merged.apply(lambda row: PhysicsEngine.calculate_coriolis_force(
            track_lat, row['speed'], row['heading']), axis=1)
            
        # Eotvos
        merged['eotvos'] = merged.apply(lambda row: PhysicsEngine.calculate_eotvos_effect(
            track_lat, row['speed'], row['heading']), axis=1)
            
        # Slosh (Fuel load? We need lap number to know fuel load).
        # We need to assign lap_number to these telemetry points.
        
        # 5. Assign Lap Numbers to Telemetry
        # lap_df has driver, lap_number, date_start, date_end.
        # Efficient way: Interval Join.
        # SQL would be best. Pandas: merge_asof on date_start?
        # car_data >> laps (many to one).
        
        # We can iterate laps? No, too slow (20 drivers * 57 laps = 1000 chunks).
        # merge_asof data points to lap_starts.
        
        # Propagate lap info to telemetry
        laps_sorted = lap_df[['driver_number', 'date_start', 'lap_number', 'fuel_load']].sort_values('date_start')
        
        merged = pd.merge_asof(merged, laps_sorted,
                               left_on='date', right_on='date_start',
                               by='driver_number', direction='backward') 
                               
        # Filter points that are valid (within reasonable time of lap start? merge_asof backward does this, but checks equality).
        # We assume points after lap start belong to that lap until next lap start.
        
        # 6. Calculate Slosh (Now we have fuel_load from laps)
        merged['slosh'] = merged.apply(lambda row: PhysicsEngine.calculate_fuel_slosh_stability(
            row.get('fuel_load', 0), row['brake']), axis=1)
            
        # 7. Aggregate per Lap
        # taking mean of absolute forces (accumulated stress)
        agg_funcs = {
            'coriolis': lambda x: x.abs().mean(),
            'eotvos': 'mean', # Net vertical load change (can be +/-)
            'slosh': 'mean', # Mean instability
            'speed': 'max' # For CdA
        }
        
        lap_stats = merged.groupby(['driver_number', 'lap_number']).agg(agg_funcs).reset_index()
        lap_stats.rename(columns={
            'coriolis': 'coriolis_force',
            'eotvos': 'eotvos_effect',
            'slosh': 'slosh_stability'
        }, inplace=True)
        
        # Calc CdA from max speed (re-using logic but cleaner here)
        # Average Air Density for session
        avg_rho = 1.225 # Placeholder/Approx, or pass it? 
        # We can't access df['air_density'] easily here without merge.
        # Let's calc CdA using standard rho here, or update later.
        lap_stats['drag_coefficient'] = lap_stats['speed'].apply(lambda v: PhysicsEngine.calculate_drag_coefficient(v, 1.2))
        
        return lap_stats[['driver_number', 'lap_number', 'coriolis_force', 'eotvos_effect', 'slosh_stability', 'drag_coefficient']]

    def save_processed(self):
        self.db.save_dataframe(self.processed_laps, f"processed_laps_{self.session_key}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_key", type=int, required=True)
    args = parser.parse_args()
    
    proc = DataProcessor(args.session_key)
    proc.load_raw_data()
    proc.process_laps()
    proc.save_processed()
