import fastf1
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import logging
import os

logger = logging.getLogger(__name__)

class TrackMapVisualizer:
    def __init__(self, year=2023, circuit="Bahrain"):
        self.year = year
        self.circuit = circuit
        self.circuit_shape = None
        self._load_circuit()

    def _load_circuit(self):
        # Circuit Name Mapping to ensure FastF1 finds the right event
        # FastF1 is best with Country names or full Event names
        mapping = {
            "Bahrain": "Bahrain",
            "Jeddah": "Saudi Arabia",
            "Melbourne": "Australia",
            "Baku": "Azerbaijan",
            "Miami": "Miami",
            "Monaco": "Monaco",
            "Barcelona": "Spain",
            "Montreal": "Canada",
            "Spielberg": "Austria",
            "Silverstone": "Great Britain",
            "Hungaroring": "Hungary",
            "Spa": "Belgium",
            "Zandvoort": "Netherlands",
            "Monza": "Italy",
            "Singapore": "Singapore",
            "Suzuka": "Japan",
            "Lusail": "Qatar",
            "Austin": "United States",
            "Mexico": "Mexico City",
            "Interlagos": "Brazil",
            "Las Vegas": "Las Vegas",
            "Abu Dhabi": "Abu Dhabi"
        }
        
        lookup_name = mapping.get(self.circuit, self.circuit)
    
        try:
            # Enable cache for speed (create if invalid)
            cache_dir = "/tmp/fastf1_cache"
            if not os.path.exists(cache_dir):
                os.makedirs(cache_dir)
                
            fastf1.Cache.enable_cache(cache_dir)
            
            # Load Session
            session = fastf1.get_session(self.year, lookup_name, 'R')
            session.load(telemetry=False, laps=True, weather=False)
            
            # Use the fastest lap to get the racing line
            lap = session.laps.pick_fastest()
            tel = lap.get_telemetry()
            
            self.circuit_shape = pd.DataFrame({
                'x': tel['X'],
                'y': tel['Y'],
                'color': tel['Speed'] # Potential for speed heatmap
            })
            logger.info(f"Loaded track map for {self.circuit} (mapped to {lookup_name})")
        except Exception as e:
            logger.error(f"Failed to load track map for {self.circuit}: {e}")
            self.circuit_shape = pd.DataFrame({'x': [], 'y': []})

    def get_track_plot(self):
        if self.circuit_shape.empty:
            return go.Figure().add_annotation(text="Track data unavailable")

        fig = go.Figure()
        
        # Draw Track
        fig.add_trace(go.Scatter(
            x=self.circuit_shape['x'], 
            y=self.circuit_shape['y'],
            mode='lines',
            line=dict(color='gray', width=3),
            name='Track Layout',
            hoverinfo='skip'
        ))
        
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=False, zeroline=False, visible=False),
            yaxis=dict(showgrid=False, zeroline=False, visible=False),
            margin=dict(l=0, r=0, t=0, b=0),
            height=400
        )
        return fig

    def add_cars(self, fig, driver_positions: dict):
        """
        driver_positions: dict {driver_code: completion_percentage} or similar
        Ideally we need X,Y. 
        If we only have 'lap_number', we can't plot X,Y easily.
        We can interpolate along the circuit shape if we have 'lap_percentage' (0.0 - 1.0).
        """
        pass # To be implemented if we have live telemetry
