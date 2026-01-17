import sys
import os
import logging

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root
sys.path.append(os.getcwd())

from src.ui.track_map import TrackMapVisualizer

def test_map(circuit_name):
    print(f"Testing Map Load for: {circuit_name}")
    try:
        viz = TrackMapVisualizer(year=2023, circuit=circuit_name)
        if viz.circuit_shape.empty:
            print(f"❌ {circuit_name}: Dataframe Empty")
        else:
            print(f"✅ {circuit_name}: Success ({len(viz.circuit_shape)} points)")
            print(viz.circuit_shape.head())
    except Exception as e:
        print(f"❌ {circuit_name}: CRASH - {e}")

if __name__ == "__main__":
    test_map("Bahrain")
    test_map("Jeddah") # Mapped to Saudi Arabia
    test_map("Spa")    # Mapped to Belgium
    test_map("Monza")  # Mapped to Italy
