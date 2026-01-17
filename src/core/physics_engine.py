import pandas as pd
import numpy as np
from typing import Dict, Any

class PhysicsEngine:
    """
    Handles physics-based calculations for F1 strategy.
    """
    
    # Constants (Approximations for modern F1 cars in 2023)
    INITIAL_FUEL_LOAD_KG = 110.0
    FUEL_BURN_PER_LAP_KG = 1.7
    FUEL_TIME_COST_PER_KG = 0.035  # seconds cost per kg of fuel
    
    @staticmethod
    def calculate_fuel_load(lap_number: int, total_laps: int = 57) -> float:
        """
        Estimate fuel load in kg at the start of a lap.
        """
        # Simple linear burn
        fuel = PhysicsEngine.INITIAL_FUEL_LOAD_KG - ((lap_number - 1) * PhysicsEngine.FUEL_BURN_PER_LAP_KG)
        return max(fuel, 0.0) # Cannot be negative

    @staticmethod
    def calculate_fuel_correction(lap_number: int) -> float:
        """
        Calculate the time advantage gained (or lost) due to fuel load relative to empty tank.
        Returns seconds (positive = slower than empty tank).
        """
        fuel = PhysicsEngine.calculate_fuel_load(lap_number)
        return fuel * PhysicsEngine.FUEL_TIME_COST_PER_KG

    @staticmethod
    def correct_lap_time_for_fuel(lap_time: float, lap_number: int) -> float:
        """
        Return the theoretical lap time if the car had 0 fuel.
        This isolates tyre/driver performance.
        """
        fuel_penalty = PhysicsEngine.calculate_fuel_correction(lap_number)
        return lap_time - fuel_penalty

    @staticmethod
    def estimate_tyre_life(compound: str) -> int:
        """
        Return estimated life in laps for a compound (generic baseline).
        """
        compound = compound.upper()
        if "SOFT" in compound: return 18
        if "MEDIUM" in compound: return 30
        if "HARD" in compound: return 45
        return 20

    @staticmethod
    def calculate_tyre_stress(telemetry_df: pd.DataFrame, corner_intervals: list) -> float:
        """
        Calculate a 'Tyre Stress Score' based on telemetry in high-load corners.
        (Placeholder for complex implementation)
        """
        # Example: Integrate (Speed * LateralG) over corner duration
        # We don't have G-force, so use Speed^2 / Radius approx or just Speed integral in corners?
        # For now, return mean speed in corners
        return telemetry_df['speed'].mean()

    @staticmethod
    def calculate_drag_coefficient(v_kmh: float, rho_air: float = 1.225, power_hp: float = 1000.0) -> float:
        """
        Estimate CdA (Drag Area) using Inverse Dynamics at top speed.
        F_drag = 0.5 * rho * v^2 * CdA
        At max speed (accel=0), Power = F_drag * v
        Power = 0.5 * rho * v^3 * CdA
        CdA = (2 * Power) / (rho * v^3)
        
        Args:
            v_kmh: Speed in km/h
            rho_air: Air density in kg/m^3 (approx 1.225 standard, adjust for temp)
            power_hp: Estimated engine power in HP
        """
        if v_kmh < 100: return 0.0 # Avoid singularity/noise at low speeds
        
        v_ms = v_kmh / 3.6
        power_watts = power_hp * 745.7
        
        cda = (2 * power_watts) / (rho_air * (v_ms ** 3))
        return cda

    @staticmethod
    def calculate_air_density(pressure_hpa: float, temp_c: float) -> float:
        """
        Calculate Air Density (rho) using Ideal Gas Law.
        rho = P / (R_specific * T)
        """
        if pd.isna(pressure_hpa) or pd.isna(temp_c):
            return 1.225
            
        pressure_pa = pressure_hpa * 100.0
        temp_k = temp_c + 273.15
        r_specific = 287.05
        
        rho = pressure_pa / (r_specific * temp_k)
        return rho

    @staticmethod
    def calculate_coriolis_force(lat_deg: float, v_kmh: float, heading_deg: float, mass_kg: float = 798.0) -> float:
        """
        Calculate lateral Coriolis force.
        Fc = 2 * m * v * Omega * sin(lat)
        
        Note: This is a simplification. The full vector form depends on direction.
        Horizontal Coriolis component acting sideways (deviation) is maximized for North-South motion?
        Actually, for F1, we care about the lateral push.
        
        Effect:
        - Moving North in N-Hemisphere -> Deflects East (Right)
        - Moving East in N-Hemisphere -> Deflects South (Right, Vertical/Eotvos dominates)
        
        Let's approximate the purely lateral component magnitude for general "feeling".
        Omega (Earth angular velocity) = 7.2921e-5 rad/s
        """
        v_ms = v_kmh / 3.6
        omega = 7.2921e-5
        
        # We need the component perpendicular to velocity.
        # This is a bit complex for a 1D scalar feature. 
        # Let's return the magnitude of the force vector generally available to disrupt equilibrium.
        # Fc_magnitude ≈ 2 * m * v * omega * sin(lat)
        
        lat_rad = np.radians(lat_deg)
        fc = 2 * mass_kg * v_ms * omega * np.sin(lat_rad)
        return fc

    @staticmethod
    def calculate_eotvos_effect(lat_deg: float, v_kmh: float, heading_deg: float, mass_kg: float = 798.0) -> float:
        """
        Calculate change in vertical weight due to Eötvös effect.
        Driving East -> Lighter (Centrifugal +). Driving West -> Heavier.
        
        F_eotvos ≈ 2 * m * v * Omega * cos(lat) * sin(heading) + (m * v^2) / R
        (The v^2/R term is usually grouped with standard centripetal, but the Coriolis part depends on heading).
        
        Heading: 0=North, 90=East, 180=South, 270=West.
        sin(90) = 1 (East) -> Positive F_vertical (Away from earth) -> Lighter?
        Yes, East is +ve velocity relative to earth surface speed? No, adds to rotation.
        Earth spins East. Moving East adds velocity -> Higher centrifugal -> Lighter.
        
        We return the Force Delta (Newtons). Positive = Lift (Lighter).
        """
        v_ms = v_kmh / 3.6
        omega = 7.2921e-5
        lat_rad = np.radians(lat_deg)
        heading_rad = np.radians(heading_deg)
        
        # Component aligned with East-West
        # sin(heading): North(0)->0, East(90)->1, South(180)->0, West(270)->-1
        
        f_eotvos = 2 * mass_kg * v_ms * omega * np.cos(lat_rad) * np.sin(heading_rad)
        return f_eotvos

    @staticmethod
    def calculate_combustion_loss(humidity_rel: float) -> float:
        """
        Calculate % power loss due to humidity.
        Water vapor displaces oxygen and slows combustion.
        Approx: -1% power per X% humidity?
        It's non-linear and depends on temperature (absolute humidity).
        
        Simplified Model:
        High humidity (80%+) -> ~3-5% power loss.
        Return as a mulitplier (e.g., 0.97 for 3% loss).
        """
        if pd.isna(humidity_rel): return 1.0
        
        # Rough linear approximation for F1 precision
        # 0% hum -> 1.0
        # 100% hum -> 0.95 (5% loss)
        loss_factor = 1.0 - (humidity_rel / 100.0) * 0.05
        return loss_factor

    @staticmethod
    def calculate_fuel_slosh_stability(fuel_load_kg: float, brake_pressure_pct: float) -> float:
        """
        Estimate stability penalty from fuel slosh.
        Stability Penalty ~ Mass * Acceleration_Jerk.
        We use Brake Pressure as proxy for longitudinal G-force suddenness.
        
        Returns a 'Slosh Index' (0 to 1 scale, higher is unstable).
        """
        if pd.isna(fuel_load_kg) or pd.isna(brake_pressure_pct):
            return 0.0
            
        # Normalize
        # Max liquid mass = 110kg
        # Max brake = 100%
        
        slosh = (fuel_load_kg / 110.0) * (brake_pressure_pct / 100.0)
        return slosh
