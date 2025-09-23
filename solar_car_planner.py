#!/usr/bin/env python3
"""
Advanced Solar Car Planning Algorithm
=====================================

A comprehensive planning system for solar car challenges that optimizes:
- RPM selection based on solar power, distance, and time constraints
- Energy management and battery state of charge
- Route planning with elevation and environmental factors
- Time-based constraints and safety margins

Author: Solar Car Team
Version: 2.0
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import yaml
import json
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import logging
from datetime import datetime, timedelta

# Scipy for advanced optimization
try:
    from scipy.interpolate import LinearNDInterpolator, interp2d
    from scipy.optimize import minimize_scalar, minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not available. Using fallback optimization methods.")

# Motor test data (same as original)
MOTOR_DATA = [
    [95.97, 6.494, 623.18, 1.0,  707.5, 4762,  352.79, 56.6],
    [95.97, 6.693, 642.36, 1.0,  576.7, 4761,  287.49, 44.8],
    [95.96, 7.897, 757.80, 1.0,  186.7, 4750,   92.84, 12.3],
    [95.93, 11.112, 1066.01,1.0, 803.3, 4720,  397.04, 37.3],
    [95.89, 16.579, 1589.73,1.0, 2190.0,4671, 1071.15, 67.4],
    [95.84, 23.932, 2293.60,1.0, 3820.0,4606, 1842.40, 80.3],
    [95.78, 32.692, 3131.10,1.0, 5690.0,4535, 2702.01, 86.3],
    [95.72, 42.645, 4081.98,1.0, 7793.3,4461, 3640.43, 89.2],
    [95.67, 53.442, 5112.65,1.0,10116.7,4385, 4645.19, 90.9],
    [95.61, 64.868, 6202.06,1.0,12603.3,4309, 5686.68, 91.7],
    [95.55, 76.798, 7337.76,1.0,15220.0,4238, 6754.17, 92.0],
    [95.47, 88.994, 8496.59,1.0,17853.3,4172, 7799.38, 91.8],
    [95.40,101.153, 9650.03,1.0,20496.7,4112, 8825.37, 91.5],
    [95.33,112.943,10767.26,1.0,23043.3,4056, 9786.78, 90.9],
    [95.27,123.787,11793.57,1.0,25373.3,4010,10654.14, 90.3],
    [95.34,133.490,12726.49,1.0,27236.7,3979,11348.14, 89.2],
    [95.43,140.537,13411.88,1.0,28580.0,3958,11844.99, 88.3],
    [95.43,144.947,13832.26,1.0,29450.0,3941,12153.14, 87.9],
    [95.42,148.040,14126.47,1.0,30090.0,3929,12379.44, 87.6],
    [95.41,150.413,14350.94,1.0,30593.3,3916,12544.87, 87.4],
    [95.42,152.503,14551.36,1.0,30986.7,3904,12667.22, 87.0],
    [95.41,154.440,14735.12,1.0,31370.0,3896,12797.65, 86.8],
    [95.41,156.203,14902.84,1.0,31720.0,3887,12910.54, 86.6],
    [95.39,157.737,15047.03,1.0,32003.3,3873,12978.94, 86.3],
    [95.40,159.327,15199.23,1.0,32320.0,3868,13090.45, 86.1],
    [95.41,161.173,15377.01,1.0,32646.7,3868,13222.75, 86.0]
]

@dataclass
class VehicleConfig:
    """Vehicle configuration parameters"""
    mass_kg: float
    wheel_diameter_m: float
    gear_ratio: float
    drag_coefficient: float
    frontal_area_m2: float
    rolling_resistance: float
    drivetrain_efficiency: float

@dataclass
class BatteryConfig:
    """Battery system configuration"""
    pack_voltage_v: float
    pack_capacity_ah: float
    max_discharge_rate_c: float
    min_voltage_v: float
    max_voltage_v: float
    usable_capacity_factor: float

@dataclass
class SolarConfig:
    """Solar panel system configuration"""
    max_power_w: float
    efficiency: float
    temperature_coefficient: float
    mppt_efficiency: float

@dataclass
class MotorConfig:
    """Motor performance constraints"""
    min_rpm: float
    max_rpm: float
    min_efficiency: float
    max_torque_nm: float
    thermal_limit_w: float

@dataclass
class TimeConstraints:
    """Time constraint parameters"""
    max_trip_time_hours: float
    min_trip_time_hours: float
    charging_time_hours: float
    buffer_time_minutes: float

@dataclass
class OptimizationResult:
    """Result of optimization calculation"""
    optimal_rpm: int
    speed_kmh: float
    trip_time_hours: float
    motor_power_w: float
    motor_efficiency: float
    solar_power_used_w: float
    battery_power_used_w: float
    energy_needed_wh: float
    battery_soc_percent: float
    feasibility_score: float
    time_constraint_met: bool
    energy_constraint_met: bool
    power_constraint_met: bool
    warnings: List[str]
    route_segments: List[Dict]
    total_energy_consumption_wh: float
    solar_energy_harvested_wh: float
    net_battery_drain_wh: float

class SolarCarPlanner:
    """
    Advanced solar car planning algorithm with comprehensive optimization
    """
    
    def __init__(self, config_file: str = "config.yaml"):
        """Initialize the planner with configuration"""
        self.config = self._load_config(config_file)
        self._setup_motor_data()
        self._setup_logging()
        
    def _load_config(self, config_file: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            print(f"Config file {config_file} not found. Using default configuration.")
            return self._get_default_config()
        except yaml.YAMLError as e:
            print(f"Error parsing config file: {e}. Using default configuration.")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration if config file is not available"""
        return {
            'vehicle': {
                'mass_kg': 300,
                'wheel_diameter_m': 0.5,
                'gear_ratio': 6.0,
                'drag_coefficient': 0.20,
                'frontal_area_m2': 1.0,
                'rolling_resistance': 0.006,
                'drivetrain_efficiency': 0.95
            },
            'battery': {
                'pack_voltage_v': 111.0,
                'pack_capacity_ah': 50.0,
                'max_discharge_rate_c': 3.0,
                'min_voltage_v': 90.0,
                'max_voltage_v': 126.0,
                'usable_capacity_factor': 0.8
            },
            'solar': {
                'max_power_w': 8000,
                'efficiency': 0.22,
                'temperature_coefficient': -0.004,
                'mppt_efficiency': 0.98
            },
            'motor': {
                'min_rpm': 3900,
                'max_rpm': 4700,
                'min_efficiency': 0.80,
                'max_torque_nm': 15.0,
                'thermal_limit_w': 10000
            },
            'time_constraints': {
                'max_trip_time_hours': 8,
                'min_trip_time_hours': 0.5,
                'charging_time_hours': 0,
                'buffer_time_minutes': 30
            }
        }
    
    def _setup_motor_data(self):
        """Setup motor performance interpolation"""
        data = np.array(MOTOR_DATA)
        self.rpms = data[:, 5]
        self.torques = data[:, 4] / 1000.0  # Convert to N·m
        self.power_in = data[:, 2]
        self.efficiency = data[:, 7] / 100.0
        
        if SCIPY_AVAILABLE:
            points = np.column_stack((self.rpms, self.torques))
            self.interp_power = LinearNDInterpolator(points, self.power_in)
            self.interp_efficiency = LinearNDInterpolator(points, self.efficiency)
        else:
            self.interp_power = self.interp_efficiency = None
    
    def _setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO if self.config.get('output', {}).get('verbose_logging', False) else logging.WARNING,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    def get_motor_performance(self, rpm: float, torque: float) -> Dict[str, float]:
        """Get motor power and efficiency for given RPM and torque"""
        if SCIPY_AVAILABLE and self.interp_power is not None:
            power = self.interp_power(rpm, torque)
            efficiency = self.interp_efficiency(rpm, torque)
            if not (np.isnan(power) or np.isnan(efficiency)):
                return {"power_w": float(power), "efficiency": float(efficiency)}
        
        # Fallback to nearest neighbor
        distances = (self.rpms - rpm)**2 + (self.torques - torque)**2
        idx = np.argmin(distances)
        return {"power_w": float(self.power_in[idx]), "efficiency": float(self.efficiency[idx])}
    
    def rpm_to_speed(self, rpm: float) -> float:
        """Convert motor RPM to vehicle speed in m/s"""
        wheel_rpm = rpm / self.config['vehicle']['gear_ratio']
        wheel_rps = wheel_rpm / 60.0
        return wheel_rps * np.pi * self.config['vehicle']['wheel_diameter_m']
    
    def speed_to_rpm(self, speed: float) -> float:
        """Convert vehicle speed to motor RPM"""
        wheel_rps = speed / (np.pi * self.config['vehicle']['wheel_diameter_m'])
        wheel_rpm = wheel_rps * 60.0
        return wheel_rpm * self.config['vehicle']['gear_ratio']
    
    def calculate_vehicle_power_required(self, speed: float, elevation_gain: float = 0.0, 
                                       wind_speed: float = 0.0) -> float:
        """Calculate total power required for vehicle motion"""
        vehicle = self.config['vehicle']
        env = self.config.get('environment', {})
        
        # Aerodynamic drag
        air_density = env.get('air_density_kg_m3', 1.225)
        drag_force = 0.5 * air_density * vehicle['drag_coefficient'] * vehicle['frontal_area_m2'] * speed**2
        
        # Rolling resistance
        gravity = env.get('gravity_m_s2', 9.81)
        rolling_force = vehicle['rolling_resistance'] * vehicle['mass_kg'] * gravity
        
        # Wind effect (simplified)
        wind_effect = 0.5 * air_density * vehicle['frontal_area_m2'] * wind_speed**2 * 0.1
        
        # Elevation gain (potential energy)
        elevation_power = vehicle['mass_kg'] * gravity * elevation_gain * speed / 3600  # W
        
        # Total wheel power
        total_force = drag_force + rolling_force + wind_effect
        wheel_power = total_force * speed + elevation_power
        
        # Motor power (accounting for drivetrain efficiency)
        return wheel_power / vehicle['drivetrain_efficiency']
    
    def calculate_required_torque(self, rpm: float, elevation_gain: float = 0.0, 
                                wind_speed: float = 0.0) -> float:
        """Calculate required torque for given RPM"""
        speed = self.rpm_to_speed(rpm)
        power_needed = self.calculate_vehicle_power_required(speed, elevation_gain, wind_speed)
        
        if rpm <= 0:
            return float('inf')
        
        omega = rpm * 2 * np.pi / 60.0  # Angular velocity in rad/s
        return power_needed / omega
    
    def estimate_battery_soc(self, voltage: float) -> float:
        """Estimate battery state of charge from voltage"""
        battery = self.config['battery']
        min_v = battery['min_voltage_v']
        max_v = battery['max_voltage_v']
        soc = (voltage - min_v) / (max_v - min_v)
        return max(0.0, min(1.0, soc))
    
    def calculate_available_power(self, solar_power_w: float, battery_voltage: float) -> Tuple[float, float]:
        """Calculate total available power and battery power limit"""
        battery = self.config['battery']
        soc = self.estimate_battery_soc(battery_voltage)
        
        # Battery power capability
        max_battery_power = (battery['pack_voltage_v'] * 
                           battery['pack_capacity_ah'] * 
                           battery['max_discharge_rate_c'] * 
                           soc)
        
        # Solar power (with MPPT efficiency)
        solar = self.config['solar']
        effective_solar_power = solar_power_w * solar['mppt_efficiency']
        
        total_power = effective_solar_power + max_battery_power
        return total_power, max_battery_power
    
    def optimize_rpm_with_time_constraint(self, distance_km: float, solar_power_w: float,
                                        battery_voltage: float, max_time_hours: float,
                                        elevation_profile: List[float] = None) -> OptimizationResult:
        """
        Advanced optimization with time constraints and route planning
        """
        self.logger.info(f"Optimizing for distance: {distance_km}km, solar: {solar_power_w}W, "
                        f"battery: {battery_voltage}V, max_time: {max_time_hours}h")
        
        # Calculate available power
        total_power, max_battery_power = self.calculate_available_power(solar_power_w, battery_voltage)
        soc = self.estimate_battery_soc(battery_voltage)
        
        # Setup elevation profile
        if elevation_profile is None:
            elevation_profile = [0.0]  # Flat route
        
        # Motor constraints
        motor = self.config['motor']
        rpm_range = np.linspace(motor['min_rpm'], motor['max_rpm'], 
                               self.config.get('optimization', {}).get('rpm_resolution', 200))
        
        best_result = None
        candidates = []
        warnings = []
        
        for rpm in rpm_range:
            # Calculate required torque for this RPM
            avg_elevation_gain = np.mean(elevation_profile) if elevation_profile else 0.0
            required_torque = self.calculate_required_torque(rpm, avg_elevation_gain)
            
            # Check torque constraint
            if required_torque > motor['max_torque_nm']:
                continue
            
            # Get motor performance
            motor_perf = self.get_motor_performance(rpm, required_torque)
            
            # Check efficiency constraint
            if motor_perf['efficiency'] < motor['min_efficiency']:
                continue
            
            # Check thermal limit
            if motor_perf['power_w'] > motor['thermal_limit_w']:
                continue
            
            # Check power availability
            if motor_perf['power_w'] > total_power:
                continue
            
            # Calculate trip metrics
            speed_ms = self.rpm_to_speed(rpm)
            speed_kmh = speed_ms * 3.6
            trip_time_h = distance_km / speed_kmh
            
            # Check time constraint
            time_constraint_met = trip_time_h <= max_time_hours
            if not time_constraint_met:
                continue
            
            # Power allocation
            solar_power_used = min(solar_power_w, motor_perf['power_w'])
            battery_power_used = motor_perf['power_w'] - solar_power_used
            
            # Energy calculations
            energy_needed_wh = battery_power_used * trip_time_h
            energy_available_wh = (battery['pack_capacity_ah'] * 
                                 battery['pack_voltage_v'] * 
                                 soc * 
                                 battery['usable_capacity_factor'])
            
            energy_constraint_met = energy_needed_wh <= energy_available_wh
            
            # Calculate feasibility score
            feasibility_score = self._calculate_feasibility_score(
                rpm, motor_perf, trip_time_h, max_time_hours, 
                energy_needed_wh, energy_available_wh, solar_power_w, distance_km
            )
            
            # Route planning
            route_segments = self._plan_route_segments(distance_km, speed_kmh, elevation_profile)
            
            result = OptimizationResult(
                optimal_rpm=int(rpm),
                speed_kmh=round(speed_kmh, 1),
                trip_time_hours=round(trip_time_h, 2),
                motor_power_w=int(motor_perf['power_w']),
                motor_efficiency=round(motor_perf['efficiency'] * 100, 1),
                solar_power_used_w=int(solar_power_used),
                battery_power_used_w=int(battery_power_used),
                energy_needed_wh=int(energy_needed_wh),
                battery_soc_percent=round(soc * 100, 1),
                feasibility_score=round(feasibility_score, 3),
                time_constraint_met=time_constraint_met,
                energy_constraint_met=energy_constraint_met,
                power_constraint_met=True,
                warnings=warnings.copy(),
                route_segments=route_segments,
                total_energy_consumption_wh=int(motor_perf['power_w'] * trip_time_h),
                solar_energy_harvested_wh=int(solar_power_used * trip_time_h),
                net_battery_drain_wh=int(energy_needed_wh)
            )
            
            candidates.append(result)
            
            if best_result is None or feasibility_score > best_result.feasibility_score:
                best_result = result
        
        if best_result is None:
            # No feasible solution found
            warnings.append("No feasible solution found within constraints")
            return OptimizationResult(
                optimal_rpm=0, speed_kmh=0, trip_time_hours=0, motor_power_w=0,
                motor_efficiency=0, solar_power_used_w=0, battery_power_used_w=0,
                energy_needed_wh=0, battery_soc_percent=0, feasibility_score=0,
                time_constraint_met=False, energy_constraint_met=False, power_constraint_met=False,
                warnings=warnings, route_segments=[], total_energy_consumption_wh=0,
                solar_energy_harvested_wh=0, net_battery_drain_wh=0
            )
        
        return best_result
    
    def _calculate_feasibility_score(self, rpm: float, motor_perf: Dict, trip_time_h: float,
                                   max_time_hours: float, energy_needed_wh: float,
                                   energy_available_wh: float, solar_power_w: float,
                                   distance_km: float) -> float:
        """Calculate comprehensive feasibility score"""
        # Time efficiency (closer to max time = better score)
        time_efficiency = trip_time_h / max_time_hours if max_time_hours > 0 else 1.0
        
        # Energy efficiency (less energy needed = better score)
        energy_efficiency = 1.0 - (energy_needed_wh / energy_available_wh) if energy_available_wh > 0 else 0.0
        
        # Motor efficiency
        motor_efficiency = motor_perf['efficiency']
        
        # Solar utilization (higher solar usage = better score)
        solar_utilization = min(solar_power_w / motor_perf['power_w'], 1.0) if motor_perf['power_w'] > 0 else 0.0
        
        # Distance factor (longer distances should be more efficient)
        distance_factor = min(distance_km / 100.0, 1.0)
        
        # Weighted combination
        score = (0.3 * time_efficiency + 
                0.25 * energy_efficiency + 
                0.25 * motor_efficiency + 
                0.15 * solar_utilization + 
                0.05 * distance_factor)
        
        return score
    
    def _plan_route_segments(self, distance_km: float, speed_kmh: float, 
                           elevation_profile: List[float]) -> List[Dict]:
        """Plan route segments for detailed analysis"""
        time_resolution = self.config.get('optimization', {}).get('time_resolution_minutes', 5)
        segment_time_h = time_resolution / 60.0
        segment_distance_km = speed_kmh * segment_time_h
        
        segments = []
        current_distance = 0.0
        
        while current_distance < distance_km:
            segment_distance = min(segment_distance_km, distance_km - current_distance)
            
            # Interpolate elevation for this segment
            elevation_idx = int((current_distance / distance_km) * (len(elevation_profile) - 1))
            elevation = elevation_profile[min(elevation_idx, len(elevation_profile) - 1)]
            
            segments.append({
                'distance_km': round(segment_distance, 2),
                'time_hours': round(segment_time_h, 2),
                'elevation_m': round(elevation, 1),
                'speed_kmh': round(speed_kmh, 1)
            })
            
            current_distance += segment_distance
        
        return segments
    
    def generate_optimization_report(self, result: OptimizationResult, 
                                   distance_km: float, solar_power_w: float,
                                   battery_voltage: float, max_time_hours: float) -> str:
        """Generate comprehensive optimization report"""
        report = []
        report.append("=" * 60)
        report.append("SOLAR CAR OPTIMIZATION REPORT")
        report.append("=" * 60)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Input parameters
        report.append("INPUT PARAMETERS:")
        report.append(f"  Distance: {distance_km} km")
        report.append(f"  Solar Power: {solar_power_w} W")
        report.append(f"  Battery Voltage: {battery_voltage} V")
        report.append(f"  Max Time: {max_time_hours} hours")
        report.append("")
        
        # Optimization results
        report.append("OPTIMIZATION RESULTS:")
        if result.feasibility_score > 0:
            report.append(f"  ✓ Optimal RPM: {result.optimal_rpm}")
            report.append(f"  ✓ Vehicle Speed: {result.speed_kmh} km/h")
            report.append(f"  ✓ Trip Time: {result.trip_time_hours} hours")
            report.append(f"  ✓ Motor Power: {result.motor_power_w} W")
            report.append(f"  ✓ Motor Efficiency: {result.motor_efficiency}%")
            report.append(f"  ✓ Solar Power Used: {result.solar_power_used_w} W")
            report.append(f"  ✓ Battery Power Used: {result.battery_power_used_w} W")
            report.append(f"  ✓ Energy Needed: {result.energy_needed_wh} Wh")
            report.append(f"  ✓ Battery SOC: {result.battery_soc_percent}%")
            report.append(f"  ✓ Feasibility Score: {result.feasibility_score}")
        else:
            report.append("  ✗ NO FEASIBLE SOLUTION FOUND")
        
        report.append("")
        
        # Constraint analysis
        report.append("CONSTRAINT ANALYSIS:")
        report.append(f"  Time Constraint: {'✓ MET' if result.time_constraint_met else '✗ FAILED'}")
        report.append(f"  Energy Constraint: {'✓ MET' if result.energy_constraint_met else '✗ FAILED'}")
        report.append(f"  Power Constraint: {'✓ MET' if result.power_constraint_met else '✗ FAILED'}")
        
        if result.warnings:
            report.append("")
            report.append("WARNINGS:")
            for warning in result.warnings:
                report.append(f"  ⚠ {warning}")
        
        report.append("")
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def save_results(self, result: OptimizationResult, filename: str = None):
        """Save optimization results to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"solar_car_optimization_{timestamp}.json"
        
        # Convert result to dictionary
        result_dict = asdict(result)
        
        # Add metadata
        result_dict['metadata'] = {
            'timestamp': datetime.now().isoformat(),
            'config_file': 'config.yaml',
            'algorithm_version': '2.0'
        }
        
        with open(filename, 'w') as f:
            json.dump(result_dict, f, indent=2)
        
        self.logger.info(f"Results saved to {filename}")
    
    def generate_visualization(self, results: List[OptimizationResult], 
                            solar_powers: List[float], distances: List[float]):
        """Generate 3D visualization of optimization results"""
        if not results:
            return
        
        # Create meshgrid
        Solar, Distance = np.meshgrid(solar_powers, distances)
        RPM = np.zeros_like(Solar)
        Feasibility = np.zeros_like(Solar)
        
        # Fill in results
        for i, distance in enumerate(distances):
            for j, solar_power in enumerate(solar_powers):
                # Find matching result
                for result in results:
                    if (abs(result.speed_kmh * result.trip_time_hours - distance) < 0.1 and
                        abs(result.solar_power_used_w - solar_power) < 100):
                        RPM[i, j] = result.optimal_rpm
                        Feasibility[i, j] = result.feasibility_score
                        break
                else:
                    RPM[i, j] = np.nan
                    Feasibility[i, j] = 0
        
        # Create figure with subplots
        fig = plt.figure(figsize=(15, 6))
        
        # RPM optimization plot
        ax1 = fig.add_subplot(121, projection='3d')
        surf1 = ax1.plot_surface(Solar/1000, Distance, RPM, 
                               cmap='viridis', alpha=0.8, linewidth=0.5, edgecolors='black')
        ax1.set_xlabel('Solar Power (kW)')
        ax1.set_ylabel('Distance (km)')
        ax1.set_zlabel('Optimal RPM')
        ax1.set_title('Optimal RPM vs Solar Power & Distance')
        
        # Feasibility score plot
        ax2 = fig.add_subplot(122, projection='3d')
        surf2 = ax2.plot_surface(Solar/1000, Distance, Feasibility, 
                               cmap='plasma', alpha=0.8, linewidth=0.5, edgecolors='black')
        ax2.set_xlabel('Solar Power (kW)')
        ax2.set_ylabel('Distance (km)')
        ax2.set_zlabel('Feasibility Score')
        ax2.set_title('Feasibility Score vs Solar Power & Distance')
        
        plt.tight_layout()
        plt.savefig('solar_car_optimization_3d.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        self.logger.info("3D visualization saved as 'solar_car_optimization_3d.png'")


def main():
    """Main program with improved user interface"""
    print("Advanced Solar Car Planning Algorithm v2.0")
    print("=" * 50)
    
    # Initialize planner
    planner = SolarCarPlanner()
    
    while True:
        try:
            print("\nEnter mission parameters:")
            distance = float(input("Distance to travel (km): "))
            solar_power = float(input("Solar power available (W): "))
            battery_voltage = float(input("Battery pack voltage (V): "))
            max_time = float(input("Maximum time allowed (hours): "))
            
            # Optional: elevation profile
            elevation_input = input("Elevation profile (comma-separated, or press Enter for flat): ").strip()
            elevation_profile = None
            if elevation_input:
                elevation_profile = [float(x.strip()) for x in elevation_input.split(',')]
            
            # Run optimization
            print("\nRunning optimization...")
            result = planner.optimize_rpm_with_time_constraint(
                distance, solar_power, battery_voltage, max_time, elevation_profile
            )
            
            # Display results
            report = planner.generate_optimization_report(
                result, distance, solar_power, battery_voltage, max_time
            )
            print(report)
            
            # Save results if configured
            if planner.config.get('output', {}).get('save_results', True):
                planner.save_results(result)
            
            # Continue?
            again = input("\nRun another optimization? (y/n): ").lower().strip()
            if again != 'y':
                break
                
        except ValueError:
            print("Invalid input. Please enter numbers only.")
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            if planner.config.get('output', {}).get('verbose_logging', False):
                import traceback
                traceback.print_exc()
    
    print("\nThank you for using the Advanced Solar Car Planner!")


if __name__ == "__main__":
    main()
