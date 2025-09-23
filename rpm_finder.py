
# Simple RPM Finder - input distance, solar power, battery voltage -> get optimal RPM

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Optional, Dict

# Scipy for interpolation, fallback if not available
try:
    from scipy.interpolate import LinearNDInterpolator
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# Motor test data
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

# Process motor data
data = np.array(MOTOR_DATA)
RPMs = data[:, 5]
Torques = data[:, 4] / 1000.0  # Convert to N·m
Pin = data[:, 2]
Eff = data[:, 7] / 100.0

# Setup interpolation
if SCIPY_AVAILABLE:
    points = np.column_stack((RPMs, Torques))
    interp_pin = LinearNDInterpolator(points, Pin)
    interp_eff = LinearNDInterpolator(points, Eff)
else:
    interp_pin = interp_eff = None


class RPMFinder:
    # RPM finder for solar vehicles
    
    def __init__(self):
        # Vehicle specs
        self.wheel_diameter = 0.5
        self.gear_ratio = 6.0
        self.vehicle_mass = 300
        self.drag_coeff = 0.20
        self.frontal_area = 1.0
        self.rolling_resistance = 0.006
        
        # Battery specs (30s1p)
        self.pack_voltage = 111.0
        self.pack_capacity = 50.0
        self.max_discharge = 150.0
    
    def get_motor_performance(self, rpm: float, torque: float) -> Dict:
        # Get motor power and efficiency
        if SCIPY_AVAILABLE and interp_pin is not None:
            pin = interp_pin(rpm, torque)
            eff = interp_eff(rpm, torque)
            if not (np.isnan(pin) or np.isnan(eff)):
                return {"Pin": float(pin), "eff": float(eff)}
        
        # Fallback method
        distances = (RPMs - rpm)**2 + (Torques - torque)**2
        idx = np.argmin(distances)
        return {"Pin": float(Pin[idx]), "eff": float(Eff[idx])}
    
    def rpm_to_speed(self, rpm: float) -> float:
        # Convert RPM to speed (m/s)
        wheel_rpm = rpm / self.gear_ratio
        wheel_rps = wheel_rpm / 60.0
        return wheel_rps * np.pi * self.wheel_diameter
    
    def speed_to_rpm(self, speed: float) -> float:
        # Convert speed to RPM
        wheel_rps = speed / (np.pi * self.wheel_diameter)
        wheel_rpm = wheel_rps * 60.0
        return wheel_rpm * self.gear_ratio
    
    def vehicle_power_needed(self, speed: float) -> float:
        # Power needed for vehicle resistance
        # Aero drag
        aero_force = 0.5 * 1.225 * self.drag_coeff * self.frontal_area * speed**2
        # Rolling resistance
        roll_force = self.rolling_resistance * self.vehicle_mass * 9.81
        # Wheel power
        wheel_power = (aero_force + roll_force) * speed
        # Motor power (95% drivetrain efficiency)
        return wheel_power / 0.95
    
    def required_torque(self, rpm: float) -> float:
        # Calculate required torque
        speed = self.rpm_to_speed(rpm)
        power_needed = self.vehicle_power_needed(speed)
        if rpm <= 0:
            return float('inf')
        omega = rpm * 2 * np.pi / 60.0
        return power_needed / omega
    
    def battery_soc_from_voltage(self, voltage: float) -> float:
        # Estimate SOC from voltage
        # Linear approximation for 30s pack
        min_v = 30 * 3.0  # 90V empty
        max_v = 30 * 4.2  # 126V full
        soc = (voltage - min_v) / (max_v - min_v)
        return max(0.0, min(1.0, soc))
    
    def find_optimal_rpm(self, distance_km: float, solar_power_w: float, 
                        battery_voltage: float, debug: bool = False) -> Optional[Dict]:
        # Find optimal RPM
        
        # Calculate available power
        soc = self.battery_soc_from_voltage(battery_voltage)
        battery_power = self.pack_voltage * self.max_discharge * soc
        total_power = solar_power_w + battery_power
        
        if debug:
            print(f"Debug: Solar={solar_power_w}W, Battery={battery_power:.0f}W, Total={total_power:.0f}W")
        
        # Search RPMs
        rpm_range = np.linspace(2000, 6000, 100)
        best_result = None
        candidates = []
        
        for rpm in rpm_range:
            # Required torque
            required_torque = self.required_torque(rpm)
            
            # Motor performance
            motor_perf = self.get_motor_performance(rpm, required_torque)
            
            # Power check
            if motor_perf["Pin"] > total_power:
                continue
            
            # Trip metrics
            speed_ms = self.rpm_to_speed(rpm)
            speed_kmh = speed_ms * 3.6
            trip_time_h = distance_km / speed_kmh
            
            # Power split
            pv_power = min(solar_power_w, motor_perf["Pin"])
            battery_power_used = motor_perf["Pin"] - pv_power
            
            # Energy check
            energy_needed_wh = battery_power_used * trip_time_h
            energy_available_wh = self.pack_capacity * self.pack_voltage * soc * 0.8
            
            if energy_needed_wh > energy_available_wh:
                continue
            
            # Improved scoring: favor higher speeds when excess power is available
            power_utilization = motor_perf["Pin"] / total_power
            speed_factor = min(speed_kmh / 70.0, 1.0)  # Cap at 70 km/h
            excess_power_factor = max(0, (total_power - motor_perf["Pin"]) / total_power)
            
            # Weight efficiency less when we have excess power
            if excess_power_factor > 0.3:  # Lots of excess power
                score = motor_perf["eff"] * 0.4 + speed_factor * 0.6
            else:  # Limited power
                score = motor_perf["eff"] * 0.7 + speed_factor * 0.3
            
            result = {
                "rpm": int(rpm),
                "speed_kmh": round(speed_kmh, 1),
                "trip_time_h": round(trip_time_h, 2),
                "motor_power_w": int(motor_perf["Pin"]),
                "motor_eff": round(motor_perf["eff"] * 100, 1),
                "pv_power_w": int(pv_power),
                "battery_power_w": int(battery_power_used),
                "energy_needed_wh": int(energy_needed_wh),
                "soc": round(soc * 100, 1),
                "score": score,
                "excess_power_factor": excess_power_factor
            }
            
            candidates.append(result)
            
            if best_result is None or score > best_result["score"]:
                best_result = result
        
        if debug and candidates:
            print("Top 3 candidates:")
            sorted_candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)[:3]
            for i, c in enumerate(sorted_candidates):
                print(f"{i+1}. RPM={c['rpm']}, Speed={c['speed_kmh']}, Eff={c['motor_eff']}%, Score={c['score']:.3f}")
        
        return best_result


def get_user_inputs():
    # Get user inputs
    print("RPM Finder for Solar Vehicles")
    print("=" * 35)
    print()
    
    try:
        distance = float(input("Enter distance to travel (km): "))
        solar_power = float(input("Enter solar power available (W): "))
        battery_voltage = float(input("Enter battery pack voltage (V): "))
        
        return distance, solar_power, battery_voltage
    except ValueError:
        print("Invalid input. Please enter numbers only.")
        return None


def create_rpm_graph():
    # Create advanced 3D/4D RPM optimization graphs
    print("\nGenerating advanced RPM optimization graphs...")
    
    finder = RPMFinder()
    
    # Create finer grid for better resolution
    distances = np.linspace(5, 50, 20)
    solar_powers = np.linspace(1000, 8000, 20)
    battery_voltages = [90, 105, 120]  # Different SOC levels
    
    # Storage for all data
    rpm_grids = {}
    speed_grids = {}
    efficiency_grids = {}
    power_grids = {}
    
    for voltage in battery_voltages:
        rpm_grid = np.zeros((len(distances), len(solar_powers)))
        speed_grid = np.zeros((len(distances), len(solar_powers)))
        eff_grid = np.zeros((len(distances), len(solar_powers)))
        power_grid = np.zeros((len(distances), len(solar_powers)))
        
        for i, dist in enumerate(distances):
            for j, solar in enumerate(solar_powers):
                result = finder.find_optimal_rpm(dist, solar, voltage)
                if result:
                    rpm_grid[i, j] = result["rpm"]
                    speed_grid[i, j] = result["speed_kmh"]
                    eff_grid[i, j] = result["motor_eff"]
                    power_grid[i, j] = result["motor_power_w"]
                else:
                    rpm_grid[i, j] = np.nan
                    speed_grid[i, j] = np.nan
                    eff_grid[i, j] = np.nan
                    power_grid[i, j] = np.nan
        
        rpm_grids[voltage] = rpm_grid
        speed_grids[voltage] = speed_grid
        efficiency_grids[voltage] = eff_grid
        power_grids[voltage] = power_grid
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(20, 15))
    
    # 3D Surface Plot
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    X, Y = np.meshgrid(solar_powers/1000, distances)
    surf = ax1.plot_surface(X, Y, rpm_grids[105], cmap='viridis', alpha=0.8)
    ax1.set_xlabel('Solar Power (kW)')
    ax1.set_ylabel('Distance (km)')
    ax1.set_zlabel('Optimal RPM')
    ax1.set_title('3D RPM Surface (105V Battery)')
    
    # 2D Contour with multiple battery levels (4D representation)
    ax2 = fig.add_subplot(2, 3, 2)
    colors = ['blue', 'green', 'red']
    for i, voltage in enumerate(battery_voltages):
        cs = ax2.contour(X, Y, rpm_grids[voltage], levels=8, colors=colors[i], alpha=0.7)
        ax2.clabel(cs, inline=True, fontsize=8, fmt='%d')
    ax2.set_xlabel('Solar Power (kW)')
    ax2.set_ylabel('Distance (km)')
    ax2.set_title('4D RPM Map (Blue=90V, Green=105V, Red=120V)')
    ax2.grid(True, alpha=0.3)
    
    # Speed optimization
    ax3 = fig.add_subplot(2, 3, 3)
    cs3 = ax3.contourf(X, Y, speed_grids[105], levels=15, cmap='plasma')
    plt.colorbar(cs3, ax=ax3, label='Speed (km/h)')
    ax3.set_xlabel('Solar Power (kW)')
    ax3.set_ylabel('Distance (km)')
    ax3.set_title('Vehicle Speed Map')
    
    # Efficiency map
    ax4 = fig.add_subplot(2, 3, 4)
    cs4 = ax4.contourf(X, Y, efficiency_grids[105], levels=15, cmap='RdYlGn')
    plt.colorbar(cs4, ax=ax4, label='Efficiency (%)')
    ax4.set_xlabel('Solar Power (kW)')
    ax4.set_ylabel('Distance (km)')
    ax4.set_title('Motor Efficiency Map')
    
    # Power utilization
    ax5 = fig.add_subplot(2, 3, 5)
    cs5 = ax5.contourf(X, Y, power_grids[105], levels=15, cmap='hot')
    plt.colorbar(cs5, ax=ax5, label='Motor Power (W)')
    ax5.set_xlabel('Solar Power (kW)')
    ax5.set_ylabel('Distance (km)')
    ax5.set_title('Motor Power Usage Map')
    
    # 3D Speed surface
    ax6 = fig.add_subplot(2, 3, 6, projection='3d')
    surf2 = ax6.plot_surface(X, Y, speed_grids[105], cmap='plasma', alpha=0.8)
    ax6.set_xlabel('Solar Power (kW)')
    ax6.set_ylabel('Distance (km)')
    ax6.set_zlabel('Speed (km/h)')
    ax6.set_title('3D Speed Surface')
    
    plt.tight_layout()
    plt.savefig('advanced_rpm_optimization.png', dpi=300, bbox_inches='tight')
    print("Advanced graph saved as 'advanced_rpm_optimization.png'")
    
    # Create separate 3D interactive-style plot
    fig2 = plt.figure(figsize=(12, 10))
    ax = fig2.add_subplot(111, projection='3d')
    
    # Plot multiple surfaces for different battery levels
    for i, voltage in enumerate(battery_voltages):
        surf = ax.plot_surface(X, Y, rpm_grids[voltage], alpha=0.6, 
                              cmap=['Blues', 'Greens', 'Reds'][i])
    
    ax.set_xlabel('Solar Power (kW)')
    ax.set_ylabel('Distance (km)')
    ax.set_zlabel('Optimal RPM')
    ax.set_title('4D RPM Optimization\n(Multiple Battery Levels)')
    
    plt.savefig('3d_rpm_optimization.png', dpi=300, bbox_inches='tight')
    print("3D graph saved as '3d_rpm_optimization.png'")
    
    # Analysis output
    print("\nOptimization Analysis:")
    print("=" * 50)
    
    # Test high vs low power scenarios
    test_cases = [
        (20, 2000, "Low Power"),
        (20, 6000, "High Power"),
        (40, 4000, "Long Distance")
    ]
    
    print("Scenario       | Solar | RPM  | Speed | Efficiency | Power")
    print("-" * 60)
    
    for dist, solar, name in test_cases:
        result = finder.find_optimal_rpm(dist, solar, 105)
        if result:
            print(f"{name:<14} | {solar:>4}W | {result['rpm']:>4} | "
                  f"{result['speed_kmh']:>5.1f} | {result['motor_eff']:>8.1f}% | "
                  f"{result['motor_power_w']:>5}W")
    
    print(f"\nFixed Issues:")
    print("- Now optimizes for efficiency + power utilization + speed")
    print("- Higher solar power should now favor higher RPMs")
    print("- 3D/4D visualization shows all relationships")


def main():
    # Main program
    finder = RPMFinder()
    
    while True:
        # Get inputs
        inputs = get_user_inputs()
        if inputs is None:
            continue
        
        distance, solar_power, battery_voltage = inputs
        
        # Find RPM
        result = finder.find_optimal_rpm(distance, solar_power, battery_voltage)
        
        print("\n" + "=" * 50)
        if result:
            print("OPTIMAL RPM FOUND!")
            print("=" * 50)
            print(f"Optimal RPM: {result['rpm']} RPM")
            print(f"Vehicle Speed: {result['speed_kmh']} km/h")
            print(f"Trip Time: {result['trip_time_h']} hours")
            print(f"Motor Power: {result['motor_power_w']} W")
            print(f"Motor Efficiency: {result['motor_eff']}%")
            print(f"Solar Power Used: {result['pv_power_w']} W")
            print(f"Battery Power Used: {result['battery_power_w']} W")
            print(f"Battery SOC: {result['soc']}%")
            print(f"Energy Needed: {result['energy_needed_wh']} Wh")
        else:
            print("NO FEASIBLE SOLUTION")
            print("=" * 50)
            print("Try:")
            print("- Reducing distance")
            print("- Increasing solar power")
            print("- Charging battery more")
        
        print("\n" + "=" * 50)
        
        # Continue?
        again = input("\nFind another RPM? (y/n): ").lower().strip()
        if again != 'y':
            break
    
    # Graph?
    create_graph = input("\nGenerate RPM optimization graph? (y/n): ").lower().strip()
    if create_graph == 'y':
        create_rpm_graph()
    
    print("\nThank you for using RPM Finder!")


if __name__ == "__main__":
    main()
