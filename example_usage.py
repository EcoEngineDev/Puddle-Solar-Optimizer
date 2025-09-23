#!/usr/bin/env python3
"""
Example usage of the Advanced Solar Car Planning Algorithm
=========================================================

This script demonstrates how to use the new solar car planner with various scenarios.
"""

from solar_car_planner import SolarCarPlanner
import matplotlib.pyplot as plt

def example_basic_optimization():
    """Example 1: Basic optimization with time constraints"""
    print("Example 1: Basic Optimization with Time Constraints")
    print("=" * 55)
    
    planner = SolarCarPlanner()
    
    # Mission parameters
    distance_km = 50.0
    solar_power_w = 4000.0
    battery_voltage = 105.0
    max_time_hours = 3.0
    
    # Run optimization
    result = planner.optimize_rpm_with_time_constraint(
        distance_km, solar_power_w, battery_voltage, max_time_hours
    )
    
    # Display results
    report = planner.generate_optimization_report(
        result, distance_km, solar_power_w, battery_voltage, max_time_hours
    )
    print(report)
    
    return result

def example_elevation_profile():
    """Example 2: Optimization with elevation profile"""
    print("\nExample 2: Optimization with Elevation Profile")
    print("=" * 50)
    
    planner = SolarCarPlanner()
    
    # Mission parameters with elevation changes
    distance_km = 60.0
    solar_power_w = 3500.0
    battery_voltage = 110.0
    max_time_hours = 4.0
    
    # Elevation profile (meters above sea level)
    elevation_profile = [0, 50, 100, 150, 120, 80, 40, 0]  # Hills and valleys
    
    # Run optimization
    result = planner.optimize_rpm_with_time_constraint(
        distance_km, solar_power_w, battery_voltage, max_time_hours, elevation_profile
    )
    
    # Display results
    report = planner.generate_optimization_report(
        result, distance_km, solar_power_w, battery_voltage, max_time_hours
    )
    print(report)
    
    return result

def example_time_critical_mission():
    """Example 3: Time-critical mission"""
    print("\nExample 3: Time-Critical Mission")
    print("=" * 35)
    
    planner = SolarCarPlanner()
    
    # Mission parameters - must complete in 2 hours
    distance_km = 40.0
    solar_power_w = 6000.0
    battery_voltage = 115.0
    max_time_hours = 2.0  # Very tight time constraint
    
    # Run optimization
    result = planner.optimize_rpm_with_time_constraint(
        distance_km, solar_power_w, battery_voltage, max_time_hours
    )
    
    # Display results
    report = planner.generate_optimization_report(
        result, distance_km, solar_power_w, battery_voltage, max_time_hours
    )
    print(report)
    
    return result

def example_energy_limited_mission():
    """Example 4: Energy-limited mission"""
    print("\nExample 4: Energy-Limited Mission")
    print("=" * 38)
    
    planner = SolarCarPlanner()
    
    # Mission parameters - low battery, must be efficient
    distance_km = 30.0
    solar_power_w = 2000.0
    battery_voltage = 95.0  # Low battery voltage
    max_time_hours = 6.0    # Plenty of time, focus on efficiency
    
    # Run optimization
    result = planner.optimize_rpm_with_time_constraint(
        distance_km, solar_power_w, battery_voltage, max_time_hours
    )
    
    # Display results
    report = planner.generate_optimization_report(
        result, distance_km, solar_power_w, battery_voltage, max_time_hours
    )
    print(report)
    
    return result

def example_parameter_sweep():
    """Example 5: Parameter sweep analysis"""
    print("\nExample 5: Parameter Sweep Analysis")
    print("=" * 40)
    
    planner = SolarCarPlanner()
    
    # Test different solar power levels
    solar_powers = [2000, 4000, 6000, 8000]
    distances = [30, 50, 70]
    battery_voltage = 105.0
    max_time_hours = 4.0
    
    results = []
    
    print("Running parameter sweep...")
    for distance in distances:
        for solar_power in solar_powers:
            result = planner.optimize_rpm_with_time_constraint(
                distance, solar_power, battery_voltage, max_time_hours
            )
            if result.feasibility_score > 0:
                results.append(result)
                print(f"Distance: {distance}km, Solar: {solar_power}W -> "
                      f"RPM: {result.optimal_rpm}, Time: {result.trip_time_hours}h, "
                      f"Score: {result.feasibility_score}")
    
    return results

def main():
    """Run all examples"""
    print("Advanced Solar Car Planning Algorithm - Examples")
    print("=" * 55)
    
    try:
        # Run examples
        result1 = example_basic_optimization()
        result2 = example_elevation_profile()
        result3 = example_time_critical_mission()
        result4 = example_energy_limited_mission()
        results = example_parameter_sweep()
        
        print("\n" + "=" * 55)
        print("All examples completed successfully!")
        print("=" * 55)
        
        # Summary of all results
        all_results = [result1, result2, result3, result4] + results
        feasible_results = [r for r in all_results if r.feasibility_score > 0]
        
        if feasible_results:
            avg_rpm = sum(r.optimal_rpm for r in feasible_results) / len(feasible_results)
            avg_speed = sum(r.speed_kmh for r in feasible_results) / len(feasible_results)
            avg_efficiency = sum(r.motor_efficiency for r in feasible_results) / len(feasible_results)
            
            print(f"\nSummary of {len(feasible_results)} feasible solutions:")
            print(f"  Average Optimal RPM: {avg_rpm:.0f}")
            print(f"  Average Speed: {avg_speed:.1f} km/h")
            print(f"  Average Motor Efficiency: {avg_efficiency:.1f}%")
        
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
