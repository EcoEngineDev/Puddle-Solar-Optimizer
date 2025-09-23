#!/usr/bin/env python3
"""
Simple test script for the solar car planning algorithm
"""

def test_basic_functionality():
    """Test basic functionality of the solar car planner"""
    try:
        from solar_car_planner import SolarCarPlanner
        
        print("Testing Solar Car Planner...")
        
        # Initialize planner
        planner = SolarCarPlanner()
        print("✓ Planner initialized successfully")
        
        # Test basic optimization
        result = planner.optimize_rpm_with_time_constraint(
            distance_km=50.0,
            solar_power_w=4000.0,
            battery_voltage=105.0,
            max_time_hours=3.0
        )
        
        print("✓ Optimization completed")
        print(f"  Optimal RPM: {result.optimal_rpm}")
        print(f"  Speed: {result.speed_kmh} km/h")
        print(f"  Trip Time: {result.trip_time_hours} hours")
        print(f"  Feasibility Score: {result.feasibility_score}")
        
        # Test with elevation profile
        result2 = planner.optimize_rpm_with_time_constraint(
            distance_km=40.0,
            solar_power_w=3500.0,
            battery_voltage=110.0,
            max_time_hours=2.5,
            elevation_profile=[0, 30, 60, 40, 0]
        )
        
        print("✓ Elevation profile test completed")
        print(f"  Optimal RPM: {result2.optimal_rpm}")
        print(f"  Speed: {result2.speed_kmh} km/h")
        
        # Test report generation
        report = planner.generate_optimization_report(
            result, 50.0, 4000.0, 105.0, 3.0
        )
        print("✓ Report generation completed")
        
        print("\nAll tests passed! ✓")
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_basic_functionality()
