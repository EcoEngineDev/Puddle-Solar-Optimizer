# Quick test of the improved optimization
from rpm_finder import RPMFinder

finder = RPMFinder()

print("Testing RPM optimization improvements:")
print("=" * 50)

# Test cases: same distance, different power levels
test_cases = [
    (20, 2000, "Low Solar Power"),
    (20, 4000, "Medium Solar Power"), 
    (20, 6000, "High Solar Power"),
    (20, 8000, "Very High Solar Power")
]

print("Distance | Solar | RPM  | Speed | Efficiency | Motor Power")
print("-" * 65)

for dist, solar, name in test_cases:
    print(f"\n{name} ({solar}W):")
    result = finder.find_optimal_rpm(dist, solar, 105, debug=True)
    if result:
        print(f"{dist:>6} km | {solar:>4}W | {result['rpm']:>4} | "
              f"{result['speed_kmh']:>5.1f} | {result['motor_eff']:>8.1f}% | "
              f"{result['motor_power_w']:>9}W")
    else:
        print(f"{dist:>6} km | {solar:>4}W | No feasible solution")

print("\n" + "="*50)
print("Expected: Higher solar power should lead to higher RPMs and speeds")
print("If not, the algorithm needs further adjustment.")
