"""
Vehicle Safety Validation & ADAS Monitoring System — CLI entry point.

Usage:
    python main.py                  # print help
    python main.py simulate         # headless simulation + DB log
    python main.py validate         # run test suite, export CSV/PDF
    python main.py dashboard        # launch Streamlit (or use streamlit run)
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

# Ensure package root on path when run as script
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import SCENARIOS, SIMULATION_HZ
from database import create_session, init_database, log_alert, log_sensor_event
from kalman_filter import DistanceKalmanFilter, compare_raw_vs_fused
from safety_logic import SafetyLogicEngine
from sensor_simulator import SensorSimulator
from validation import run_and_export, run_scenario_validation


def run_headless_simulation(scenario: str, duration_s: Optional[float] = None) -> str:
    """
    Run simulation without GUI; log to SQLite.

    Args:
        scenario: Scenario key.
        duration_s: Optional duration override.

    Returns:
        Session ID string.
    """
    init_database()
    session_id = create_session(scenario)
    sim = SensorSimulator(scenario=scenario)
    kf = DistanceKalmanFilter()
    kf.reset(SCENARIOS[scenario]["base_distance_m"])
    safety = SafetyLogicEngine()

    print(f"Session {session_id} | scenario={scenario}")
    n = 0
    for reading in sim.stream(duration_s=duration_s):
        fusion = kf.update(
            reading.radar_distance_m,
            reading.ultrasonic_distance_m,
        )
        alerts = safety.evaluate(
            reading, fusion.fused_distance_m, fusion.confidence
        )
        compare_raw_vs_fused(
            reading.true_distance_m,
            reading.radar_distance_m,
            reading.ultrasonic_distance_m,
            fusion.fused_distance_m,
        )
        log_sensor_event(
            session_id,
            {
                "timestamp": reading.timestamp,
                "scenario": scenario,
                "speed_kmh": reading.speed_kmh,
                "radar_distance_m": reading.radar_distance_m,
                "ultrasonic_distance_m": reading.ultrasonic_distance_m,
                "fused_distance_m": fusion.fused_distance_m,
                "fusion_confidence": fusion.confidence,
                "lane_offset_m": reading.lane_offset_m,
                "object_detected": reading.object_detected,
                "blind_spot_object": reading.blind_spot_object,
                "rear_object_angle_deg": reading.rear_object_angle_deg,
                "radar_failed": reading.radar_failed,
                "ultrasonic_failed": reading.ultrasonic_failed,
                "camera_failed": reading.camera_failed,
            },
        )
        for a in alerts:
            log_alert(session_id, a.alert_type, a.message, a.severity, a.extra)
            print(f"  [{a.alert_type}] {a.message}")
        n += 1

    print(f"Completed {n} samples at {SIMULATION_HZ} Hz")
    return session_id


def main() -> None:
    """Parse CLI and dispatch commands."""
    parser = argparse.ArgumentParser(
        description="Vehicle Safety Validation & ADAS Monitoring System",
    )
    sub = parser.add_subparsers(dest="command")

    p_sim = sub.add_parser("simulate", help="Headless simulation with DB logging")
    p_sim.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default="highway",
    )
    p_sim.add_argument("--duration", type=float, default=None)

    sub.add_parser("validate", help="Run validation suite and export reports")
    sub.add_parser("dashboard", help="Launch Streamlit dashboard")

    args = parser.parse_args()

    if args.command == "simulate":
        run_headless_simulation(args.scenario, args.duration)
    elif args.command == "validate":
        result = run_and_export()
        status = "PASS" if result["overall_pass"] else "FAIL"
        print(f"Validation: {status}")
        print(f"CSV: {result['csv_path']}")
        print(f"PDF: {result['pdf_path']}")
        sys.exit(0 if result["overall_pass"] else 1)
    elif args.command == "dashboard":
        import subprocess

        dashboard_path = _ROOT / "dashboard.py"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(dashboard_path),
                "--server.headless",
                "true",
            ],
            check=True,
        )
    else:
        parser.print_help()
        print("\nQuick start:")
        print("  python main.py validate")
        print("  streamlit run dashboard.py")


if __name__ == "__main__":
    main()
