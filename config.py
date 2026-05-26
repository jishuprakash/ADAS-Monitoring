"""
Central configuration for Vehicle Safety Validation & ADAS Monitoring System.

All thresholds and tunables live here for ECU-style validation workflows.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "adas_events.db"
VALIDATION_REPORT_CSV = DATA_DIR / "validation_report.csv"
VALIDATION_REPORT_PDF = DATA_DIR / "validation_report.pdf"

# ---------------------------------------------------------------------------
# Sensor simulator
# ---------------------------------------------------------------------------
SIMULATION_HZ = 10  # samples per second
DEFAULT_FAILURE_RATE = 0.02  # probability of sensor dropout per sample

# Radar (forward object distance, m)
RADAR_MAX_RANGE_M = 120.0
RADAR_NOISE_STD_M = 0.8

# Ultrasonic (short-range, m)
ULTRASONIC_MAX_RANGE_M = 5.0
ULTRASONIC_NOISE_STD_M = 0.15

# Camera lane detection
LANE_WIDTH_M = 3.7
LANE_OFFSET_NOISE_STD_M = 0.05
LANE_DEPARTURE_THRESHOLD_M = 0.45

# Blind spot / rear zone (degrees from vehicle rear centerline)
BLIND_SPOT_ANGLE_DEG = 120.0
BLIND_SPOT_MAX_RANGE_M = 8.0

# ---------------------------------------------------------------------------
# Kalman filter (1D distance fusion: radar + ultrasonic)
# ---------------------------------------------------------------------------
KALMAN_PROCESS_NOISE = 0.05
KALMAN_MEASUREMENT_NOISE_RADAR = 0.64  # ~0.8 m std
KALMAN_MEASUREMENT_NOISE_ULTRASONIC = 0.0225  # ~0.15 m std
FUSION_CONFIDENCE_MIN = 0.0
FUSION_CONFIDENCE_MAX = 1.0

# ---------------------------------------------------------------------------
# ADAS safety logic
# ---------------------------------------------------------------------------
FCW_TTC_THRESHOLD_S = 2.5
FCW_MIN_SPEED_KMH = 15.0
FCW_MIN_DISTANCE_M = 3.0

LDW_LANE_OFFSET_THRESHOLD_M = LANE_DEPARTURE_THRESHOLD_M
LDW_MIN_SPEED_KMH = 40.0

EMERGENCY_BRAKE_SPEED_THRESHOLD_KMH = 80.0
EMERGENCY_BRAKE_DISTANCE_M = 15.0

# Object detection confidence (simulated camera/radar flag)
OBJECT_DETECTION_CONFIDENCE_THRESHOLD = 0.6

# ---------------------------------------------------------------------------
# Test scenarios (ground-truth expectations for validation)
# ---------------------------------------------------------------------------
SCENARIOS = {
    "highway": {
        "description": "High-speed cruise with occasional cut-in",
        "duration_s": 30,
        "base_speed_kmh": 100.0,
        "base_distance_m": 88.0,
        "lane_offset_m": 0.1,
        "expect_fcw": False,
        "expect_ldw": False,
    },
    "city": {
        "description": "Urban traffic with close following",
        "duration_s": 25,
        "base_speed_kmh": 45.0,
        "base_distance_m": 12.0,
        "lane_offset_m": 0.2,
        "expect_fcw": True,
        "expect_ldw": False,
    },
    "parking": {
        "description": "Low-speed maneuvering with lane drift",
        "duration_s": 20,
        "base_speed_kmh": 12.0,
        "base_distance_m": 8.0,
        "lane_offset_m": 0.55,
        "expect_fcw": False,
        "expect_ldw": True,
    },
}

# ---------------------------------------------------------------------------
# Validation metrics
# ---------------------------------------------------------------------------
VALIDATION_FP_RATE_MAX = 0.15
VALIDATION_DETECTION_ACCURACY_MIN = 0.75
VALIDATION_TEST_RUNS = 3

# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
DASHBOARD_HISTORY_POINTS = 200
ALERT_PANEL_MAX_ROWS = 50
