"""
Multi-sensor ADAS data simulator: radar, ultrasonic, camera (lane), blind spot.
"""

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterator, Optional

import numpy as np

from config import (
    BLIND_SPOT_ANGLE_DEG,
    BLIND_SPOT_MAX_RANGE_M,
    DEFAULT_FAILURE_RATE,
    LANE_OFFSET_NOISE_STD_M,
    RADAR_MAX_RANGE_M,
    RADAR_NOISE_STD_M,
    SCENARIOS,
    SIMULATION_HZ,
    ULTRASONIC_MAX_RANGE_M,
    ULTRASONIC_NOISE_STD_M,
)


@dataclass
class SensorReading:
    """Single timestep of simulated vehicle and sensor data."""

    timestamp: str
    scenario: str
    speed_kmh: float
    true_distance_m: float
    radar_distance_m: Optional[float]
    ultrasonic_distance_m: Optional[float]
    lane_offset_m: float
    object_detected: bool
    blind_spot_object: bool
    rear_object_angle_deg: float
    radar_failed: bool
    ultrasonic_failed: bool
    camera_failed: bool
    ttc_s: float


@dataclass
class SensorSimulator:
    """
    Generates realistic noisy ADAS sensor streams for a named scenario.

    Attributes:
        scenario: One of highway | city | parking.
        failure_rate: Per-sensor dropout probability [0, 1].
        seed: RNG seed for reproducible validation runs.
    """

    scenario: str = "highway"
    failure_rate: float = DEFAULT_FAILURE_RATE
    seed: Optional[int] = None
    _rng: random.Random = field(init=False, repr=False)
    _np_rng: np.random.Generator = field(init=False, repr=False)
    _t: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        """Initialize RNG and validate scenario."""
        if self.scenario not in SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{self.scenario}'. "
                f"Choose from: {list(SCENARIOS.keys())}"
            )
        self._rng = random.Random(self.seed)
        self._np_rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        """Reset simulation clock."""
        self._t = 0.0

    def _ground_truth(self) -> Dict[str, float]:
        """
        Compute latent vehicle state for current scenario and time.

        Returns:
            Dict with speed_kmh, true_distance_m, lane_offset_m, etc.
        """
        cfg = SCENARIOS[self.scenario]
        dt = 1.0 / SIMULATION_HZ
        self._t += dt
        t = self._t

        speed = cfg["base_speed_kmh"] + 3.0 * math.sin(t * 0.3)
        distance = cfg["base_distance_m"]

        # Scenario-specific events
        if self.scenario == "city" and 8.0 < t < 14.0:
            distance = max(5.0, distance - (t - 8.0) * 1.2)
            speed = max(25.0, speed - (t - 8.0) * 2.0)
        elif self.scenario == "highway" and 15.0 < t < 20.0:
            distance = max(20.0, distance - (t - 15.0) * 3.0)
        elif self.scenario == "parking":
            distance = max(1.5, cfg["base_distance_m"] - 0.05 * t)
            speed = max(8.0, cfg["base_speed_kmh"])

        lane = cfg["lane_offset_m"] + 0.08 * math.sin(t * 0.5)
        if self.scenario == "parking" and t > 10.0:
            lane = cfg["lane_offset_m"] + 0.15 * (t - 10.0)

        # Rear blind-spot object (simulated angle from rear centerline)
        rear_angle = 180.0 + 40.0 * math.sin(t * 0.7)
        angle_from_rear = abs(((rear_angle - 180.0 + 180) % 360) - 180.0)
        in_blind_zone = angle_from_rear <= BLIND_SPOT_ANGLE_DEG / 2.0
        blind_spot_dist = 4.0 + 2.0 * math.sin(t * 0.4)
        blind_spot_object = (
            in_blind_zone
            and blind_spot_dist < BLIND_SPOT_MAX_RANGE_M
            and self._rng.random() > 0.3
        )

        speed_ms = speed / 3.6
        ttc = distance / speed_ms if speed_ms > 0.1 else 999.0

        return {
            "speed_kmh": speed,
            "true_distance_m": distance,
            "lane_offset_m": lane,
            "rear_object_angle_deg": rear_angle,
            "blind_spot_object": blind_spot_object,
            "ttc_s": ttc,
        }

    def _apply_sensor_noise(
        self, true_distance_m: float
    ) -> tuple[float, Optional[float]]:
        """
        Add Gaussian noise and clamp to sensor ranges.

        Ultrasonic returns no reading when the target is beyond its range
        (real sensors do not report max-range as object distance).

        Args:
            true_distance_m: Ground-truth forward distance.

        Returns:
            Tuple (radar_reading, ultrasonic_reading or None) before failures.
        """
        radar = true_distance_m + self._np_rng.normal(0, RADAR_NOISE_STD_M)
        radar = float(np.clip(radar, 0.5, RADAR_MAX_RANGE_M))

        if true_distance_m > ULTRASONIC_MAX_RANGE_M:
            ultrasonic = None
        else:
            ultrasonic = true_distance_m + self._np_rng.normal(
                0, ULTRASONIC_NOISE_STD_M
            )
            ultrasonic = float(np.clip(ultrasonic, 0.2, ULTRASONIC_MAX_RANGE_M))

        return radar, ultrasonic

    def _maybe_fail(self) -> tuple[bool, bool, bool]:
        """
        Draw independent sensor failure flags.

        Returns:
            (radar_failed, ultrasonic_failed, camera_failed)
        """
        r = self._rng.random() < self.failure_rate
        u = self._rng.random() < self.failure_rate
        c = self._rng.random() < self.failure_rate * 0.5
        return r, u, c

    def read(self) -> SensorReading:
        """
        Generate one synchronized sensor sample.

        Returns:
            SensorReading dataclass for current timestep.
        """
        gt = self._ground_truth()
        radar_raw, us_raw = self._apply_sensor_noise(gt["true_distance_m"])
        radar_fail, us_fail, cam_fail = self._maybe_fail()

        if us_fail:
            us_raw = None

        lane = gt["lane_offset_m"]
        if not cam_fail:
            lane += self._np_rng.normal(0, LANE_OFFSET_NOISE_STD_M)
        else:
            lane = float("nan")

        lane_val = lane if not math.isnan(lane) else gt["lane_offset_m"]

        object_detected = (
            gt["true_distance_m"] < RADAR_MAX_RANGE_M * 0.8
            and gt["speed_kmh"] > 5
            and self._rng.random() > 0.1
        )

        return SensorReading(
            timestamp=datetime.now(timezone.utc).isoformat(),
            scenario=self.scenario,
            speed_kmh=gt["speed_kmh"],
            true_distance_m=gt["true_distance_m"],
            radar_distance_m=None if radar_fail else radar_raw,
            ultrasonic_distance_m=us_raw,
            lane_offset_m=lane_val,
            object_detected=object_detected,
            blind_spot_object=gt["blind_spot_object"],
            rear_object_angle_deg=gt["rear_object_angle_deg"],
            radar_failed=radar_fail,
            ultrasonic_failed=us_fail,
            camera_failed=cam_fail,
            ttc_s=gt["ttc_s"],
        )

    def stream(
        self, duration_s: Optional[float] = None
    ) -> Iterator[SensorReading]:
        """
        Yield readings until duration elapsed.

        Args:
            duration_s: Override scenario default duration.

        Yields:
            SensorReading per simulation tick.
        """
        cfg = SCENARIOS[self.scenario]
        total = duration_s if duration_s is not None else cfg["duration_s"]
        n_samples = int(total * SIMULATION_HZ)
        self.reset()
        for _ in range(n_samples):
            yield self.read()
