"""
1D Kalman filter for fusing radar and ultrasonic distance measurements.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from config import (
    FUSION_CONFIDENCE_MAX,
    FUSION_CONFIDENCE_MIN,
    KALMAN_MEASUREMENT_NOISE_RADAR,
    KALMAN_MEASUREMENT_NOISE_ULTRASONIC,
    KALMAN_PROCESS_NOISE,
)


@dataclass
class KalmanFusionResult:
    """Output bundle from one fusion update step."""

    fused_distance_m: float
    confidence: float
    innovation_radar: Optional[float] = None
    innovation_ultrasonic: Optional[float] = None


@dataclass
class DistanceKalmanFilter:
    """
    Scalar Kalman filter for forward object distance (meters).

    Uses a random-walk model: x_k = x_{k-1} + w, with optional radar
    and ultrasonic measurements each cycle.
    """

    process_noise: float = KALMAN_PROCESS_NOISE
    measurement_noise_radar: float = KALMAN_MEASUREMENT_NOISE_RADAR
    measurement_noise_ultrasonic: float = KALMAN_MEASUREMENT_NOISE_ULTRASONIC

    x: float = 30.0
    P: float = 4.0
    _last_innovations: list = field(default_factory=list, repr=False)

    def reset(self, initial_distance_m: float = 30.0) -> None:
        """
        Reset filter state.

        Args:
            initial_distance_m: Starting distance estimate.
        """
        self.x = initial_distance_m
        self.P = 4.0
        self._last_innovations = []

    def _predict(self) -> None:
        """Advance state covariance (random walk on distance)."""
        self.P = self.P + self.process_noise

    def _update_scalar(self, measurement: float, R: float) -> float:
        """
        Incorporate one scalar measurement.

        Args:
            measurement: Observed distance (m).
            R: Measurement noise variance.

        Returns:
            Innovation (measurement - prior estimate).
        """
        innovation = measurement - self.x
        K = self.P / (self.P + R)
        self.x = self.x + K * innovation
        self.P = (1.0 - K) * self.P
        return innovation

    def update(
        self,
        radar_m: Optional[float] = None,
        ultrasonic_m: Optional[float] = None,
    ) -> KalmanFusionResult:
        """
        Run predict + sequential updates from available sensors.

        Args:
            radar_m: Radar distance reading (None if failed).
            ultrasonic_m: Ultrasonic distance reading (None if failed).

        Returns:
            KalmanFusionResult with fused distance and confidence.
        """
        self._predict()
        innovations = []
        innov_r = None
        innov_u = None

        if radar_m is not None:
            innov_r = self._update_scalar(radar_m, self.measurement_noise_radar)
            innovations.append(abs(innov_r))

        if ultrasonic_m is not None:
            innov_u = self._update_scalar(
                ultrasonic_m, self.measurement_noise_ultrasonic
            )
            innovations.append(abs(innov_u))

        self._last_innovations = innovations
        confidence = self._compute_confidence(
            radar_m is not None,
            ultrasonic_m is not None,
            innovations,
        )

        return KalmanFusionResult(
            fused_distance_m=float(self.x),
            confidence=confidence,
            innovation_radar=innov_r,
            innovation_ultrasonic=innov_u,
        )

    def _compute_confidence(
        self,
        has_radar: bool,
        has_ultrasonic: bool,
        innovations: list,
    ) -> float:
        """
        Map sensor availability and innovation magnitude to [0, 1] confidence.

        Args:
            has_radar: Whether radar contributed this cycle.
            has_ultrasonic: Whether ultrasonic contributed.
            innovations: Absolute innovation values.

        Returns:
            Confidence score in [FUSION_CONFIDENCE_MIN, FUSION_CONFIDENCE_MAX].
        """
        if not has_radar and not has_ultrasonic:
            return FUSION_CONFIDENCE_MIN

        sensor_factor = 0.45 * float(has_radar) + 0.55 * float(has_ultrasonic)
        if innovations:
            mean_innov = float(np.mean(innovations))
            agreement = max(0.0, 1.0 - mean_innov / 3.0)
        else:
            agreement = 0.5

        raw = 0.4 * sensor_factor + 0.6 * agreement
        return float(
            np.clip(raw, FUSION_CONFIDENCE_MIN, FUSION_CONFIDENCE_MAX)
        )


def compare_raw_vs_fused(
    true_distance_m: float,
    radar_m: Optional[float],
    ultrasonic_m: Optional[float],
    fused_m: float,
) -> dict:
    """
    Compute per-source error vs ground truth for validation.

    Args:
        true_distance_m: Simulated ground truth.
        radar_m: Raw radar (may be None).
        ultrasonic_m: Raw ultrasonic (may be None).
        fused_m: Kalman fused estimate.

    Returns:
        Dict with MAE components for logging/reporting.
    """
    errors = {"fused": abs(fused_m - true_distance_m)}
    if radar_m is not None:
        errors["radar"] = abs(radar_m - true_distance_m)
    if ultrasonic_m is not None:
        errors["ultrasonic"] = abs(ultrasonic_m - true_distance_m)
    raw_vals = [errors.get("radar"), errors.get("ultrasonic")]
    raw_vals = [v for v in raw_vals if v is not None]
    if raw_vals:
        raw_best = min(raw_vals)
        errors["fused_improvement"] = raw_best - errors["fused"]
    return errors
