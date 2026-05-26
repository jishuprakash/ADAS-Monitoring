"""
ADAS safety logic: FCW, LDW, blind spot, emergency brake logging.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import (
    BLIND_SPOT_ANGLE_DEG,
    EMERGENCY_BRAKE_DISTANCE_M,
    EMERGENCY_BRAKE_SPEED_THRESHOLD_KMH,
    FCW_MIN_SPEED_KMH,
    FCW_TTC_THRESHOLD_S,
    LDW_LANE_OFFSET_THRESHOLD_M,
    LDW_MIN_SPEED_KMH,
    OBJECT_DETECTION_CONFIDENCE_THRESHOLD,
)
from sensor_simulator import SensorReading


@dataclass
class AlertEvent:
    """Structured ADAS alert."""

    alert_type: str
    message: str
    severity: str
    timestamp: str
    extra: Dict[str, Any] = field(default_factory=dict)


class SafetyLogicEngine:
    """
    Evaluates fused sensor state and emits ADAS alerts per cycle.
    """

    def __init__(self) -> None:
        """Initialize alert history buffer."""
        self.active_alerts: List[AlertEvent] = []
        self._alert_history: List[AlertEvent] = []

    def evaluate(
        self,
        reading: SensorReading,
        fused_distance_m: float,
        fusion_confidence: float,
    ) -> List[AlertEvent]:
        """
        Run all safety checks for one timestep.

        Args:
            reading: Raw/simulated sensor reading.
            fused_distance_m: Kalman-fused forward distance.
            fusion_confidence: Fusion quality score [0, 1].

        Returns:
            List of new AlertEvent instances (may be empty).
        """
        new_alerts: List[AlertEvent] = []
        ts = reading.timestamp

        fcw = self._check_fcw(reading, fused_distance_m, fusion_confidence, ts)
        if fcw:
            new_alerts.append(fcw)

        ldw = self._check_ldw(reading, ts)
        if ldw:
            new_alerts.append(ldw)

        bsd = self._check_blind_spot(reading, ts)
        if bsd:
            new_alerts.append(bsd)

        eba = self._check_emergency_brake(reading, fused_distance_m, ts)
        if eba:
            new_alerts.append(eba)

        self.active_alerts = new_alerts
        self._alert_history.extend(new_alerts)
        return new_alerts

    def _check_fcw(
        self,
        reading: SensorReading,
        fused_distance_m: float,
        confidence: float,
        ts: str,
    ) -> Optional[AlertEvent]:
        """
        Forward Collision Warning when TTC below threshold.

        Args:
            reading: Current sensor reading.
            fused_distance_m: Fused distance estimate.
            confidence: Fusion confidence.
            ts: ISO timestamp.

        Returns:
            AlertEvent if FCW triggered, else None.
        """
        if reading.speed_kmh < FCW_MIN_SPEED_KMH:
            return None
        if confidence < OBJECT_DETECTION_CONFIDENCE_THRESHOLD * 0.5:
            return None

        speed_ms = max(reading.speed_kmh / 3.6, 0.1)
        ttc = fused_distance_m / speed_ms

        if ttc < FCW_TTC_THRESHOLD_S:
            return AlertEvent(
                alert_type="FCW",
                message=(
                    f"Forward collision warning: TTC={ttc:.2f}s "
                    f"distance={fused_distance_m:.1f}m"
                ),
                severity="critical",
                timestamp=ts,
                extra={
                    "ttc_s": ttc,
                    "distance_m": fused_distance_m,
                    "speed_kmh": reading.speed_kmh,
                    "timestamp": ts,
                },
            )
        return None

    def _check_ldw(self, reading: SensorReading, ts: str) -> Optional[AlertEvent]:
        """
        Lane Departure Warning when lateral offset exceeds threshold.

        Args:
            reading: Current sensor reading.
            ts: ISO timestamp.

        Returns:
            AlertEvent if LDW triggered, else None.
        """
        if reading.scenario != "parking" and reading.speed_kmh < LDW_MIN_SPEED_KMH:
            return None

        offset = abs(reading.lane_offset_m)
        if offset > LDW_LANE_OFFSET_THRESHOLD_M:
            return AlertEvent(
                alert_type="LDW",
                message=(
                    f"Lane departure: offset={reading.lane_offset_m:.2f}m "
                    f"(threshold={LDW_LANE_OFFSET_THRESHOLD_M}m)"
                ),
                severity="warning",
                timestamp=ts,
                extra={
                    "lane_offset_m": reading.lane_offset_m,
                    "speed_kmh": reading.speed_kmh,
                    "timestamp": ts,
                },
            )
        return None

    def _check_blind_spot(
        self, reading: SensorReading, ts: str
    ) -> Optional[AlertEvent]:
        """
        Blind spot detection for rear 120° zone.

        Args:
            reading: Current sensor reading.
            ts: ISO timestamp.

        Returns:
            AlertEvent if object in blind zone, else None.
        """
        if reading.blind_spot_object:
            return AlertEvent(
                alert_type="BSD",
                message=(
                    f"Blind spot object at {reading.rear_object_angle_deg:.0f}°"
                ),
                severity="warning",
                timestamp=ts,
                extra={
                    "speed_kmh": reading.speed_kmh,
                    "timestamp": ts,
                },
            )
        return None

    def _check_emergency_brake(
        self,
        reading: SensorReading,
        fused_distance_m: float,
        ts: str,
    ) -> Optional[AlertEvent]:
        """
        Log emergency brake recommendation when speed/distance unsafe.

        Args:
            reading: Current sensor reading.
            fused_distance_m: Fused forward distance.
            ts: ISO timestamp.

        Returns:
            AlertEvent for EBA trigger, else None.
        """
        if (
            reading.speed_kmh > EMERGENCY_BRAKE_SPEED_THRESHOLD_KMH
            and fused_distance_m < EMERGENCY_BRAKE_DISTANCE_M
        ):
            return AlertEvent(
                alert_type="EBA",
                message=(
                    f"Emergency brake trigger: speed={reading.speed_kmh:.0f} km/h "
                    f"distance={fused_distance_m:.1f}m"
                ),
                severity="critical",
                timestamp=ts,
                extra={
                    "speed_kmh": reading.speed_kmh,
                    "distance_m": fused_distance_m,
                    "timestamp": ts,
                },
            )
        return None

    @property
    def alert_history(self) -> List[AlertEvent]:
        """Return cumulative alerts for session."""
        return list(self._alert_history)

    def clear_history(self) -> None:
        """Reset alert buffers for new session."""
        self.active_alerts = []
        self._alert_history = []
