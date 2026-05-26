"""
Automated ADAS validation: scenarios, metrics, CSV/PDF reporting.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    FCW_TTC_THRESHOLD_S,
    LDW_LANE_OFFSET_THRESHOLD_M,
    SCENARIOS,
    VALIDATION_DETECTION_ACCURACY_MIN,
    VALIDATION_FP_RATE_MAX,
    VALIDATION_REPORT_CSV,
    VALIDATION_REPORT_PDF,
    VALIDATION_TEST_RUNS,
)
from database import init_database, log_alert, log_sensor_event
from kalman_filter import DistanceKalmanFilter, compare_raw_vs_fused
from safety_logic import SafetyLogicEngine
from sensor_simulator import SensorSimulator


@dataclass
class ScenarioResult:
    """Outcome of one validation scenario run."""

    scenario: str
    run_id: int
    passed: bool
    false_positive_rate: float
    detection_accuracy: float
    fusion_mae_m: float
    raw_mae_m: float
    alerts_fcw: int
    alerts_ldw: int
    alerts_bsd: int
    alerts_eba: int
    expected_fcw: bool
    expected_ldw: bool
    notes: str = ""


@dataclass
class ValidationReport:
    """Aggregate validation report."""

    results: List[ScenarioResult] = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def overall_pass(self) -> bool:
        """True if all scenario runs passed thresholds."""
        return all(r.passed for r in self.results)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to pandas DataFrame."""
        rows = [
            {
                "scenario": r.scenario,
                "run_id": r.run_id,
                "passed": r.passed,
                "false_positive_rate": round(r.false_positive_rate, 4),
                "detection_accuracy": round(r.detection_accuracy, 4),
                "fusion_mae_m": round(r.fusion_mae_m, 4),
                "raw_mae_m": round(r.raw_mae_m, 4),
                "alerts_fcw": r.alerts_fcw,
                "alerts_ldw": r.alerts_ldw,
                "alerts_bsd": r.alerts_bsd,
                "alerts_eba": r.alerts_eba,
                "expected_fcw": r.expected_fcw,
                "expected_ldw": r.expected_ldw,
                "notes": r.notes,
            }
            for r in self.results
        ]
        return pd.DataFrame(rows)


def run_scenario_validation(
    scenario: str,
    run_id: int = 1,
    seed: Optional[int] = None,
    session_id: Optional[str] = None,
    log_to_db: bool = False,
) -> ScenarioResult:
    """
    Execute one scenario and compute validation metrics.

    Args:
        scenario: highway | city | parking.
        run_id: Run index for multi-run tests.
        seed: RNG seed.
        session_id: Optional DB session for logging.
        log_to_db: Whether to persist samples.

    Returns:
        ScenarioResult with pass/fail and metrics.
    """
    cfg = SCENARIOS[scenario]
    sim = SensorSimulator(scenario=scenario, seed=seed or (run_id * 1000 + hash(scenario) % 1000))
    kf = DistanceKalmanFilter()
    safety = SafetyLogicEngine()
    kf.reset(cfg["base_distance_m"])

    fusion_errors: List[float] = []
    raw_errors: List[float] = []
    tp, fp, fn, tn = 0, 0, 0, 0

    alert_counts = {"FCW": 0, "LDW": 0, "BSD": 0, "EBA": 0}

    for reading in sim.stream():
        fusion = kf.update(
            reading.radar_distance_m,
            reading.ultrasonic_distance_m,
        )
        errs = compare_raw_vs_fused(
            reading.true_distance_m,
            reading.radar_distance_m,
            reading.ultrasonic_distance_m,
            fusion.fused_distance_m,
        )
        fusion_errors.append(errs["fused"])
        raw_candidates = [errs.get("radar"), errs.get("ultrasonic")]
        raw_candidates = [e for e in raw_candidates if e is not None]
        if raw_candidates:
            raw_errors.append(min(raw_candidates))

        alerts = safety.evaluate(
            reading, fusion.fused_distance_m, fusion.confidence
        )
        for a in alerts:
            alert_counts[a.alert_type] = alert_counts.get(a.alert_type, 0) + 1
            if log_to_db and session_id:
                log_alert(session_id, a.alert_type, a.message, a.severity, a.extra)

        # Metrics use scenario-relevant safety alerts (ignore BSD)
        if cfg["expect_fcw"] and not cfg["expect_ldw"]:
            monitor_types = {"FCW", "EBA"}
        elif cfg["expect_ldw"] and not cfg["expect_fcw"]:
            monitor_types = {"LDW"}
        else:
            monitor_types = {"FCW", "LDW", "EBA"}

        safety_alerts = {a.alert_type for a in alerts} & monitor_types
        danger = False
        if cfg["expect_fcw"]:
            speed_ms = max(reading.speed_kmh / 3.6, 0.1)
            ttc = fusion.fused_distance_m / speed_ms
            danger = ttc < FCW_TTC_THRESHOLD_S
        if cfg["expect_ldw"]:
            danger = danger or abs(reading.lane_offset_m) > LDW_LANE_OFFSET_THRESHOLD_M

        alerted = bool(safety_alerts)
        if not (cfg["expect_fcw"] or cfg["expect_ldw"]):
            # Highway: any FCW/LDW/EBA counts as false positive
            alerted = bool({a.alert_type for a in alerts} & {"FCW", "LDW", "EBA"})

        if danger and alerted:
            tp += 1
        elif danger and not alerted:
            fn += 1
        elif not danger and alerted:
            fp += 1
        else:
            tn += 1

        if log_to_db and session_id:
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

    total_pred = tp + fp + fn
    detection_accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    fp_rate = fp / max(1, fp + tn)

    fusion_mae = float(np.mean(fusion_errors)) if fusion_errors else 0.0
    raw_mae = float(np.mean(raw_errors)) if raw_errors else fusion_mae

    fcw_ok = (alert_counts["FCW"] > 0) == cfg["expect_fcw"] or (
        not cfg["expect_fcw"] and alert_counts["FCW"] <= 5
    )
    ldw_ok = (alert_counts["LDW"] > 0) == cfg["expect_ldw"] or (
        not cfg["expect_ldw"] and alert_counts["LDW"] <= 5
    )

    fusion_ok = fusion_mae <= max(raw_mae * 1.1, raw_mae + 0.05)
    passed = (
        fp_rate <= VALIDATION_FP_RATE_MAX
        and detection_accuracy >= VALIDATION_DETECTION_ACCURACY_MIN
        and fusion_ok
        and fcw_ok
        and ldw_ok
    )

    notes = []
    if fp_rate > VALIDATION_FP_RATE_MAX:
        notes.append(f"FP rate {fp_rate:.2%} exceeds max")
    if detection_accuracy < VALIDATION_DETECTION_ACCURACY_MIN:
        notes.append(f"Accuracy {detection_accuracy:.2%} below min")

    return ScenarioResult(
        scenario=scenario,
        run_id=run_id,
        passed=passed,
        false_positive_rate=fp_rate,
        detection_accuracy=detection_accuracy,
        fusion_mae_m=fusion_mae,
        raw_mae_m=raw_mae,
        alerts_fcw=alert_counts["FCW"],
        alerts_ldw=alert_counts["LDW"],
        alerts_bsd=alert_counts["BSD"],
        alerts_eba=alert_counts["EBA"],
        expected_fcw=cfg["expect_fcw"],
        expected_ldw=cfg["expect_ldw"],
        notes="; ".join(notes) if notes else "OK",
    )


def run_full_validation(
    runs_per_scenario: int = VALIDATION_TEST_RUNS,
) -> ValidationReport:
    """
    Run all three scenarios with multiple runs each.

    Args:
        runs_per_scenario: Number of repeated runs per scenario.

    Returns:
        ValidationReport with all ScenarioResult entries.
    """
    init_database()
    report = ValidationReport()
    for scenario in SCENARIOS:
        for run_id in range(1, runs_per_scenario + 1):
            result = run_scenario_validation(scenario, run_id=run_id)
            report.results.append(result)
    return report


def export_csv(report: ValidationReport, path: Optional[Path] = None) -> Path:
    """
    Write validation_report.csv.

    Args:
        report: ValidationReport instance.
        path: Output path (default from config).

    Returns:
        Path to written CSV file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = path or VALIDATION_REPORT_CSV
    df = report.to_dataframe()
    summary = pd.DataFrame(
        [
            {
                "metric": "overall_pass",
                "value": report.overall_pass,
            },
            {
                "metric": "mean_false_positive_rate",
                "value": df["false_positive_rate"].mean(),
            },
            {
                "metric": "mean_detection_accuracy",
                "value": df["detection_accuracy"].mean(),
            },
            {
                "metric": "generated_at",
                "value": report.generated_at,
            },
        ]
    )
    df.to_csv(out, index=False)
    summary_path = out.with_name("validation_summary.csv")
    summary.to_csv(summary_path, index=False)
    return out


def export_pdf(report: ValidationReport, path: Optional[Path] = None) -> Path:
    """
    Generate PDF test report with tables and metric charts.

    Args:
        report: ValidationReport instance.
        path: Output PDF path.

    Returns:
        Path to written PDF.
    """
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = path or VALIDATION_REPORT_PDF
    df = report.to_dataframe()

    with PdfPages(out) as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        title = "Vehicle Safety Validation & ADAS Monitoring System"
        ax.text(0.5, 0.95, title, ha="center", fontsize=14, fontweight="bold")
        ax.text(
            0.5,
            0.90,
            f"Generated: {report.generated_at}",
            ha="center",
            fontsize=10,
        )
        status = "PASS" if report.overall_pass else "FAIL"
        ax.text(
            0.5,
            0.85,
            f"Overall: {status}",
            ha="center",
            fontsize=12,
            color="green" if report.overall_pass else "red",
        )
        table_data = [list(df.columns)] + df.astype(str).values.tolist()
        table = ax.table(
            cellText=table_data,
            loc="center",
            cellLoc="center",
            bbox=[0.05, 0.15, 0.9, 0.65],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        pdf.savefig(fig)
        plt.close()

        fig2, axes = plt.subplots(1, 2, figsize=(11, 5))
        for scenario, grp in df.groupby("scenario"):
            axes[0].bar(
                f"{scenario}",
                grp["detection_accuracy"].mean(),
                label=scenario,
            )
        axes[0].axhline(
            VALIDATION_DETECTION_ACCURACY_MIN,
            color="r",
            linestyle="--",
            label="min accuracy",
        )
        axes[0].set_title("Mean Detection Accuracy by Scenario")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()

        for scenario, grp in df.groupby("scenario"):
            axes[1].bar(
                f"{scenario}",
                grp["false_positive_rate"].mean(),
            )
        axes[1].axhline(
            VALIDATION_FP_RATE_MAX,
            color="r",
            linestyle="--",
            label="max FP rate",
        )
        axes[1].set_title("Mean False Positive Rate by Scenario")
        axes[1].set_ylabel("FP Rate")
        axes[1].legend()
        plt.tight_layout()
        pdf.savefig(fig2)
        plt.close()

    return out


def run_and_export() -> Dict[str, Any]:
    """
    Run full validation suite and export CSV + PDF.

    Returns:
        Dict with paths and overall_pass flag.
    """
    report = run_full_validation()
    csv_path = export_csv(report)
    pdf_path = export_pdf(report)
    return {
        "overall_pass": report.overall_pass,
        "csv_path": str(csv_path),
        "pdf_path": str(pdf_path),
        "report": report,
    }
