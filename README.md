# Vehicle Safety Validation & ADAS Monitoring System

Python-based **Advanced Driver Assistance System (ADAS)** prototype for sensor fusion, safety logic validation, real-time monitoring, and automated test reporting. Designed to mirror workflows used when validating ADAS software on electronic control units (ECUs) before hardware-in-the-loop (HIL) and vehicle testing.

## Project overview

This system simulates multi-sensor inputs (radar, ultrasonic, camera lane detection), fuses distance estimates with a **Kalman filter**, evaluates **FCW / LDW / blind spot / emergency brake** rules, logs everything to **SQLite**, and presents a **Streamlit** live dashboard. A validation harness runs three driving scenarios multiple times and exports **CSV** and **PDF** reports with false-positive rate and detection accuracy metrics.

### Mapping to real ADAS ECU validation workflows

| Real-world ECU step | This project |
|---------------------|--------------|
| Sensor-in-the-loop / replay of CAN traces | `sensor_simulator.py` generates time-synced radar, ultrasonic, camera-like signals with configurable dropout |
| Sensor fusion (radar + USS ranging) | `kalman_filter.py` fuses noisy measurements; confidence score logged per cycle |
| Functional safety monitors (FCW, LDW, AEB preconditions) | `safety_logic.py` implements threshold-based alerts aligned with `config.py` |
| Data recording (UDS / diagnostic logs) | `database.py` stores session-scoped events and alerts with timestamps |
| Test automation (scenario matrices) | `validation.py` runs highway / city / parking scenarios with pass/fail criteria |
| Validation report for sign-off | `validation_report.csv`, `validation_report.pdf`, `validation_summary.csv` |
| HMI / engineering dashboard | `dashboard.py` Streamlit UI for live plots and alert panel |

## Folder structure

```
adas_project/
├── config.py              # All thresholds and scenario definitions
├── main.py                # CLI: simulate, validate, dashboard
├── sensor_simulator.py    # Radar, ultrasonic, camera, blind-spot simulation
├── kalman_filter.py       # 1D Kalman fusion + confidence
├── safety_logic.py        # FCW, LDW, BSD, emergency brake
├── dashboard.py           # Streamlit real-time dashboard
├── validation.py          # Automated tests + CSV/PDF export
├── database.py            # SQLite logging
├── requirements.txt
├── README.md
└── data/                  # Created at runtime (DB, reports)
    ├── adas_events.db
    ├── validation_report.csv
    └── validation_report.pdf
```

## Technologies used

- **Python 3.10+** (3.9+ compatible)
- **NumPy / Pandas** — signal processing and reporting
- **Matplotlib** — PDF validation charts
- **Plotly** — interactive dashboard charts
- **Streamlit** — web GUI
- **SQLite** — event and alert persistence

## Installation

```bash
cd adas_project
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## How to run

### 1. Automated validation (recommended first step)

Runs 3 scenarios × 3 runs each, writes reports under `data/`:

```bash
python main.py validate
```

Exit code `0` = all checks passed; `1` = one or more failures.

Outputs:

- `data/validation_report.csv` — per-run metrics (pass/fail, FP rate, accuracy, MAE)
- `data/validation_summary.csv` — aggregate pass flag and means
- `data/validation_report.pdf` — tabular summary + accuracy / FP charts

### 2. Headless simulation with DB logging

```bash
python main.py simulate --scenario city
python main.py simulate --scenario parking --duration 15
```

### 3. Real-time Streamlit dashboard

```bash
streamlit run dashboard.py
```

Or:

```bash
python main.py dashboard
```

**Dashboard usage:**

1. Select scenario: **highway**, **city**, or **parking**
2. Adjust **sensor failure rate** (0–15%)
3. Click **Start** — live plots update for distance (raw vs fused), fusion confidence, lane offset, speed gauge
4. **Active alerts** panel shows FCW, LDW, BSD, EBA with timestamps
5. **Run validation suite** from the sidebar exports CSV/PDF without leaving the UI

## Sample output (what you should see)

### CLI validation

```
Validation: PASS
CSV: .../data/validation_report.csv
PDF: .../data/validation_report.pdf
```

### Dashboard (described)

- **Top metrics:** scenario name, LIVE/STOPPED, session ID prefix, sample count
- **Speed gauge:** 0–160 km/h with color bands (green / amber / red zones)
- **Distance chart:** ground truth (dotted), radar, ultrasonic, thick **fused Kalman** line — fused track should be smoother than raw sensors
- **Fusion confidence:** 0–1 area chart; drops when sensors fail or disagree
- **Lane offset:** sinusoidal/drift pattern; spikes trigger LDW in parking scenario
- **Alerts table:** rows like `FCW | critical | Forward collision warning: TTC=1.8s`

### CSV report columns

`scenario`, `run_id`, `passed`, `false_positive_rate`, `detection_accuracy`, `fusion_mae_m`, `raw_mae_m`, alert counts, `expected_fcw`, `expected_ldw`, `notes`

## Configuration

Edit `config.py` to tune:

- `FCW_TTC_THRESHOLD_S` (default 2.5 s)
- `LDW_LANE_OFFSET_THRESHOLD_M`
- `EMERGENCY_BRAKE_SPEED_THRESHOLD_KMH`
- Kalman noise parameters
- Validation pass thresholds (`VALIDATION_FP_RATE_MAX`, `VALIDATION_DETECTION_ACCURACY_MIN`)

## Module reference

| Module | Responsibility |
|--------|----------------|
| `sensor_simulator.py` | Noisy radar/USS/lane/BSM data; scenario-specific events (cut-in, close follow, lane drift) |
| `kalman_filter.py` | Predict/update fusion; innovation-based confidence |
| `safety_logic.py` | ADAS alert engine |
| `database.py` | Sessions, sensor_events, alerts tables |
| `validation.py` | Metrics, CSV/PDF export |
| `dashboard.py` | Streamlit UI |

## License

Educational / demonstration project for ADAS validation concepts.
