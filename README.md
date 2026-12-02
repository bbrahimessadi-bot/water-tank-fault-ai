# Smart Water Tank Monitoring & Fault Detection (Embedded AI)

A lightweight machine learning pipeline for classifying operating and fault states in a **Water Tank & Pump System** (`Normal`, `Dry_Run`, `Sensor_Fault`, `Leakage_Overflow`), while evaluating **error rate**, **model memory footprint (`KB`)**, and **per-sample inference latency (`µs/sample`)** for embedded deployment.

## Dataset & System Features
- **Total Samples:** 240 (60 samples per class across 4 states).
- **Features:** `level_pct`, `pump_on`, `flow_lpm`, `current_a`, `low_sensor`, `high_sensor`.
- **Target (`fault_label`):** `Normal`, `Dry_Run`, `Sensor_Fault`, `Leakage_Overflow`.

## Model Comparison & Embedded Metrics
| Algorithm | Accuracy | Error Rate | Balanced Acc | Macro F1 | 5-Fold CV Acc | Size (KB) | Latency (us/sample) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (depth=3) | 1.0 | 0.0 | 1.0 | 1.0 | 1.0 | 2.00 | 3.3 |
| KNN (k=3) | 1.0 | 0.0 | 1.0 | 1.0 | 1.0 | 13.81 | 41.9 |

## Sample Inference Test
Input: `level=6%`, `pump_on=1`, `flow=0.5 L/min`, `current=2.0 A`
- **Decision Tree (depth=3):** `Dry_Run`
- **KNN (k=3):** `Dry_Run`

## Repository Structure
- `main_project.py`: Dataset generation, model training, error/memory/latency evaluation, visualization, and sample prediction.
- `requirements.txt`: Required Python dependencies.
- `outputs/`: Generated CSV files (`water_tank_data.csv`, `model_comparison.csv`) and figures (`1_confusion_matrices.png`, `2_decision_tree_rules.png`).

## How to Run
```bash
pip install -r requirements.txt
python main_project.py