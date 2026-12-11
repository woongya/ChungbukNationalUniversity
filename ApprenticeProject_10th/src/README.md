# SKAB Anomaly Detection

This workflow fulfills the core project comparison with two different unsupervised approaches:

- PCA reconstruction error: detects observations that cannot be reconstructed from normal sensor relationships.
- Isolation Forest: isolates rare multivariate sensor observations using random partitions.

The models train only on `data/anomaly-free/anomaly-free.csv`. The 34 labeled fault experiments are used only for final evaluation. The alert threshold is the 99.5th percentile of a held-out normal calibration period.

## Run

From the project root:

```powershell
python src/skab_anomaly_detection.py
```

Generated files are written to `outputs/`:

- `data_summary.csv` and `normal_sensor_statistics.csv`: EDA tables
- `normal_sensor_distributions.png`: normal-operation sensor distributions
- `model_metrics.csv`: Precision, Recall, F1, ROC-AUC, PR-AUC, and alert rate
- `anomaly_scores.csv`: per-timestamp score for reproducibility
- `example_anomaly_scores.png`: score and threshold visualization

For the report, explain that point-wise `anomaly` is used as the primary target. `changepoint` can be evaluated separately as an extension because it represents collective-event onset rather than every anomalous point.
