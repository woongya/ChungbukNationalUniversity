# ETTDataset RNN/LSTM/GRU Forecasting Result Summary

## 1. Dataset and Problem

- Dataset: `ETTh1.csv`
- Period: 2016-07 to 2018-07
- Sampling interval: 1 hour
- Input X: `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT`
- Target Y: next 1-hour `OT` oil temperature
- Input length: previous 24 hours
- Split: chronological 70% train, 10% validation, 20% test

## 2. Model Comparison

Common setting: `hidden_size=64`, `num_layers=1`, `learning_rate=0.001`, `batch_size=64`, `epochs=5`.

| Model | MAE | MSE | RMSE | R2 |
|---|---:|---:|---:|---:|
| RNN | 2.0558 | 5.7236 | 2.3924 | 0.5180 |
| LSTM | 4.6525 | 26.1403 | 5.1128 | -1.2014 |
| GRU | 2.2474 | 6.3732 | 2.5245 | 0.4633 |

Result: RNN showed the best performance among the three base models in this 5-epoch experiment.

## 3. Ablation Test

Changed variable: GRU `hidden_size` only.

| Experiment | Hidden Size | MAE | MSE | RMSE | R2 |
|---|---:|---:|---:|---:|---:|
| GRU_hidden_32 | 32 | 3.9401 | 20.1327 | 4.4870 | -0.6955 |
| GRU_hidden_64 | 64 | 2.5424 | 8.1966 | 2.8630 | 0.3097 |
| GRU_hidden_128 | 128 | 1.3057 | 2.6274 | 1.6209 | 0.7787 |

Result: increasing hidden size improved GRU performance in this experiment. `hidden_size=128` achieved the best overall test RMSE.

## 4. Conclusion

The best model was `GRU_hidden_128` with RMSE 1.6209 and R2 0.7787. This suggests that larger hidden representation helped capture the temporal pattern of oil temperature in `ETTh1`. The base RNN also performed competitively, but the GRU ablation showed that model capacity has a clear impact on performance.

Figures for the report:

- `outputs/rmse_comparison.png`
- `outputs/best_prediction.png`
