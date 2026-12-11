# ETTDataset Time-Series Forecasting Homework

## 1. Dataset Selection

- Selected dataset: `ETTh1.csv`
- Sampling interval: 1 hour
- Input variables X: `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT`
- Target variable Y: next-step `OT` oil temperature
- Forecasting problem: use the previous 24 hours to predict the next 1 hour oil temperature
- Split method: chronological train/validation/test = 70%/10%/20%

## 2. Model Comparison

The script implements three recurrent neural network models under the same conditions.

- RNN
- LSTM
- GRU

Default hyperparameters:

- `input_length`: 24
- `hidden_size`: 64
- `num_layers`: 1
- `dropout`: 0.0
- `learning_rate`: 0.001
- `epochs`: 10
- `batch_size`: 64

## 3. Ablation Test

The ablation test changes one condition only: GRU `hidden_size`.

- `hidden_size=32`
- `hidden_size=64`
- `hidden_size=128`

This checks how model capacity affects forecasting performance.

## 4. Evaluation

The script evaluates the test set with these metrics.

- MAE
- MSE
- RMSE
- R2

Saved outputs:

- `outputs/metrics.csv`: all experiment metrics
- `outputs/rmse_comparison.png`: RMSE bar chart
- `outputs/best_prediction.png`: actual vs predicted plot for the best model

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a quick test:

```bash
python src/ett_rnn_experiment.py --epochs 1 --max-train-windows 1000
```

Run the normal experiment:

```bash
python src/ett_rnn_experiment.py
```

`02_01_RNN_LSTM_GRU.py` saves the best validation model for RNN, LSTM, and GRU as `.pt` files. On the next run, it loads those files by default and generates evaluation results and graphs without training again. To force retraining, use:

```bash
python src/02_01_RNN_LSTM_GRU.py --no-use-saved-model
```

If training is slow, reduce the number of training windows:

```bash
python src/ett_rnn_experiment.py --epochs 5 --max-train-windows 3000
```

## Report Summary Template

Use this structure for the final report or presentation.

1. Dataset and problem definition
2. Model architecture and common experimental setup
3. RNN/LSTM/GRU performance comparison table from `outputs/metrics.csv`
4. Hidden size ablation result table from `outputs/metrics.csv`
5. Interpretation of `rmse_comparison.png` and `best_prediction.png`
6. Conclusion: choose the model with the lowest RMSE and discuss accuracy/stability tradeoffs
