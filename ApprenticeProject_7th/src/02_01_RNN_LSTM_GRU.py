import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_DIR / "outputs" / "divided_data_raw"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "02_01_model_comparison"
DEFAULT_AUTO_OUTPUT_NAME = True

# Edit these default arguments when running this file directly from the IDE.
# 1 Day, epochs 40
DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
DEFAULT_TARGET_COLUMN = "OT"
DEFAULT_INPUT_LENGTH = 96   # 15-minute intervals, so 96 corresponds to 24 hours
DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 64
DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 1
DEFAULT_DROPOUT = 0.0
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_MAX_TRAIN_WINDOWS = 8000
DEFAULT_SEED = 42

if True:    # input_length
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_TARGET_COLUMN = "OT"
    # DEFAULT_INPUT_LENGTH = 38       # 0.5 Day 
    # DEFAULT_INPUT_LENGTH = 96       # 1 Day   
    # DEFAULT_INPUT_LENGTH = 672      # 7 Day    
    # DEFAULT_INPUT_LENGTH = 1344     # 14 Day   
    DEFAULT_INPUT_LENGTH = 2880       # 30 Day  
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
    
    # feat_MULL-HULL__in48__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__RNN_test_predictions.csv
    # feat_MULL-HULL__in96__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__RNN_test_predictions.csv
    # feat_MULL-HULL__in672__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__RNN_test_predictions.csv
    # feat_MULL-HULL__in1344__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__RNN_test_predictions.csv
    # feat_MULL-HULL__in48__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__LSTM_test_predictions.csv
    # feat_MULL-HULL__in96__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__LSTM_test_predictions.csv
    # feat_MULL-HULL__in672__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__LSTM_test_predictions.csv
    # feat_MULL-HULL__in1344__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__LSTM_test_predictions.csv
    # feat_MULL-HULL__in48__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__GRU_test_predictions.csv
    # feat_MULL-HULL__in96__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__GRU_test_predictions.csv
    # feat_MULL-HULL__in672__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__GRU_test_predictions.csv
    # feat_MULL-HULL__in1344__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__GRU_test_predictions.csv

if False:  # 1 Day, epochs 40, Feature MULL/HULL, hidden 64, Layer 1
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epochs 40, Feature MULL/HULL, hidden 64, Layer 2
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 2
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epochs 40, Feature MULL/HULL, hidden 64, Layer 3
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 3
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42

if False:  # 1 Day, epochs 40, Feature MULL/HULL, hidden 64
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epochs 40, Feature MULL/HULL, hidden 128
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 128
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epochs 40, Feature MULL/HULL, hidden 256, Layer 1
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 256
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epochs 40, Feature MULL/HULL, hidden 256, Layer 2
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 256
    DEFAULT_NUM_LAYERS = 2
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epochs 40, Feature MULL/HULL, hidden 256, Layer 3
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 256
    DEFAULT_NUM_LAYERS = 3
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42

if False:  # 1 Day, epochs 40, Feature MULL/HULL, seed 10
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 10
if False:  # 1 Day, epochs 40, Feature MULL/HULL, seed 42
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epochs 40, Feature MULL/HULL, seed 60
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 60
if False:  # 1 Day, epochs 40, Feature MULL/HULL, seed 100
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 100

if False:  # 7 Day, epochs 20, Feature MULL/HULL
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 672  # 15-minute intervals, so 672 corresponds to 7 Day
    DEFAULT_EPOCHS = 20
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 7 Day, epochs 40, Feature MULL/HULL
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 672  
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 7 Day, epochs 60, Feature MULL/HULL
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 672  
    DEFAULT_EPOCHS = 60
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 7 Day, epochs 100, Feature MULL/HULL
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 672  
    DEFAULT_EPOCHS = 100
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 30 Day, epochs 20, Feature MULL/HULL
    DEFAULT_FEATURE_COLUMNS = ["MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 2880  # 15-minute intervals, so 96 corresponds to 30 Day
    DEFAULT_EPOCHS = 20
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epchs 40, Feature OT/MULL/HULL
    DEFAULT_FEATURE_COLUMNS = ["OT", "MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 7 Day, epchs 40, Feature OT/MULL/HULL
    DEFAULT_FEATURE_COLUMNS = ["OT", "MULL", "HULL"]
    DEFAULT_INPUT_LENGTH = 672
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 1 Day, epchs 40, Feature OT
    DEFAULT_FEATURE_COLUMNS = ["OT",]
    DEFAULT_INPUT_LENGTH = 96
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42
if False:  # 7 Day, epchs 40, Feature OT
    DEFAULT_FEATURE_COLUMNS = ["OT",]
    DEFAULT_INPUT_LENGTH = 672
    DEFAULT_EPOCHS = 40
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_HIDDEN_SIZE = 64
    DEFAULT_NUM_LAYERS = 1
    DEFAULT_DROPOUT = 0.0
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_MAX_TRAIN_WINDOWS = 8000
    DEFAULT_SEED = 42


class ETTWindowDataset(Dataset):
    def __init__(self, x, y, dates, input_length):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.dates = pd.Series(dates).reset_index(drop=True)
        self.input_length = input_length

    def __len__(self):
        return len(self.x) - self.input_length

    def __getitem__(self, index):
        end = index + self.input_length
        return self.x[index:end], self.y[end]

    def target_dates(self):
        return self.dates.iloc[self.input_length:].reset_index(drop=True)


class RecurrentRegressor(nn.Module):
    def __init__(self, model_type, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        recurrent_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[model_type]
        self.recurrent = recurrent_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.recurrent(x)
        out = self.dropout(out[:, -1, :])
        return self.output(out).squeeze(-1)


def parse_args():
    parser = argparse.ArgumentParser(description="Compare RNN, LSTM, and GRU on ETTm2.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Directory containing divided CSV files.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    parser.add_argument(
        "--auto-output-name",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_AUTO_OUTPUT_NAME,
        help="Append experiment settings to output file names.",
    )
    parser.add_argument(
        "--features",
        default=",".join(DEFAULT_FEATURE_COLUMNS),
        help="Comma-separated input columns.",
    )
    parser.add_argument("--target", default=DEFAULT_TARGET_COLUMN, help="Target column.")
    parser.add_argument("--input-length", type=int, default=DEFAULT_INPUT_LENGTH)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--max-train-windows",
        type=int,
        default=DEFAULT_MAX_TRAIN_WINDOWS,
        help="Limit training windows for quicker experiments. Use 0 for all windows.",
    )
    parser.add_argument(
        "--use-saved-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load a saved best model when it exists. Use --no-use-saved-model to train again.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def parse_columns(text):
    return [column.strip() for column in text.split(",") if column.strip()]


def safe_name(text):
    return (
        str(text)
        .replace(" ", "")
        .replace(",", "-")
        .replace(".", "p")
        .replace("/", "_")
        .replace("\\", "_")
    )


def make_experiment_name(feature_columns, config):
    feature_name = "-".join(feature_columns)
    lr_name = f"{config['learning_rate']:.0e}".replace("-", "m").replace("+", "")
    return (
        f"feat_{safe_name(feature_name)}"
        f"__in{config['input_length']}"
        f"__lr{lr_name}"
        f"__hs{config['hidden_size']}"
        f"__layers{config['num_layers']}"
        f"__drop{safe_name(config['dropout'])}"
        f"__ep{config['epochs']}"
        f"__max{config['max_train_windows']}"
        f"__seed{config['seed']}"
    )


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_split(data_dir, split_name):
    path = Path(data_dir) / f"ETTm2_{split_name}.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def validate_columns(df_list, feature_columns, target_column):
    required = ["date"] + feature_columns + [target_column]
    for split_name, df in df_list.items():
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f"{split_name} data is missing columns: {missing}")


def make_scaled_datasets(train_df, valid_df, test_df, feature_columns, target_column, input_length):
    x_scaler = StandardScaler().fit(train_df[feature_columns].astype("float32").values)
    y_scaler = StandardScaler().fit(train_df[[target_column]].astype("float32").values)

    def build_dataset(df):
        x = x_scaler.transform(df[feature_columns].astype("float32").values)
        y = y_scaler.transform(df[[target_column]].astype("float32").values).reshape(-1)
        return ETTWindowDataset(x, y, df["date"], input_length)

    return build_dataset(train_df), build_dataset(valid_df), build_dataset(test_df), y_scaler


def make_loader(dataset, batch_size, shuffle, max_windows=None):
    if max_windows is not None and max_windows > 0 and len(dataset) > max_windows:
        dataset = Subset(dataset, range(max_windows))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def run_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_count = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(x)
        total_count += len(x)
    return total_loss / total_count


def evaluate(model, loader, criterion, device, y_scaler):
    model.eval()
    total_loss = 0.0
    total_count = 0
    predictions = []
    actuals = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            total_loss += loss.item() * len(x)
            total_count += len(x)
            predictions.append(pred.cpu().numpy())
            actuals.append(y.cpu().numpy())

    pred_scaled = np.concatenate(predictions).reshape(-1, 1)
    y_scaled = np.concatenate(actuals).reshape(-1, 1)
    pred = y_scaler.inverse_transform(pred_scaled).reshape(-1)
    y_true = y_scaler.inverse_transform(y_scaled).reshape(-1)
    mse = mean_squared_error(y_true, pred)
    return {
        "loss": total_loss / total_count,
        "MAE": mean_absolute_error(y_true, pred),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "R2": r2_score(y_true, pred),
        "y_true": y_true,
        "y_pred": pred,
    }


def train_one_model(
    model_type,
    config,
    train_set,
    valid_set,
    test_set,
    y_scaler,
    input_size,
    device,
    model_path,
    use_saved_model,
):
    train_loader = make_loader(
        train_set,
        config["batch_size"],
        shuffle=True,
        max_windows=config["max_train_windows"],
    )
    valid_loader = make_loader(valid_set, config["batch_size"], shuffle=False)
    test_loader = make_loader(test_set, config["batch_size"], shuffle=False)

    model = RecurrentRegressor(
        model_type=model_type,
        input_size=input_size,
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    history = []
    if use_saved_model and model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"{model_type}: loaded saved model from {model_path}")
    else:
        best_state = None
        best_valid_loss = float("inf")
        for epoch in range(1, config["epochs"] + 1):
            train_loss = run_epoch(model, train_loader, criterion, optimizer, device)
            valid_metrics = evaluate(model, valid_loader, criterion, device, y_scaler)
            history.append(
                {
                    "model": model_type,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "valid_loss": valid_metrics["loss"],
                    "valid_RMSE": valid_metrics["RMSE"],
                }
            )
            if valid_metrics["loss"] < best_valid_loss:
                best_valid_loss = valid_metrics["loss"]
                best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
            print(
                f"{model_type} epoch {epoch:02d}/{config['epochs']} "
                f"train_loss={train_loss:.4f} valid_loss={valid_metrics['loss']:.4f} "
                f"valid_RMSE={valid_metrics['RMSE']:.4f}"
            )

        model.load_state_dict(best_state)
        torch.save(model.state_dict(), model_path)
        print(f"{model_type}: saved best model to {model_path}")

    test_metrics = evaluate(model, test_loader, criterion, device, y_scaler)
    return test_metrics, history


def output_file(output_dir, file_prefix, filename):
    return output_dir / f"{file_prefix}__{filename}" if file_prefix else output_dir / filename


def save_metrics(results, output_dir, file_prefix):
    metrics_df = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key not in ["y_true", "y_pred"]}
            for row in results
        ]
    )
    metrics_df.to_csv(output_file(output_dir, file_prefix, "model_metrics.csv"), index=False)
    return metrics_df


def save_history(history_rows, output_dir, file_prefix):
    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(output_file(output_dir, file_prefix, "training_history.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    for model_name, model_history in history_df.groupby("model"):
        ax.plot(model_history["epoch"], model_history["valid_RMSE"], marker="o", label=model_name)
    ax.set_title("Validation RMSE by Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation RMSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_file(output_dir, file_prefix, "validation_rmse_history.png"), dpi=150)
    plt.close(fig)


def save_metric_plot(metrics_df, output_dir, file_prefix):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(metrics_df["model"], metrics_df["RMSE"], color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set_title("RNN / LSTM / GRU Test RMSE Comparison")
    ax.set_ylabel("RMSE")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_file(output_dir, file_prefix, "test_rmse_comparison.png"), dpi=150)
    plt.close(fig)


def save_prediction_plot(results, test_dates, output_dir, file_prefix):
    best = min(results, key=lambda row: row["RMSE"])
    dates = test_dates.iloc[:len(best["y_true"])]
    prediction_df = pd.DataFrame(
        {
            "date": dates,
            "actual": best["y_true"],
            "predicted": best["y_pred"],
        }
    )

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(prediction_df["date"], prediction_df["actual"], label="Actual OT", linewidth=1.2)
    ax.plot(prediction_df["date"], prediction_df["predicted"], label=f"Predicted OT ({best['model']})", linewidth=1.0)
    ax.set_title("Best Model Test Prediction")
    ax.set_xlabel("Date")
    ax.set_ylabel("OT")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_file(output_dir, file_prefix, "best_model_prediction.png"), dpi=150)
    plt.close(fig)

    # Save a same-width prediction graph for each month in the test period.
    for period, monthly_df in prediction_df.groupby(prediction_df["date"].dt.to_period("M")):
        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(monthly_df["date"], monthly_df["actual"], label="Actual OT", linewidth=1.2)
        ax.plot(monthly_df["date"], monthly_df["predicted"], label=f"Predicted OT ({best['model']})", linewidth=1.0)
        ax.set_title(f"Best Model Test Prediction ({period})")
        ax.set_xlabel("Date")
        ax.set_ylabel("OT")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            output_file(output_dir, file_prefix, f"best_model_prediction_m{period.month:02d}.png"),
            dpi=150,
        )
        plt.close(fig)

    # Save the first three test days as one-day detail graphs.
    for day_index, (period, daily_df) in enumerate(
        prediction_df.groupby(prediction_df["date"].dt.to_period("D")), start=1
    ):
        if day_index > 3:
            break
        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(daily_df["date"], daily_df["actual"], label="Actual OT", linewidth=1.5)
        ax.plot(daily_df["date"], daily_df["predicted"], label=f"Predicted OT ({best['model']})", linewidth=1.2)
        ax.set_title(f"Best Model Test Prediction ({period})")
        ax.set_xlabel("Date")
        ax.set_ylabel("OT")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            output_file(output_dir, file_prefix, f"best_model_prediction_d{day_index:02d}.png"),
            dpi=150,
        )
        plt.close(fig)

    # Save every test week as a same-width detail graph.
    for week_index, (period, weekly_df) in enumerate(
        prediction_df.groupby(prediction_df["date"].dt.to_period("W")), start=1
    ):
        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(weekly_df["date"], weekly_df["actual"], label="Actual OT", linewidth=1.2)
        ax.plot(weekly_df["date"], weekly_df["predicted"], label=f"Predicted OT ({best['model']})", linewidth=1.0)
        ax.set_title(f"Best Model Test Prediction (Week {week_index}: {period})")
        ax.set_xlabel("Date")
        ax.set_ylabel("OT")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            output_file(output_dir, file_prefix, f"best_model_prediction_w{week_index:02d}.png"),
            dpi=150,
        )
        plt.close(fig)

    # Save test predictions for every model, not only the best model.
    for result in results:
        model_prediction_df = pd.DataFrame(
            {
                "date": test_dates.iloc[:len(result["y_true"])],
                "actual": result["y_true"],
                "predicted": result["y_pred"],
            }
        )
        model_prediction_df["error"] = model_prediction_df["predicted"] - model_prediction_df["actual"]
        model_prediction_df.to_csv(
            output_file(output_dir, file_prefix, f"{result['model']}_test_predictions.csv"),
            index=False,
        )


def save_config(config, feature_columns, target_column, output_dir, file_prefix):
    rows = [{"key": "features", "value": ",".join(feature_columns)}, {"key": "target", "value": target_column}]
    rows.extend({"key": key, "value": value} for key, value in config.items())
    pd.DataFrame(rows).to_csv(output_file(output_dir, file_prefix, "experiment_config.csv"), index=False)


def main():
    args = parse_args()
    set_seed(args.seed)

    feature_columns = parse_columns(args.features)
    target_column = args.target
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = read_split(args.data_dir, "train")
    valid_df = read_split(args.data_dir, "validation")
    test_df = read_split(args.data_dir, "test")
    validate_columns({"train": train_df, "validation": valid_df, "test": test_df}, feature_columns, target_column)

    train_set, valid_set, test_set, y_scaler = make_scaled_datasets(
        train_df,
        valid_df,
        test_df,
        feature_columns,
        target_column,
        args.input_length,
    )

    config = {
        "input_length": args.input_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "max_train_windows": args.max_train_windows,
        "seed": args.seed,
    }

    output_dir = Path(args.output_dir)
    file_prefix = make_experiment_name(feature_columns, config) if args.auto_output_name else ""
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, feature_columns, target_column, output_dir, file_prefix)

    print(f"device={device}")
    print(f"features={feature_columns}, target={target_column}")
    print(f"train_windows={len(train_set)}, valid_windows={len(valid_set)}, test_windows={len(test_set)}")
    print(f"output_dir={output_dir}")

    results = []
    history_rows = []
    for model_type in ["RNN", "LSTM", "GRU"]:
        model_path = output_file(output_dir, file_prefix, f"{model_type}_best_model.pt")
        metrics, history = train_one_model(
            model_type,
            config,
            train_set,
            valid_set,
            test_set,
            y_scaler,
            input_size=len(feature_columns),
            device=device,
            model_path=model_path,
            use_saved_model=args.use_saved_model,
        )
        row = {
            "model": model_type,
            "MAE": metrics["MAE"],
            "MSE": metrics["MSE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
            "y_true": metrics["y_true"],
            "y_pred": metrics["y_pred"],
        }
        results.append(row)
        history_rows.extend(history)
        print(
            f"TEST {model_type}: MAE={row['MAE']:.4f}, MSE={row['MSE']:.4f}, "
            f"RMSE={row['RMSE']:.4f}, R2={row['R2']:.4f}"
        )

    metrics_df = save_metrics(results, output_dir, file_prefix)
    if history_rows:
        save_history(history_rows, output_dir, file_prefix)
    save_metric_plot(metrics_df, output_dir, file_prefix)
    save_prediction_plot(results, test_set.target_dates(), output_dir, file_prefix)

    print("Saved:")
    print(output_file(output_dir, file_prefix, "model_metrics.csv"))
    if history_rows:
        print(output_file(output_dir, file_prefix, "training_history.csv"))
    print(output_file(output_dir, file_prefix, "test_rmse_comparison.png"))
    print(output_file(output_dir, file_prefix, "best_model_prediction.png"))
    for model_type in ["RNN", "LSTM", "GRU"]:
        print(output_file(output_dir, file_prefix, f"{model_type}_best_model.pt"))


if __name__ == "__main__":
    main()
