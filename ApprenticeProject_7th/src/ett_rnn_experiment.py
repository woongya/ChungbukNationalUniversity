import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


FEATURE_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
TARGET_COLUMN = "OT"


class ETTWindowDataset(Dataset):
    def __init__(self, x, y, input_length):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.input_length = input_length

    def __len__(self):
        return len(self.x) - self.input_length

    def __getitem__(self, index):
        end = index + self.input_length
        return self.x[index:end], self.y[end]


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
    parser = argparse.ArgumentParser(description="ETDataset RNN/LSTM/GRU experiment")
    parser.add_argument("--data", default="ETDataset-main/ETT-small/ETTh1.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--input-length", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ablation-hidden-sizes", default="32,64,128")
    parser.add_argument("--max-train-windows", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(data_path, input_length):
    df = pd.read_csv(data_path, parse_dates=["date"])
    values = df[FEATURE_COLUMNS].astype("float32").values
    target = df[[TARGET_COLUMN]].astype("float32").values

    train_end = int(len(df) * 0.7)
    valid_end = int(len(df) * 0.8)

    x_scaler = StandardScaler().fit(values[:train_end])
    y_scaler = StandardScaler().fit(target[:train_end])

    x_scaled = x_scaler.transform(values)
    y_scaled = y_scaler.transform(target).reshape(-1)

    train = ETTWindowDataset(x_scaled[:train_end], y_scaled[:train_end], input_length)
    valid = ETTWindowDataset(
        x_scaled[train_end - input_length:valid_end],
        y_scaled[train_end - input_length:valid_end],
        input_length,
    )
    test = ETTWindowDataset(
        x_scaled[valid_end - input_length:],
        y_scaled[valid_end - input_length:],
        input_length,
    )
    return df, train, valid, test, y_scaler


def make_loader(dataset, batch_size, shuffle, max_windows=None):
    if max_windows is not None and len(dataset) > max_windows:
        dataset = torch.utils.data.Subset(dataset, range(max_windows))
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


def train_and_test(config, train_set, valid_set, test_set, y_scaler, device):
    train_loader = make_loader(
        train_set,
        config["batch_size"],
        shuffle=True,
        max_windows=config.get("max_train_windows"),
    )
    valid_loader = make_loader(valid_set, config["batch_size"], shuffle=False)
    test_loader = make_loader(test_set, config["batch_size"], shuffle=False)

    model = RecurrentRegressor(
        model_type=config["model"],
        input_size=len(FEATURE_COLUMNS),
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    best_state = None
    best_valid = float("inf")
    for epoch in range(1, config["epochs"] + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device)
        valid_metrics = evaluate(model, valid_loader, criterion, device, y_scaler)
        if valid_metrics["loss"] < best_valid:
            best_valid = valid_metrics["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"{config['name']} epoch {epoch:02d}/{config['epochs']} "
            f"train_loss={train_loss:.4f} valid_loss={valid_metrics['loss']:.4f}"
        )

    model.load_state_dict(best_state)
    metrics = evaluate(model, test_loader, criterion, device, y_scaler)
    return metrics


def save_prediction_plot(results, output_dir):
    plt.figure(figsize=(12, 5))
    best = min(results, key=lambda row: row["RMSE"])
    limit = min(300, len(best["y_true"]))
    plt.plot(best["y_true"][:limit], label="Actual OT", linewidth=2)
    plt.plot(best["y_pred"][:limit], label=f"Predicted OT ({best['name']})", linewidth=1.5)
    plt.title("Best Model Test Prediction")
    plt.xlabel("Test timestep")
    plt.ylabel("Oil Temperature")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "best_prediction.png", dpi=150)
    plt.close()


def save_metric_plot(results, output_dir):
    names = [row["name"] for row in results]
    rmse = [row["RMSE"] for row in results]
    plt.figure(figsize=(10, 5))
    plt.bar(names, rmse)
    plt.xticks(rotation=30, ha="right")
    plt.title("Model Comparison by RMSE")
    plt.ylabel("RMSE")
    plt.tight_layout()
    plt.savefig(output_dir / "rmse_comparison.png", dpi=150)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    df, train_set, valid_set, test_set, y_scaler = load_data(args.data, args.input_length)
    print(
        f"dataset={Path(args.data).name}, rows={len(df)}, "
        f"input_length={args.input_length}, target={TARGET_COLUMN}"
    )

    base_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "max_train_windows": args.max_train_windows,
    }

    experiments = []
    for model_type in ["RNN", "LSTM", "GRU"]:
        config = dict(base_config)
        config.update({"name": model_type, "model": model_type})
        experiments.append(config)

    for hidden_size in [int(v.strip()) for v in args.ablation_hidden_sizes.split(",") if v.strip()]:
        config = dict(base_config)
        config.update({"name": f"GRU_hidden_{hidden_size}", "model": "GRU", "hidden_size": hidden_size})
        experiments.append(config)

    results = []
    for config in experiments:
        metrics = train_and_test(config, train_set, valid_set, test_set, y_scaler, device)
        row = {k: v for k, v in config.items() if k != "max_train_windows"}
        row.update({k: metrics[k] for k in ["MAE", "MSE", "RMSE", "R2"]})
        row["y_true"] = metrics["y_true"]
        row["y_pred"] = metrics["y_pred"]
        results.append(row)
        print(
            f"TEST {row['name']}: MAE={row['MAE']:.4f}, MSE={row['MSE']:.4f}, "
            f"RMSE={row['RMSE']:.4f}, R2={row['R2']:.4f}"
        )

    metrics_df = pd.DataFrame(
        [{k: v for k, v in row.items() if k not in ["y_true", "y_pred"]} for row in results]
    )
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    save_prediction_plot(results, output_dir)
    save_metric_plot(results, output_dir)
    print(f"saved: {output_dir / 'metrics.csv'}")
    print(f"saved: {output_dir / 'best_prediction.png'}")
    print(f"saved: {output_dir / 'rmse_comparison.png'}")


if __name__ == "__main__":
    main()
