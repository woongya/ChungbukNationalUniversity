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
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "03_02_ablation_input_length"
FEATURE_COLUMNS = ["MULL", "HULL"]
TARGET_COLUMN = "OT"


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


class GRURegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.output(self.dropout(out[:, -1, :])).squeeze(-1)


def parse_args():
    parser = argparse.ArgumentParser(description="GRU input-length ablation test for ETTm2.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--input-lengths", default="24,96,288,672")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-train-windows", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use-saved-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load a saved model for the same input length when it exists.",
    )
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_split(data_dir, split_name):
    return pd.read_csv(Path(data_dir) / f"ETTm2_{split_name}.csv", parse_dates=["date"]).sort_values("date")


def build_datasets(train_df, valid_df, test_df, input_length):
    x_scaler = StandardScaler().fit(train_df[FEATURE_COLUMNS].astype("float32"))
    y_scaler = StandardScaler().fit(train_df[[TARGET_COLUMN]].astype("float32"))

    def build_dataset(df):
        x = x_scaler.transform(df[FEATURE_COLUMNS].astype("float32"))
        y = y_scaler.transform(df[[TARGET_COLUMN]].astype("float32")).reshape(-1)
        return ETTWindowDataset(x, y, df["date"], input_length)

    return build_dataset(train_df), build_dataset(valid_df), build_dataset(test_df), y_scaler


def make_loader(dataset, batch_size, shuffle, max_windows=None):
    if max_windows and len(dataset) > max_windows:
        dataset = Subset(dataset, range(max_windows))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, criterion, device, y_scaler):
    model.eval()
    losses, predictions, actuals = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            prediction = model(x)
            losses.append(criterion(prediction, y).item() * len(x))
            predictions.append(prediction.cpu().numpy())
            actuals.append(y.cpu().numpy())
    predicted = y_scaler.inverse_transform(np.concatenate(predictions).reshape(-1, 1)).reshape(-1)
    actual = y_scaler.inverse_transform(np.concatenate(actuals).reshape(-1, 1)).reshape(-1)
    mse = mean_squared_error(actual, predicted)
    return {
        "loss": sum(losses) / len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "R2": r2_score(actual, predicted),
        "actual": actual,
        "predicted": predicted,
    }


def train_or_load(config, datasets, y_scaler, model_path, use_saved_model, device):
    train_set, valid_set, test_set = datasets
    model = GRURegressor(len(FEATURE_COLUMNS), config["hidden_size"], config["num_layers"], config["dropout"]).to(device)
    criterion = nn.MSELoss()

    if use_saved_model and model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"input_length={config['input_length']}: loaded {model_path.name}")
    else:
        train_loader = make_loader(train_set, config["batch_size"], True, config["max_train_windows"])
        valid_loader = make_loader(valid_set, config["batch_size"], False)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        best_loss = float("inf")
        best_state = None
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            total_loss = 0.0
            total_count = 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(x)
                total_count += len(x)
            valid_metrics = evaluate(model, valid_loader, criterion, device, y_scaler)
            if valid_metrics["loss"] < best_loss:
                best_loss = valid_metrics["loss"]
                best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
            print(
                f"input_length={config['input_length']} epoch {epoch:02d}/{config['epochs']} "
                f"train_loss={total_loss / total_count:.4f} valid_loss={valid_metrics['loss']:.4f}"
            )
        model.load_state_dict(best_state)
        torch.save(model.state_dict(), model_path)
        print(f"input_length={config['input_length']}: saved {model_path.name}")

    test_loader = make_loader(test_set, config["batch_size"], False)
    return evaluate(model, test_loader, criterion, device, y_scaler)


def save_plots(results_df, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric in zip(axes.flat, ["MAE", "MSE", "RMSE", "R2"]):
        ax.plot(results_df["input_length"], results_df[metric], marker="o", linewidth=2)
        ax.set_title(f"Input Length vs {metric}")
        ax.set_xlabel("Input length (15-minute steps)")
        ax.set_ylabel(metric)
        ax.set_xticks(results_df["input_length"])
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "input_length_ablation_all_metrics.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(results_df["input_length"], results_df["RMSE"], marker="o", linewidth=2)
    ax.set_title("GRU Input Length Ablation: Test RMSE")
    ax.set_xlabel("Input length (15-minute steps)")
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_xticks(results_df["input_length"])
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "input_length_ablation_rmse.png", dpi=150)
    plt.close(fig)


def save_summary(results_df, output_dir):
    best = results_df.loc[results_df["RMSE"].idxmin()]
    lines = [
        "# GRU Input Length Ablation Test",
        "",
        "- Fixed model: GRU",
        "- Fixed features: MULL, HULL",
        "- Fixed hidden size: 64",
        "- Fixed layer count: 1",
        "- Changed condition: input_length",
        "",
        "| input_length | Input period | MAE | MSE | RMSE | R2 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for _, row in results_df.iterrows():
        lines.append(
            f"| {int(row['input_length'])} | {row['input_period']} | {row['MAE']:.4f} | "
            f"{row['MSE']:.4f} | {row['RMSE']:.4f} | {row['R2']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Best condition: input_length={int(best['input_length'])} ({best['input_period']}), RMSE={best['RMSE']:.4f}.",
            "RMSE is lower when forecasting accuracy is better. This experiment isolates the effect of how much past information the GRU receives.",
        ]
    )
    (output_dir / "input_length_ablation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    input_lengths = [int(value.strip()) for value in args.input_lengths.split(",") if value.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df = read_split(args.data_dir, "train")
    valid_df = read_split(args.data_dir, "validation")
    test_df = read_split(args.data_dir, "test")
    results = []

    for input_length in input_lengths:
        set_seed(args.seed)
        datasets = build_datasets(train_df, valid_df, test_df, input_length)
        config = {
            "input_length": input_length,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "max_train_windows": args.max_train_windows,
            "seed": args.seed,
        }
        model_path = output_dir / f"GRU_input_length_{input_length}_best_model.pt"
        metrics = train_or_load(
            config,
            datasets[:3],
            y_scaler=datasets[3],
            model_path=model_path,
            use_saved_model=args.use_saved_model,
            device=device,
        )
        test_dates = datasets[2].target_dates()
        pd.DataFrame(
            {
                "date": test_dates,
                "actual": metrics["actual"],
                "predicted": metrics["predicted"],
                "error": metrics["predicted"] - metrics["actual"],
            }
        ).to_csv(output_dir / f"GRU_input_length_{input_length}_test_predictions.csv", index=False)
        results.append(
            {
                "model": "GRU",
                "input_length": input_length,
                "input_period": f"{input_length / 4:g} hours",
                "MAE": metrics["MAE"],
                "MSE": metrics["MSE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
            }
        )
        print(f"TEST input_length={input_length}: RMSE={metrics['RMSE']:.4f}, R2={metrics['R2']:.4f}")

    results_df = pd.DataFrame(results).sort_values("input_length")
    results_df.to_csv(output_dir / "input_length_ablation_metrics.csv", index=False)
    save_plots(results_df, output_dir)
    save_summary(results_df, output_dir)
    pd.DataFrame([{"key": key, "value": value} for key, value in vars(args).items()]).to_csv(
        output_dir / "experiment_config.csv", index=False
    )
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
