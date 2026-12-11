from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

BASE_TABULAR_COLS = [
    "area",
    "diameter",
    "diameter_deviation",
    "circularity",
    "aspect_ratio",
    "fill_ratio",
    "solidity",
    "mean_intensity",
    "std_intensity",
]
SHADOW_COLS = [
    "shadow_contrast",
    "lower_p15",
    "bg_intensity",
]
EXTENDED_TABULAR_COLS = BASE_TABULAR_COLS + SHADOW_COLS


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_gray_images(df: pd.DataFrame, img_size: int = 24, use_clahe: bool = False) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)) if use_clahe else None
    imgs: list[np.ndarray] = []
    for path_str in df["dataset_image_path"].astype(str):
        gray = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            gray = np.zeros((img_size, img_size), dtype=np.uint8)
        if clahe is not None:
            gray = clahe.apply(gray)
        resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
        imgs.append(resized.astype(np.float32) / 255.0)
    return np.stack(imgs, axis=0)


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),   # 24 -> 12
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 12 -> 6
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 6 -> 3
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, latent_dim),
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 64 * 3 * 3),
            nn.ReLU(inplace=True),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 3 -> 6
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 6 -> 12
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),   # 12 -> 24
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        h = self.decoder_fc(z).view(-1, 64, 3, 3)
        return self.decoder_conv(h)


def run_vad_convae(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    epochs: int = 25,
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    set_seed(seed)
    device = torch.device("cpu")
    model = ConvAutoencoder(latent_dim=24).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()

    train_tensor = torch.from_numpy(x_train[:, None, :, :])
    loader = DataLoader(TensorDataset(train_tensor), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = 0.5 * mse_loss(recon, batch) + 0.5 * l1_loss(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()

    def score_array(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            t = torch.from_numpy(arr[:, None, :, :]).to(device)
            recon = model(t).cpu().numpy()[:, 0, :, :]
        err_map = np.abs(arr - recon)
        sq_map = (arr - recon) ** 2
        mean_mse = sq_map.mean(axis=(1, 2))
        top10 = np.percentile(err_map.reshape(len(arr), -1), 90, axis=1)
        scores = mean_mse * 2.0 + top10 * 0.5
        return scores, recon

    train_scores, _ = score_array(x_train)
    val_scores, _ = score_array(x_val)

    t0 = time.perf_counter()
    test_scores, test_recon = score_array(x_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(x_test), 1)
    return train_scores, val_scores, test_scores, elapsed_ms, test_recon


def extract_patch_features(imgs: np.ndarray, patch_size: int = 6, stride: int = 3) -> np.ndarray:
    """Extract spatial patch grid descriptors (N, P, D) capturing local shape + shadow regions."""
    n, h, w = imgs.shape
    patches = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = imgs[:, y : y + patch_size, x : x + patch_size].reshape(n, -1)
            patches.append(patch)
    return np.stack(patches, axis=1)  # (N, num_patches, patch_dim)


def run_vad_patch_knn(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    n_neighbors: int = 5,
    coreset_size: int = 600,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Position-aware PatchCore-style kNN memory bank on normal ball images."""
    rng = np.random.default_rng(seed)
    tr_patches = extract_patch_features(x_train, patch_size=6, stride=3)
    val_patches = extract_patch_features(x_val, patch_size=6, stride=3)
    te_patches = extract_patch_features(x_test, patch_size=6, stride=3)

    n_train, n_pos, _dim = tr_patches.shape
    sub_idx = rng.choice(n_train, size=min(coreset_size, n_train), replace=False)
    bank = tr_patches[sub_idx]  # (M, P, D)

    nn_models: list[NearestNeighbors] = []
    for p in range(n_pos):
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", n_jobs=1)
        nbrs.fit(bank[:, p, :])
        nn_models.append(nbrs)

    def score_patches(patches: np.ndarray) -> np.ndarray:
        n_samples = patches.shape[0]
        pos_dists = np.zeros((n_samples, n_pos), dtype=np.float32)
        for p in range(n_pos):
            dists, _ = nn_models[p].kneighbors(patches[:, p, :])
            pos_dists[:, p] = dists.mean(axis=1)
        # Combine top-5 anomalous patches + mean patch distance
        top_k = np.sort(pos_dists, axis=1)[:, -5:].mean(axis=1)
        return 0.7 * top_k + 0.3 * pos_dists.mean(axis=1)

    train_scores = score_patches(tr_patches)
    val_scores = score_patches(val_patches)
    t0 = time.perf_counter()
    test_scores = score_patches(te_patches)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(x_test), 1)
    return train_scores, val_scores, test_scores, elapsed_ms


def run_vad_image_pca(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    n_components: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    tr_flat = x_train.reshape(len(x_train), -1)
    val_flat = x_val.reshape(len(x_val), -1)
    te_flat = x_test.reshape(len(x_test), -1)

    scaler = StandardScaler()
    tr_s = scaler.fit_transform(tr_flat)
    val_s = scaler.transform(val_flat)
    te_s = scaler.transform(te_flat)

    pca = PCA(n_components=min(n_components, tr_s.shape[1]), random_state=42)
    tr_z = pca.fit_transform(tr_s)
    z_std = np.maximum(tr_z.std(axis=0), 1e-6)

    def score_flat(arr_s: np.ndarray) -> np.ndarray:
        z = pca.transform(arr_s)
        recon = pca.inverse_transform(z)
        recon_err = np.mean((arr_s - recon) ** 2, axis=1)
        maha = np.mean((z / z_std) ** 2, axis=1)
        return recon_err + 0.5 * maha

    train_scores = score_flat(tr_s)
    val_scores = score_flat(val_s)
    t0 = time.perf_counter()
    test_scores = score_flat(te_s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(x_test), 1)
    return train_scores, val_scores, test_scores, elapsed_ms


def run_tad_model(
    model_type: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    scaler = RobustScaler() if model_type == "mahalanobis" else StandardScaler()
    x_tr = scaler.fit_transform(train_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64))
    x_va = scaler.transform(val_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64))
    x_te = scaler.transform(test_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64))

    if model_type == "iforest":
        clf = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1)
        clf.fit(x_tr)
        tr_sc = -clf.score_samples(x_tr)
        va_sc = -clf.score_samples(x_va)
        t0 = time.perf_counter()
        te_sc = -clf.score_samples(x_te)
    elif model_type == "ocsvm":
        clf = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
        clf.fit(x_tr)
        tr_sc = -clf.decision_function(x_tr)
        va_sc = -clf.decision_function(x_va)
        t0 = time.perf_counter()
        te_sc = -clf.decision_function(x_te)
    elif model_type == "lof":
        clf = LocalOutlierFactor(n_neighbors=25, novelty=True, n_jobs=-1)
        clf.fit(x_tr)
        tr_sc = -clf.score_samples(x_tr)
        va_sc = -clf.score_samples(x_va)
        t0 = time.perf_counter()
        te_sc = -clf.score_samples(x_te)
    elif model_type == "mahalanobis":
        lw = LedoitWolf().fit(x_tr)
        tr_sc = lw.mahalanobis(x_tr)
        va_sc = lw.mahalanobis(x_va)
        t0 = time.perf_counter()
        te_sc = lw.mahalanobis(x_te)
    else:
        raise ValueError(f"Unknown TAD model type: {model_type}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(x_te), 1)
    return tr_sc.astype(np.float64), va_sc.astype(np.float64), te_sc.astype(np.float64), elapsed_ms


def select_best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return float(np.median(scores))
    f1s = (2.0 * precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def evaluate_scores(
    model_name: str,
    category: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    infer_ms: float,
) -> dict[str, object]:
    val_auroc = float(roc_auc_score(y_val, val_scores))
    test_auroc = float(roc_auc_score(y_test, test_scores))
    test_auprc = float(average_precision_score(y_test, test_scores))

    threshold = select_best_f1_threshold(y_val, val_scores)
    y_pred = (test_scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))

    return {
        "model": model_name,
        "category": category,
        "val_auroc": round(val_auroc, 4),
        "test_auroc": round(test_auroc, 4),
        "test_auprc": round(test_auprc, 4),
        "val_threshold": round(threshold, 6),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "test_fpr": round(fpr, 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "infer_ms_per_ball": round(infer_ms, 4),
    }


def compute_defect_type_recall(
    test_df: pd.DataFrame,
    scores_map: dict[str, tuple[np.ndarray, float]],
) -> pd.DataFrame:
    defects = test_df[test_df["y_true"] == 1].copy()
    if defects.empty:
        return pd.DataFrame()

    # Group into main defect categories for clear reporting
    def simplify_type(raw: str) -> str:
        text = str(raw or "")
        if "미납" in text:
            return "미납/얇음(포함)"
        if "부풀음" in text:
            return "부풀음(포함)"
        if "일그러짐" in text:
            return "일그러짐(포함)"
        if "눌림" in text:
            return "눌림(단독)"
        return "기타"

    defects["type_group"] = defects["defect_type"].map(simplify_type)
    rows: list[dict[str, object]] = []
    for model_name, (scores, threshold) in scores_map.items():
        rec: dict[str, object] = {"model": model_name}
        preds = (scores >= threshold).astype(int)
        for grp, sub in defects.groupby("type_group"):
            idx = sub.index.to_numpy()
            rec[f"{grp} (n={len(idx)})"] = round(float(preds[idx].mean()), 4)
        rows.append(rec)
    return pd.DataFrame(rows)


def _display_model_name(name: str) -> str:
    return name.replace("TAD_", "FeatAD_")


def save_roc_pr_plots(
    y_test: np.ndarray,
    test_scores_map: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    # ROC Curve
    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=140)
    for name, scores in test_scores_map.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        lw = 2.6 if name.startswith("Hybrid") or name.startswith("VAD_") else 1.6
        ls = "-" if name.startswith("Hybrid") or name.startswith("VAD_") else "--"
        ax.plot(fpr, tpr, label=f"{_display_model_name(name)} (AUROC={auc:.4f})", linewidth=lw, linestyle=ls)
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_xlabel("False Positive Rate (오탐률)")
    ax.set_ylabel("True Positive Rate (재현율 / 검출률)")
    ax.set_title("Test ROC Curve Comparison (VAD vs Feature-AD vs Hybrid)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png")
    plt.close(fig)

    # PR Curve
    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=140)
    for name, scores in test_scores_map.items():
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        lw = 2.6 if name.startswith("Hybrid") or name.startswith("VAD_") else 1.6
        ls = "-" if name.startswith("Hybrid") or name.startswith("VAD_") else "--"
        ax.plot(rec, prec, label=f"{_display_model_name(name)} (AUPRC={ap:.4f})", linewidth=lw, linestyle=ls)
    ax.set_xlabel("Recall (불량 검출률)")
    ax.set_ylabel("Precision (정밀도)")
    ax.set_title("Test Precision-Recall Curve Comparison (VAD vs Feature-AD vs Hybrid)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png")
    plt.close(fig)


def save_convae_heatmaps(
    test_df: pd.DataFrame,
    x_test: np.ndarray,
    x_recon: np.ndarray,
    scores: np.ndarray,
    out_path: Path,
) -> None:
    good_idx = test_df[test_df["y_true"] == 0].index.to_numpy()[:4]
    def_df = test_df[test_df["y_true"] == 1].copy()
    def_df["_score"] = scores[def_df.index.to_numpy()]
    def_idx = def_df.sort_values("_score", ascending=False).index.to_numpy()[:4]
    chosen = list(good_idx) + list(def_idx)

    fig, axes = plt.subplots(3, len(chosen), figsize=(len(chosen) * 2.0, 6.2), dpi=140)
    for col, idx in enumerate(chosen):
        orig = x_test[idx]
        rec = x_recon[idx]
        err = np.abs(orig - rec)
        is_def = int(test_df.at[idx, "y_true"]) == 1
        dtype = str(test_df.at[idx, "defect_type"] or "")
        title = f"{'DEFECT' if is_def else 'GOOD'}\n{dtype[:10]}\ns={scores[idx]:.3f}"

        axes[0, col].imshow(orig, cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(title, fontsize=8, color="#b91c1c" if is_def else "#15803d")
        axes[1, col].imshow(rec, cmap="gray", vmin=0, vmax=1)
        axes[2, col].imshow(err, cmap="inferno", vmin=0, vmax=0.45)
        for r in range(3):
            axes[r, col].axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=9)
    axes[1, 0].set_ylabel("Reconstructed", fontsize=9)
    axes[2, 0].set_ylabel("Error Map", fontsize=9)
    fig.suptitle("VAD ConvAutoencoder: Normal vs Defect Reconstruction & Anomaly Heatmap", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def standardize_by_train(tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = float(np.mean(tr))
    sd = max(float(np.std(tr)), 1e-8)
    return (va - mu) / sd, (te - mu) / sd


def main() -> None:
    parser = argparse.ArgumentParser(description="VAD + TAD + Hybrid 이상 감지 모델 후보 벤치마크")
    parser.add_argument("--dataset-dir", type=Path, default=Path("outputs/datasets/scale_1.5"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/scale_1.5/16_benchmark"))
    parser.add_argument("--img-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.dataset_dir / "train.csv")
    val_df = pd.read_csv(args.dataset_dir / "val.csv")
    test_df = pd.read_csv(args.dataset_dir / "test.csv")

    y_val = val_df["y_true"].to_numpy(dtype=int)
    y_test = test_df["y_true"].to_numpy(dtype=int)

    print(f"[DATA] train={len(train_df)} (good only), val={len(val_df)} (def={y_val.sum()}), test={len(test_df)} (def={y_test.sum()})")
    print("[LOAD] Loading grayscale images...")
    x_tr = load_gray_images(train_df, img_size=args.img_size)
    x_va = load_gray_images(val_df, img_size=args.img_size)
    x_te = load_gray_images(test_df, img_size=args.img_size)

    results: list[dict[str, object]] = []
    val_pred_df = val_df[["ball_key", "tray_image", "chip_row", "chip_col", "ball_row", "ball_col", "y_true", "defect_type"]].copy()
    test_pred_df = test_df[["ball_key", "tray_image", "chip_row", "chip_col", "ball_row", "ball_col", "y_true", "defect_type"]].copy()
    test_scores_map: dict[str, np.ndarray] = {}
    scores_thresh_map: dict[str, tuple[np.ndarray, float]] = {}
    norm_scores_cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    def register(name: str, cat: str, tr_sc: np.ndarray, va_sc: np.ndarray, te_sc: np.ndarray, ms: float) -> None:
        row = evaluate_scores(name, cat, y_val, va_sc, y_test, te_sc, ms)
        results.append(row)
        val_pred_df[f"score_{name}"] = va_sc
        test_pred_df[f"score_{name}"] = te_sc
        test_scores_map[name] = te_sc
        scores_thresh_map[name] = (te_sc, float(row["val_threshold"]))
        va_z, te_z = standardize_by_train(tr_sc, va_sc, te_sc)
        norm_scores_cache[name] = (va_z, te_z, ms)
        print(
            f"  [{name:26s}] Val_AUROC={row['val_auroc']:.4f} | "
            f"Test_AUROC={row['test_auroc']:.4f} | AUPRC={row['test_auprc']:.4f} | "
            f"F1={row['test_f1']:.4f} | Recall={row['test_recall']:.4f} | FPR={row['test_fpr']:.4f} | {ms:.3f}ms"
        )

    print("\n=== 1) VAD (Visual Anomaly Detection) ===")
    tr_ae, va_ae, te_ae, ms_ae, te_recon = run_vad_convae(x_tr, x_va, x_te, epochs=args.epochs, seed=args.seed)
    register("VAD_ConvAE", "VAD", tr_ae, va_ae, te_ae, ms_ae)

    tr_pk, va_pk, te_pk, ms_pk = run_vad_patch_knn(x_tr, x_va, x_te, seed=args.seed)
    register("VAD_PatchKNN", "VAD", tr_pk, va_pk, te_pk, ms_pk)

    tr_pca, va_pca, te_pca, ms_pca = run_vad_image_pca(x_tr, x_va, x_te)
    register("VAD_ImagePCA", "VAD", tr_pca, va_pca, te_pca, ms_pca)

    print("\n=== 2) TAD (Tabular Anomaly Detection) ===")
    tr_if9, va_if9, te_if9, ms_if9 = run_tad_model("iforest", train_df, val_df, test_df, BASE_TABULAR_COLS, args.seed)
    register("TAD_IForest_9feat", "TAD(기존9)", tr_if9, va_if9, te_if9, ms_if9)

    tr_if12, va_if12, te_if12, ms_if12 = run_tad_model("iforest", train_df, val_df, test_df, EXTENDED_TABULAR_COLS, args.seed)
    register("TAD_IForest_12feat", "TAD(+그림자)", tr_if12, va_if12, te_if12, ms_if12)

    tr_svm, va_svm, te_svm, ms_svm = run_tad_model("ocsvm", train_df, val_df, test_df, EXTENDED_TABULAR_COLS, args.seed)
    register("TAD_OCSVM_12feat", "TAD(+그림자)", tr_svm, va_svm, te_svm, ms_svm)

    tr_lof, va_lof, te_lof, ms_lof = run_tad_model("lof", train_df, val_df, test_df, EXTENDED_TABULAR_COLS, args.seed)
    register("TAD_LOF_12feat", "TAD(+그림자)", tr_lof, va_lof, te_lof, ms_lof)

    tr_mh, va_mh, te_mh, ms_mh = run_tad_model("mahalanobis", train_df, val_df, test_df, EXTENDED_TABULAR_COLS, args.seed)
    register("TAD_Mahalanobis_12feat", "TAD(+그림자)", tr_mh, va_mh, te_mh, ms_mh)

    print("\n=== 3) Hybrid (Best VAD + Best TAD Fusion) ===")
    vad_rows = [r for r in results if r["category"] == "VAD"]
    tad_rows = [r for r in results if str(r["category"]).startswith("TAD")]
    best_vad_name = str(max(vad_rows, key=lambda r: float(r["val_auroc"]))["model"])
    best_tad_name = str(max(tad_rows, key=lambda r: float(r["val_auroc"]))["model"])

    va_v, te_v, ms_v = norm_scores_cache[best_vad_name]
    va_t, te_t, ms_t = norm_scores_cache[best_tad_name]
    va_hyb = 0.5 * va_v + 0.5 * va_t
    te_hyb = 0.5 * te_v + 0.5 * te_t
    register(f"Hybrid_{best_vad_name}+{best_tad_name}", "Hybrid", np.zeros(10), va_hyb, te_hyb, ms_v + ms_t)

    comp_df = pd.DataFrame(results).sort_values("test_auroc", ascending=False).reset_index(drop=True)
    comp_df.to_csv(args.output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")

    type_recall_df = compute_defect_type_recall(test_df, scores_thresh_map)
    type_recall_df.to_csv(args.output_dir / "defect_type_recall.csv", index=False, encoding="utf-8-sig")

    val_pred_df.to_csv(args.output_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    test_pred_df.to_csv(args.output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    save_roc_pr_plots(y_test, test_scores_map, args.output_dir)
    save_convae_heatmaps(test_df, x_te, te_recon, te_ae, args.output_dir / "vad_convae_heatmaps.png")

    summary = {
        "dataset_dir": str(args.dataset_dir),
        "best_vad_by_val": best_vad_name,
        "best_tad_by_val": best_tad_name,
        "best_overall_by_test_auroc": str(comp_df.iloc[0]["model"]),
        "best_test_auroc": float(comp_df.iloc[0]["test_auroc"]),
        "best_test_f1": float(comp_df.iloc[0]["test_f1"]),
    }
    with (args.output_dir / "benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n[DONE] Benchmark results saved to:", args.output_dir)
    print(comp_df[["model", "category", "val_auroc", "test_auroc", "test_auprc", "test_f1", "test_recall", "test_fpr"]].to_string(index=False))


if __name__ == "__main__":
    main()
