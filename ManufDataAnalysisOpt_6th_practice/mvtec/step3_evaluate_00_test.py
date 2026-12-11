import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from step0_config_00 import CATEGORY, IMAGE_SIZE, MODEL_PATH, ROOT_DIR
from step0_model_00 import ConvAutoencoder
from step1_data_eda import MVTecDataset


def compute_score(error_map, score_type):
    flat = error_map.reshape(-1)

    if score_type == "max":
        return float(np.max(flat))
    if score_type == "p95":
        return float(np.percentile(flat, 95))
    if score_type == "top1_mean":
        top_k = max(1, int(len(flat) * 0.01))
        return float(np.mean(np.partition(flat, -top_k)[-top_k:]))
    if score_type == "mean":
        return float(np.mean(flat))

    raise ValueError(f"Unsupported score_type: {score_type}")


def compute_best_threshold(y_true, y_scores):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    if len(thresholds) == 0:
        return 0.0, 0.0

    precisions_for_thresholds = precisions[:-1]
    recalls_for_thresholds = recalls[:-1]
    f1_scores = (2 * precisions_for_thresholds * recalls_for_thresholds) / (
        precisions_for_thresholds + recalls_for_thresholds + 1e-8
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def collect_results(model, test_loader, device):
    model.eval()
    records = []

    print("Collecting reconstruction results...")
    with torch.no_grad():
        for images, labels, paths in test_loader:
            images = images.to(device)
            outputs = model(images)

            error = torch.mean((images - outputs) ** 2, dim=1)
            raw_error_map = error.squeeze().cpu().numpy()
            blur_error_map = cv2.GaussianBlur(raw_error_map, (15, 15), 0)

            records.append(
                {
                    "path": paths[0],
                    "label": int(labels.item()),
                    "image": images.squeeze().cpu().permute(1, 2, 0).numpy(),
                    "output": outputs.squeeze().cpu().permute(1, 2, 0).numpy(),
                    "raw_error_map": raw_error_map,
                    "blur_error_map": blur_error_map,
                }
            )

    return records


def summarize_scores(records):
    score_specs = [
        ("blur_max", "blur_error_map", "max"),
        ("blur_p95", "blur_error_map", "p95"),
        ("blur_top1_mean", "blur_error_map", "top1_mean"),
        ("raw_max", "raw_error_map", "max"),
        ("raw_p95", "raw_error_map", "p95"),
        ("raw_top1_mean", "raw_error_map", "top1_mean"),
        ("raw_mean", "raw_error_map", "mean"),
    ]

    y_true = [record["label"] for record in records]
    summary = []
    for name, map_key, score_type in score_specs:
        y_scores = [compute_score(record[map_key], score_type) for record in records]
        threshold, best_f1 = compute_best_threshold(y_true, y_scores)
        auroc = roc_auc_score(y_true, y_scores)
        summary.append(
            {
                "name": name,
                "map_key": map_key,
                "score_type": score_type,
                "auroc": float(auroc),
                "best_f1": float(best_f1),
                "threshold": float(threshold),
                "scores": y_scores,
            }
        )

    summary.sort(key=lambda item: item["best_f1"], reverse=True)
    return summary


def print_summary(summary):
    print("-" * 72)
    print(f"{'Score Type':<18} {'AUROC':>10} {'Best F1':>10} {'Threshold':>14}")
    print("-" * 72)
    for item in summary:
        print(f"{item['name']:<18} {item['auroc']:>10.4f} {item['best_f1']:>10.4f} {item['threshold']:>14.6f}")
    print("-" * 72)


def plot_histogram(records, best_result):
    normal_scores = [score for record, score in zip(records, best_result["scores"]) if record["label"] == 0]
    anomaly_scores = [score for record, score in zip(records, best_result["scores"]) if record["label"] == 1]

    plt.figure(figsize=(10, 4))
    plt.hist(normal_scores, bins=30, alpha=0.6, label="Normal")
    plt.hist(anomaly_scores, bins=30, alpha=0.6, label="Anomaly")
    plt.axvline(best_result["threshold"], color="red", linestyle="--", label=f"Threshold={best_result['threshold']:.4f}")
    plt.title(f"Score Distribution: {best_result['name']}")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.show()


def show_failure_cases(records, best_result, num_cases=3):
    threshold = best_result["threshold"]
    failures = []

    for record, score in zip(records, best_result["scores"]):
        prediction = 1 if score >= threshold else 0
        if prediction != record["label"]:
            failures.append(
                {
                    "record": record,
                    "score": score,
                    "prediction": prediction,
                }
            )

    false_positives = sorted(
        [item for item in failures if item["record"]["label"] == 0],
        key=lambda item: item["score"],
        reverse=True,
    )[:num_cases]
    false_negatives = sorted(
        [item for item in failures if item["record"]["label"] == 1],
        key=lambda item: item["score"],
    )[:num_cases]

    selected_cases = false_positives + false_negatives
    if not selected_cases:
        print("No failure cases found for the selected score type.")
        return

    fig, axes = plt.subplots(len(selected_cases), 4, figsize=(16, 4 * len(selected_cases)))
    if len(selected_cases) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, case in enumerate(selected_cases):
        record = case["record"]
        raw_map_norm = cv2.normalize(record["raw_error_map"], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        heatmap = cv2.applyColorMap(raw_map_norm, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted((record["image"] * 255).astype(np.uint8), 0.5, heatmap_rgb, 0.5, 0)

        axes[row, 0].imshow(record["image"])
        axes[row, 0].set_title(
            f"Image\nGT={record['label']} Pred={case['prediction']} Score={case['score']:.4f}"
        )
        axes[row, 1].imshow(record["output"])
        axes[row, 1].set_title("Reconstructed")
        axes[row, 2].imshow(record["blur_error_map"], cmap="hot")
        axes[row, 2].set_title("Blur Error Map")
        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title(os.path.basename(record["path"]))

        for col in range(4):
            axes[row, col].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
        ]
    )

    test_dataset = MVTecDataset(ROOT_DIR, CATEGORY, is_train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvAutoencoder().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    records = collect_results(model, test_loader, device)
    summary = summarize_scores(records)
    print_summary(summary)

    best_result = summary[0]
    print(f"Best score type: {best_result['name']}")
    plot_histogram(records, best_result)
    show_failure_cases(records, best_result, num_cases=3)
