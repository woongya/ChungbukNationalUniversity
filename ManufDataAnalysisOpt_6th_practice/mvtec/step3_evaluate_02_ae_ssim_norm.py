import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from step0_config_02_ae_ssim_norm import CATEGORY, IMAGE_SIZE, MODEL_PATH, NORMALIZE_MEAN, NORMALIZE_STD, ROOT_DIR
from step0_model_00 import ConvAutoencoder
from step1_data_eda import MVTecDataset


def denormalize(images, mean, std):
    mean_tensor = torch.tensor(mean, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
    std_tensor = torch.tensor(std, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
    return torch.clamp(images * std_tensor + mean_tensor, 0.0, 1.0)


def evaluate_performance(model, test_loader, device):
    model.eval()
    y_true = []
    y_scores = []

    print("Evaluating full test set...")
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(device)
            raw_images = denormalize(images, NORMALIZE_MEAN, NORMALIZE_STD)
            outputs = model(images)

            error = torch.mean((raw_images - outputs) ** 2, dim=1)
            error_map = error.squeeze().cpu().numpy()
            error_map = cv2.GaussianBlur(error_map, (15, 15), 0)

            anomaly_score = np.max(error_map)

            y_scores.append(anomaly_score)
            y_true.append(labels.item())

    auroc = roc_auc_score(y_true, y_scores)

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    precisions_for_thresholds = precisions[:-1]
    recalls_for_thresholds = recalls[:-1]
    f1_scores = (2 * precisions_for_thresholds * recalls_for_thresholds) / (
        precisions_for_thresholds + recalls_for_thresholds + 1e-8
    )
    best_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_idx]
    best_threshold = thresholds[best_idx]

    print("-" * 40)
    print("[Evaluation]")
    print(f"AUROC Score       : {auroc:.4f}")
    print(f"Best F1-Score     : {best_f1:.4f}")
    print(f"Optimal Threshold : {best_threshold:.4f}")
    print("-" * 40)

    return best_threshold


def visualize_anomaly(model, test_loader, device, threshold, num_samples=3):
    model.eval()
    samples_shown = 0

    print(f"\nVisualizing anomalies with threshold {threshold:.4f}")
    with torch.no_grad():
        for images, labels, _ in test_loader:
            if labels.item() == 0:
                continue

            images = images.to(device)
            raw_images = denormalize(images, NORMALIZE_MEAN, NORMALIZE_STD)
            outputs = model(images)

            error = torch.mean((raw_images - outputs) ** 2, dim=1)
            error_map = error.squeeze().cpu().numpy()
            error_map = cv2.GaussianBlur(error_map, (15, 15), 0)

            anomaly_score = np.max(error_map)
            prediction = "NG (Defect)" if anomaly_score >= threshold else "OK (Normal)"

            error_map_norm = cv2.normalize(error_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            heatmap = cv2.applyColorMap(error_map_norm, cv2.COLORMAP_JET)

            img_np = raw_images.squeeze().cpu().permute(1, 2, 0).numpy()
            out_np = outputs.squeeze().cpu().permute(1, 2, 0).numpy()

            heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted((img_np * 255).astype(np.uint8), 0.5, heatmap_rgb, 0.5, 0)

            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(img_np)
            axes[0].set_title(f"Original\nScore: {anomaly_score:.4f} -> {prediction}")
            axes[1].imshow(out_np)
            axes[1].set_title("Reconstructed")
            axes[2].imshow(error_map, cmap="hot")
            axes[2].set_title("Error Map")
            axes[3].imshow(overlay)
            axes[3].set_title("Overlay Heatmap")

            for ax in axes:
                ax.axis("off")
            plt.show()

            samples_shown += 1
            if samples_shown >= num_samples:
                break


if __name__ == "__main__":
    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )

    test_dataset = MVTecDataset(ROOT_DIR, CATEGORY, is_train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvAutoencoder().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    optimal_thresh = evaluate_performance(model, test_loader, device)
    visualize_anomaly(model, test_loader, device, optimal_thresh, num_samples=3)
