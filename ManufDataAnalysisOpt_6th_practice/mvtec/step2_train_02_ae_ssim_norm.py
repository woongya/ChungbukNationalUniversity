import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from step0_config_02_ae_ssim_norm import (
    BATCH_SIZE,
    CATEGORY,
    IMAGE_SIZE,
    MODEL_PATH,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    NUM_EPOCHS,
    ROOT_DIR,
)
from step0_model_00 import ConvAutoencoder
from step1_data_eda import MVTecDataset


class SSIMLoss(torch.nn.Module):
    def __init__(self, window_size=11, channel=3):
        super().__init__()
        self.window_size = window_size
        self.channel = channel
        self.register_buffer("window", self._create_window(window_size, channel))

    def _gaussian(self, window_size, sigma):
        coords = torch.arange(window_size, dtype=torch.float32)
        coords -= window_size // 2
        gaussian = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        return gaussian / gaussian.sum()

    def _create_window(self, window_size, channel):
        kernel_1d = self._gaussian(window_size, 1.5).unsqueeze(1)
        kernel_2d = kernel_1d @ kernel_1d.t()
        window = kernel_2d.unsqueeze(0).unsqueeze(0)
        return window.expand(channel, 1, window_size, window_size).contiguous()

    def forward(self, prediction, target):
        channel = prediction.size(1)
        if channel != self.channel:
            self.channel = channel
            self.window = self._create_window(self.window_size, channel).to(prediction.device)

        window = self.window.to(prediction.device, dtype=prediction.dtype)
        padding = self.window_size // 2

        mu_pred = torch.nn.functional.conv2d(prediction, window, padding=padding, groups=channel)
        mu_target = torch.nn.functional.conv2d(target, window, padding=padding, groups=channel)

        mu_pred_sq = mu_pred.pow(2)
        mu_target_sq = mu_target.pow(2)
        mu_pred_target = mu_pred * mu_target

        sigma_pred = torch.nn.functional.conv2d(prediction * prediction, window, padding=padding, groups=channel) - mu_pred_sq
        sigma_target = torch.nn.functional.conv2d(target * target, window, padding=padding, groups=channel) - mu_target_sq
        sigma_pred_target = (
            torch.nn.functional.conv2d(prediction * target, window, padding=padding, groups=channel) - mu_pred_target
        )

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        ssim_map = ((2 * mu_pred_target + c1) * (2 * sigma_pred_target + c2)) / (
            (mu_pred_sq + mu_target_sq + c1) * (sigma_pred + sigma_target + c2)
        )
        return 1 - ssim_map.mean()


def denormalize(images, mean, std):
    mean_tensor = torch.tensor(mean, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
    std_tensor = torch.tensor(std, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
    return torch.clamp(images * std_tensor + mean_tensor, 0.0, 1.0)


if __name__ == "__main__":
    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )

    train_dataset = MVTecDataset(ROOT_DIR, CATEGORY, is_train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    model = ConvAutoencoder().to(device)
    criterion = SSIMLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print("Start training with Normalize + SSIM loss...")
    model.train()
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0.0
        for images, _, _ in train_loader:
            images = images.to(device)
            targets = denormalize(images, NORMALIZE_MEAN, NORMALIZE_STD)
            outputs = model(images)
            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}], Loss: {epoch_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")
