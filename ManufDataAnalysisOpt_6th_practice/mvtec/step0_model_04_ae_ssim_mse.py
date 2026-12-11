import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class SSIMMSELoss(nn.Module):
    def __init__(self, window_size=11, channel=3, mse_weight=0.1):
        super().__init__()
        self.window_size = window_size
        self.channel = channel
        self.mse_weight = mse_weight
        self.mse = nn.MSELoss()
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

    def _ssim(self, prediction, target):
        channel = prediction.size(1)
        if channel != self.channel:
            self.channel = channel
            self.window = self._create_window(self.window_size, channel).to(prediction.device)

        window = self.window.to(prediction.device, dtype=prediction.dtype)
        padding = self.window_size // 2

        mu_pred = F.conv2d(prediction, window, padding=padding, groups=channel)
        mu_target = F.conv2d(target, window, padding=padding, groups=channel)

        mu_pred_sq = mu_pred.pow(2)
        mu_target_sq = mu_target.pow(2)
        mu_pred_target = mu_pred * mu_target

        sigma_pred = F.conv2d(prediction * prediction, window, padding=padding, groups=channel) - mu_pred_sq
        sigma_target = F.conv2d(target * target, window, padding=padding, groups=channel) - mu_target_sq
        sigma_pred_target = F.conv2d(prediction * target, window, padding=padding, groups=channel) - mu_pred_target

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        ssim_map = ((2 * mu_pred_target + c1) * (2 * sigma_pred_target + c2)) / (
            (mu_pred_sq + mu_target_sq + c1) * (sigma_pred + sigma_target + c2)
        )
        return ssim_map.mean()

    def forward(self, prediction, target):
        ssim_term = 1 - self._ssim(prediction, target)
        mse_term = self.mse(prediction, target)
        return ssim_term + self.mse_weight * mse_term
