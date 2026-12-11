import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from step0_config_04_ae_ssim_mse import (
    BATCH_SIZE,
    CATEGORY,
    IMAGE_SIZE,
    MODEL_PATH,
    NUM_EPOCHS,
    ROOT_DIR,
)
from step0_model_04_ae_ssim_mse import ConvAutoencoder, SSIMMSELoss
from step1_data_eda import MVTecDataset


if __name__ == "__main__":
    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
        ]
    )

    train_dataset = MVTecDataset(ROOT_DIR, CATEGORY, is_train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    model = ConvAutoencoder().to(device)
    criterion = SSIMMSELoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print("Start training with SSIM + 0.1*MSE loss...")
    model.train()
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0.0
        for images, _, _ in train_loader:
            images = images.to(device)
            outputs = model(images)
            loss = criterion(outputs, images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}], Loss: {epoch_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")
