import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from step0_config_03_student_teacher import (
    BACKBONE_NAME,
    BATCH_SIZE,
    CATEGORY,
    FEATURE_LAYERS,
    IMAGE_SIZE,
    MODEL_PATH,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    NUM_EPOCHS,
    ROOT_DIR,
    STUDENT_PRETRAINED,
    TEACHER_PRETRAINED,
)
from step0_model_03_student_teacher import StudentTeacherModel
from step1_data_eda import MVTecDataset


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

    model = StudentTeacherModel(
        backbone_name=BACKBONE_NAME,
        layers=FEATURE_LAYERS,
        teacher_pretrained=TEACHER_PRETRAINED,
        student_pretrained=STUDENT_PRETRAINED,
    ).to(device)
    optimizer = optim.Adam(model.student.parameters(), lr=1e-3)

    print("Start training Student-Teacher model...")
    model.train()
    model.teacher.eval()
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0.0
        for images, _, _ in train_loader:
            images = images.to(device)
            loss = model.compute_loss(images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}], Loss: {epoch_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")
