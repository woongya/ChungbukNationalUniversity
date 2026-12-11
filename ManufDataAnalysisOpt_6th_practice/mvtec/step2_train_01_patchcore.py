import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from step0_config_01_patchcore import (
    BACKBONE_NAME,
    BATCH_SIZE,
    CATEGORY,
    CORESET_SAMPLING_RATIO,
    FEATURE_LAYERS,
    IMAGE_SIZE,
    NUM_NEIGHBORS,
    PATCHCORE_MODEL_PATH,
    PRETRAINED,
    ROOT_DIR,
)
from step0_model_01_patchcore import PatchCore
from step1_data_eda import MVTecDataset


if __name__ == "__main__":
    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
        ]
    )

    train_dataset = MVTecDataset(ROOT_DIR, CATEGORY, is_train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    model = PatchCore(
        backbone_name=BACKBONE_NAME,
        layers=FEATURE_LAYERS,
        coreset_sampling_ratio=CORESET_SAMPLING_RATIO,
        num_neighbors=NUM_NEIGHBORS,
        pretrained=PRETRAINED,
    )
    model.fit_memory_bank(train_loader, device)

    torch.save(model.state_dict(), PATCHCORE_MODEL_PATH)
    print(f"PatchCore memory bank saved: {PATCHCORE_MODEL_PATH}")
