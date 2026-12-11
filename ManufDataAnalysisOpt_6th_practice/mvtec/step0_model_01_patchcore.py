import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PatchCore(nn.Module):
    def __init__(
        self,
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        coreset_sampling_ratio=0.1,
        num_neighbors=1,
        pretrained=False,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = list(layers)
        self.coreset_sampling_ratio = coreset_sampling_ratio
        self.num_neighbors = num_neighbors

        self.backbone = self._build_backbone(backbone_name, pretrained)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        self._feature_maps = {}
        self._hook_handles = []
        self._register_hooks()

        self.register_buffer("memory_bank", torch.empty(0, 0), persistent=True)
        self.embedding_dim = None

    def _build_backbone(self, backbone_name, pretrained):
        if not hasattr(models, backbone_name):
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        backbone_fn = getattr(models, backbone_name)
        try:
            if pretrained:
                weight_enum = getattr(models, f"{backbone_name.capitalize()}_Weights", None)
                if weight_enum is not None:
                    return backbone_fn(weights=weight_enum.DEFAULT)
            return backbone_fn(weights=None)
        except TypeError:
            return backbone_fn(pretrained=pretrained)

    def _register_hooks(self):
        modules = dict(self.backbone.named_modules())
        for layer_name in self.layers:
            if layer_name not in modules:
                raise ValueError(f"Layer '{layer_name}' not found in backbone '{self.backbone_name}'")

            handle = modules[layer_name].register_forward_hook(self._make_hook(layer_name))
            self._hook_handles.append(handle)

    def _make_hook(self, layer_name):
        def hook(_, __, output):
            self._feature_maps[layer_name] = output

        return hook

    def _extract_embeddings(self, x):
        self._feature_maps.clear()
        _ = self.backbone(x)

        base_feature = self._feature_maps[self.layers[0]]
        target_size = base_feature.shape[-2:]

        resized_features = []
        for layer_name in self.layers:
            feature = self._feature_maps[layer_name]
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            resized_features.append(feature)

        embedding_map = torch.cat(resized_features, dim=1)
        b, _, h, w = embedding_map.shape
        embeddings = embedding_map.permute(0, 2, 3, 1).reshape(b, h * w, -1)
        return embeddings, (h, w)

    def _subsample_embeddings(self, embeddings):
        if embeddings.numel() == 0:
            return embeddings

        num_embeddings = embeddings.shape[0]
        keep_count = max(1, int(num_embeddings * self.coreset_sampling_ratio))
        if keep_count >= num_embeddings:
            return embeddings

        indices = torch.randperm(num_embeddings, device=embeddings.device)[:keep_count]
        return embeddings[indices]

    def fit_memory_bank(self, data_loader, device):
        self.to(device)
        self.eval()

        collected_embeddings = []
        with torch.no_grad():
            for batch in data_loader:
                images = batch[0] if isinstance(batch, (list, tuple)) else batch
                images = images.to(device)
                embeddings, _ = self._extract_embeddings(images)
                collected_embeddings.append(embeddings.reshape(-1, embeddings.shape[-1]))

        if not collected_embeddings:
            raise ValueError("No embeddings were collected. Check the train dataloader.")

        memory_bank = torch.cat(collected_embeddings, dim=0)
        memory_bank = self._subsample_embeddings(memory_bank)

        self.embedding_dim = memory_bank.shape[1]
        self.memory_bank = memory_bank.detach()
        return self

    def fit(self, data_loader, device):
        return self.fit_memory_bank(data_loader, device)

    def load_state_dict(self, state_dict, strict=True):
        memory_bank = state_dict.get("memory_bank")
        if memory_bank is not None:
            self.memory_bank = memory_bank.detach().clone()
            self.embedding_dim = memory_bank.shape[1] if memory_bank.ndim == 2 else None

        return super().load_state_dict(state_dict, strict=strict)

    def forward(self, x):
        if self.memory_bank.numel() == 0:
            raise RuntimeError("Memory bank is empty. Run fit_memory_bank() before calling forward().")

        embeddings, spatial_size = self._extract_embeddings(x)
        distances = torch.cdist(embeddings, self.memory_bank)
        nearest_distances, _ = torch.topk(
            distances,
            k=min(self.num_neighbors, self.memory_bank.shape[0]),
            largest=False,
            dim=-1,
        )
        patch_scores = nearest_distances.mean(dim=-1)

        anomaly_map = patch_scores.view(x.shape[0], 1, spatial_size[0], spatial_size[1])
        anomaly_map = F.interpolate(
            anomaly_map,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        anomaly_score = anomaly_map.flatten(1).max(dim=1).values

        return {
            "anomaly_map": anomaly_map,
            "anomaly_score": anomaly_score,
        }

    def predict(self, x):
        return self.forward(x)
