import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class StudentTeacherModel(nn.Module):
    def __init__(
        self,
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        teacher_pretrained=False,
        student_pretrained=False,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = list(layers)

        self.teacher = self._build_backbone(backbone_name, teacher_pretrained)
        self.student = self._build_backbone(backbone_name, student_pretrained)

        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

        self._teacher_features = {}
        self._student_features = {}
        self._hook_handles = []
        self._register_hooks(self.teacher, self._teacher_features, "teacher")
        self._register_hooks(self.student, self._student_features, "student")

    def _build_backbone(self, backbone_name, pretrained):
        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            return models.resnet18(weights=weights)
        if backbone_name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            return models.resnet34(weights=weights)
        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            return models.resnet50(weights=weights)

        backbone_fn = getattr(models, backbone_name, None)
        if backbone_fn is None:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        try:
            return backbone_fn(weights=None)
        except TypeError:
            return backbone_fn(pretrained=False)

    def _register_hooks(self, backbone, storage, prefix):
        modules = dict(backbone.named_modules())
        for layer_name in self.layers:
            if layer_name not in modules:
                raise ValueError(f"Layer '{layer_name}' not found in backbone '{self.backbone_name}'")

            def hook(_, __, output, key=layer_name, target=storage):
                target[key] = output

            handle = modules[layer_name].register_forward_hook(hook)
            self._hook_handles.append((prefix, handle))

    def _extract_features(self, x):
        self._teacher_features.clear()
        self._student_features.clear()

        with torch.no_grad():
            _ = self.teacher(x)
        _ = self.student(x)

        teacher_features = [self._teacher_features[layer_name] for layer_name in self.layers]
        student_features = [self._student_features[layer_name] for layer_name in self.layers]
        return teacher_features, student_features

    def compute_loss(self, x):
        teacher_features, student_features = self._extract_features(x)
        loss = 0.0
        for teacher_feature, student_feature in zip(teacher_features, student_features):
            loss = loss + F.mse_loss(student_feature, teacher_feature.detach())
        return loss

    def forward(self, x):
        teacher_features, student_features = self._extract_features(x)

        anomaly_maps = []
        target_size = x.shape[-2:]
        for teacher_feature, student_feature in zip(teacher_features, student_features):
            feature_diff = (teacher_feature.detach() - student_feature) ** 2
            feature_map = feature_diff.mean(dim=1, keepdim=True)
            feature_map = F.interpolate(feature_map, size=target_size, mode="bilinear", align_corners=False)
            anomaly_maps.append(feature_map)

        anomaly_map = torch.stack(anomaly_maps, dim=0).sum(dim=0)
        anomaly_score = anomaly_map.flatten(1).amax(dim=1)

        return {
            "anomaly_map": anomaly_map,
            "anomaly_score": anomaly_score,
        }
