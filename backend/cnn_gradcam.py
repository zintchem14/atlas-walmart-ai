"""
Module Vision Satellite (EuroSAT 4 classes) :
- Charge les 3 CNN PyTorch (CNN n°1, CNN n°2 GELU + Focal Loss + AdamW, CNN n°3 LeakyReLU + Label Smoothing + SGD)
- Redimensionne automatiquement toute image entrante en 64x64
- Calcule les probabilités softmax et la carte de saillance Grad-CAM sur la dernière couche convolutive
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CLASSES = ["PermanentCrop", "Residential", "River", "SeaLake"]

EUROSAT_MEAN = [0.485, 0.456, 0.406]
EUROSAT_STD = [0.229, 0.224, 0.225]


class EuroSATCNN(nn.Module):
    """Architecture CNN modulable supportant ReLU, GELU et LeakyReLU."""

    def __init__(self, activation: str = "relu", num_classes: int = 4) -> None:
        super().__init__()
        act_layer: type[nn.Module]
        if activation == "gelu":
            act_layer = nn.GELU
        elif activation == "leaky_relu":
            act_layer = lambda: nn.LeakyReLU(0.1, inplace=True)  # type: ignore[assignment]
        else:
            act_layer = lambda: nn.ReLU(inplace=True)  # type: ignore[assignment]

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            act_layer(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            act_layer(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            act_layer(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            act_layer(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            act_layer(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class GradCAM:
    """Extraction Grad-CAM sur la dernière couche Conv2d."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        self.gradients = grad_out[0].detach()

    def generate(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        logits = self.model(x)
        score = logits[:, class_idx].sum()
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np


class SatelliteInferenceService:
    def __init__(self, weights_dir: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models: dict[str, EuroSATCNN] = {}
        self.gradcams: dict[str, GradCAM] = {}

        specs = {
            "cnn1": ("modele_cnn1.pt", "relu"),
            "cnn2": ("modele_cnn2.pt", "gelu"),
            "cnn3": ("modele_cnn3.pt", "leaky_relu"),
        }
        for model_id, (filename, act) in specs.items():
            model = EuroSATCNN(activation=act).to(self.device)
            weight_path = weights_dir / filename
            if weight_path.exists():
                state = torch.load(weight_path, map_location=self.device, weights_only=True)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                model.load_state_dict(state)
            model.eval()
            target_conv = model.features[-3]  # Dernière couche Conv2d avant BatchNorm/Activation
            self.models[model_id] = model
            self.gradcams[model_id] = GradCAM(model, target_conv)

    def preprocess(self, raw_bytes: bytes) -> tuple[Image.Image, torch.Tensor]:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        resized = img.resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array(EUROSAT_MEAN, dtype=np.float32)
        std = np.array(EUROSAT_STD, dtype=np.float32)
        norm = (arr - mean) / std
        tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return resized, tensor

    def predict(self, raw_bytes: bytes, model_id: str = "cnn2") -> dict[str, Any]:
        if model_id not in self.models:
            model_id = "cnn2"
        model = self.models[model_id]
        resized, tensor = self.preprocess(raw_bytes)

        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])

        # Grad-CAM nécessite le graphe de gradient
        tensor_req = tensor.clone().detach().requires_grad_(True)
        cam = self.gradcams[model_id].generate(tensor_req, pred_idx)

        # Génération de la superposition Grad-CAM rouge sur l'image 64x64
        base = np.asarray(resized, dtype=np.float32)
        heatmap = np.zeros_like(base)
        heatmap[:, :, 0] = 255.0 * cam
        heatmap[:, :, 1] = 64.0 * np.clip(cam - 0.5, 0.0, 1.0)
        alpha = (0.65 * cam)[:, :, None]
        overlay = np.clip(base * (1.0 - alpha) + heatmap * alpha, 0, 255).astype(np.uint8)

        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        gradcam_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        prob_dict = {cls: round(float(p), 4) for cls, p in zip(CLASSES, probs)}
        river_crop_confusion = (
            (pred_class in ("River", "PermanentCrop") and confidence < 0.78)
            or abs(prob_dict["River"] - prob_dict["PermanentCrop"]) < 0.25
        )

        return {
            "modelId": model_id,
            "predictedClass": pred_class,
            "confidence": round(confidence, 4),
            "probabilities": prob_dict,
            "lowConfidenceAlert": confidence < 0.72 or river_crop_confusion,
            "riverCropConfusion": river_crop_confusion,
            "gradcamBase64": f"data:image/png;base64,{gradcam_b64}",
            "gradcamGrid": np.round(cam, 3).tolist(),
        }
