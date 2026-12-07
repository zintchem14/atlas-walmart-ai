"""
Module Vision Satellite CPU (EuroSAT 4 classes) :
- Architecture exacte du notebook (`CNN`, 110 724 paramètres, 3 blocs convolutifs + classifieur adaptatif)
- Charge les 3 CNN PyTorch sur CPU (`CNN1_reference.pt`, `CNN2_GELU_focal.pt`, `CNN3_LeakyReLU_SGD.pt`)
- Normalisation issue de `eurosat_config.json` (défaut : MOYENNE=[0.32, 0.36, 0.40], ECART_TYPE=[0.18, 0.12, 0.09])
- Calcule les probabilités softmax et la carte de saillance Grad-CAM sur le bloc 3 (`features[10]`)
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DEFAULT_CLASSES = ["PermanentCrop", "Residential", "River", "SeaLake"]
DEFAULT_MOYENNE = [0.32, 0.36, 0.40]
DEFAULT_ECART_TYPE = [0.18, 0.12, 0.09]

# Export conservé pour compatibilité d'import
CLASSES = list(DEFAULT_CLASSES)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "cnn1": {
        "filenames": ("CNN1_reference.pt", "modele_cnn1.pt", "CNN1.pt"),
        "activation": "relu",
        "label": "CNN n°1 (Référence)",
        "details": "ReLU · CrossEntropyLoss · AdamW",
    },
    "cnn2": {
        "filenames": ("CNN2_GELU_focal.pt", "modele_cnn2.pt", "CNN2.pt"),
        "activation": "gelu",
        "label": "CNN n°2 (GELU + Focal)",
        "details": "GELU · Focal Loss (γ=2) · AdamW",
    },
    "cnn3": {
        "filenames": ("CNN3_LeakyReLU_SGD.pt", "modele_cnn3.pt", "CNN3.pt"),
        "activation": "leakyrelu",
        "label": "CNN n°3 (LeakyReLU + SGD)",
        "details": "LeakyReLU(0,1) · Label Smoothing · SGD Nesterov",
    },
}


class ClassificationIndisponible(RuntimeError):
    """Levée lorsque les poids ou la configuration d'un CNN demandé sont absents ou incompatibles."""


def _make_activation(name: str) -> nn.Module:
    key = name.lower().replace("_", "")
    if key == "gelu":
        return nn.GELU()
    if key == "leakyrelu":
        # Pas d'inplace=True afin de préserver les gradients du hook Grad-CAM
        return nn.LeakyReLU(0.1)
    return nn.ReLU()


class CNN(nn.Module):
    """Architecture EuroSAT du notebook (110 724 paramètres pour filtres=(32, 64, 128), n_classes=4)."""

    def __init__(
        self,
        k: int = 3,
        filtres: tuple[int, int, int] = (32, 64, 128),
        dropout: float = 0.3,
        n_classes: int = 4,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        couches: list[nn.Module] = []
        c_in = 3
        for f in filtres:
            couches += [
                nn.Conv2d(c_in, f, k, padding=k // 2),
                nn.BatchNorm2d(f),
                _make_activation(activation),
                nn.MaxPool2d(2),
            ]
            c_in = f
        self.features = nn.Sequential(*couches)
        self.classifieur = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(filtres[-1], 128),
            _make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifieur(self.features(x))


# Alias rétrocompatible
EuroSATCNN = CNN


class GradCAM:
    """Extraction Grad-CAM sur la sortie d'activation du dernier bloc convolutif (`features[10]`)."""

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
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            tensor = x.clone().detach().requires_grad_(True)
            logits = self.model(tensor)
            score = logits[:, class_idx].sum()
            score.backward()

        if self.activations is None or self.gradients is None:
            return np.zeros((64, 64), dtype=np.float32)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)
        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np


def _unwrap_state_dict(raw_obj: Any) -> dict[str, Any]:
    if isinstance(raw_obj, dict):
        for wrapper_key in ("model_state_dict", "state_dict"):
            if wrapper_key in raw_obj and isinstance(raw_obj[wrapper_key], dict):
                raw_obj = raw_obj[wrapper_key]
                break
        return {
            (k.replace("classifier.", "classifieur.") if k.startswith("classifier.") else k): v
            for k, v in raw_obj.items()
        }
    raise ValueError("Format de checkpoint non reconnu (state_dict attendu).")


class SatelliteInferenceService:
    def __init__(self, weights_dir: Path) -> None:
        self.weights_dir = Path(weights_dir)
        self.device = torch.device("cpu")
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

        cfg_path = self.weights_dir / "eurosat_config.json"
        self.config_loaded = cfg_path.exists()
        if self.config_loaded:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.classes: list[str] = list(cfg.get("classes", DEFAULT_CLASSES))
            self.mean: list[float] = [float(v) for v in cfg.get("moyenne", DEFAULT_MOYENNE)]
            self.std: list[float] = [float(v) for v in cfg.get("ecart_type", DEFAULT_ECART_TYPE)]
        else:
            self.classes = list(DEFAULT_CLASSES)
            self.mean = list(DEFAULT_MOYENNE)
            self.std = list(DEFAULT_ECART_TYPE)

        self.models: dict[str, CNN] = {}
        self.gradcams: dict[str, GradCAM] = {}
        self.loaded_files: dict[str, str | None] = {}
        self.load_errors: dict[str, str | None] = {}

        for model_id, spec in MODEL_SPECS.items():
            chosen_path: Path | None = None
            for fname in spec["filenames"]:
                candidate = self.weights_dir / fname
                if candidate.exists():
                    chosen_path = candidate
                    break

            if chosen_path is None:
                expected = " ou ".join(spec["filenames"])
                self.loaded_files[model_id] = None
                self.load_errors[model_id] = f"Fichier poids introuvable dans weights/ ({expected})."
                continue

            try:
                model = CNN(
                    k=3,
                    filtres=(32, 64, 128),
                    dropout=0.3,
                    n_classes=len(self.classes),
                    activation=spec["activation"],
                ).to(self.device)
                raw_state = torch.load(chosen_path, map_location="cpu", weights_only=True)
                state = _unwrap_state_dict(raw_state)
                model.load_state_dict(state, strict=True)
                model.eval()
                # Bloc 3 activation (16x16 avant MaxPool2d(2) à l'index 11)
                target_layer = model.features[10]
                self.models[model_id] = model
                self.gradcams[model_id] = GradCAM(model, target_layer)
                self.loaded_files[model_id] = chosen_path.name
                self.load_errors[model_id] = None
            except Exception as exc:
                self.loaded_files[model_id] = chosen_path.name
                self.load_errors[model_id] = f"Échec du chargement strict de {chosen_path.name} : {exc}"

    def get_status(self) -> dict[str, Any]:
        return {
            "device": "cpu",
            "configLoaded": self.config_loaded,
            "classes": self.classes,
            "mean": self.mean,
            "std": self.std,
            "models": {
                mid: {
                    "loaded": mid in self.models,
                    "file": self.loaded_files.get(mid),
                    "expectedFiles": list(MODEL_SPECS[mid]["filenames"]),
                    "error": self.load_errors.get(mid),
                }
                for mid in MODEL_SPECS
            },
        }

    def preprocess(self, raw_bytes: bytes) -> tuple[Image.Image, torch.Tensor]:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        resized = img.resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array(self.mean, dtype=np.float32)
        std = np.array(self.std, dtype=np.float32)
        norm = (arr - mean) / std
        tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return resized, tensor

    def predict(self, raw_bytes: bytes, model_id: str = "cnn2") -> dict[str, Any]:
        if model_id not in MODEL_SPECS:
            raise ClassificationIndisponible(f"Modèle inconnu : {model_id}. Valeurs attendues : cnn1, cnn2, cnn3.")
        if model_id not in self.models:
            err = self.load_errors.get(model_id) or "Poids non chargés."
            raise ClassificationIndisponible(f"{MODEL_SPECS[model_id]['label']} indisponible : {err}")

        model = self.models[model_id]
        resized, tensor = self.preprocess(raw_bytes)

        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        # Calcul Grad-CAM sur CPU
        cam = self.gradcams[model_id].generate(tensor, pred_idx)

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

        prob_dict = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)}
        river_crop_confusion = (
            (pred_class in ("River", "PermanentCrop") and confidence < 0.78)
            or (
                "River" in prob_dict
                and "PermanentCrop" in prob_dict
                and abs(prob_dict["River"] - prob_dict["PermanentCrop"]) < 0.25
            )
        )

        return {
            "modelId": model_id,
            "modelFile": self.loaded_files.get(model_id),
            "predictedClass": pred_class,
            "confidence": round(confidence, 4),
            "probabilities": prob_dict,
            "lowConfidenceAlert": confidence < 0.72 or river_crop_confusion,
            "riverCropConfusion": river_crop_confusion,
            "gradcamBase64": f"data:image/png;base64,{gradcam_b64}",
            "gradcamGrid": np.round(cam, 3).tolist(),
            "source": "fastapi-cpu",
        }
