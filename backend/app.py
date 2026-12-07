"""
Point d'entrée unifié CPU (Gradio + FastAPI).
- Aucune dépendance GPU / CUDA / ZeroGPU (`spaces`).
- Monte Gradio sur FastAPI avec `gr.mount_gradio_app(..., path="/")` afin que
  `/api/health`, `/api/classify`, `/api/walmart/forecast` et `/api/analysis`
  renvoient toujours du JSON directement sans être interceptés par l'UI Gradio.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import gradio as gr
import uvicorn
from PIL import Image

from cnn_gradcam import ClassificationIndisponible, SatelliteInferenceService
from main import DATA_DIR, WEIGHTS_DIR, app as fastapi_app, get_analysis_payload, init_services
from walmart_service import PrevisionIndisponible, WalmartForecastService

services = init_services(WEIGHTS_DIR, DATA_DIR)


def _data_url_to_pil(data_url: str) -> Image.Image | None:
    if not data_url or "," not in data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def gradio_classify(
    image: Image.Image | None,
    model_id: str,
) -> tuple[dict[str, float], str, Image.Image | None]:
    if image is None:
        raise gr.Error("Veuillez importer une image satellite.")
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    svc: SatelliteInferenceService = services["satellite"]
    try:
        res = svc.predict(buf.getvalue(), model_id=model_id)
    except ClassificationIndisponible as exc:
        raise gr.Error(str(exc)) from exc
    cam_img = _data_url_to_pil(res.get("gradcamBase64", ""))
    summary = f"Classe : {res['predictedClass']} ({res['confidence'] * 100:.1f} %) · {res.get('modelFile', model_id)}"
    return res["probabilities"], summary, cam_img


def gradio_walmart() -> dict[str, Any]:
    init_services(WEIGHTS_DIR, DATA_DIR)
    if "walmart" not in services:
        raise gr.Error(services.get("walmart_error", "Modèle Walmart indisponible."))
    svc: WalmartForecastService = services["walmart"]
    try:
        return svc.get_forecast()
    except PrevisionIndisponible as exc:
        raise gr.Error(str(exc)) from exc


def gradio_analysis() -> dict[str, Any]:
    init_services(WEIGHTS_DIR, DATA_DIR)
    return get_analysis_payload()


with gr.Blocks(title="Atlas & Signal — API PyTorch CPU") as demo:
    gr.Markdown("# Atlas & Signal — API PyTorch 100 % CPU")
    gr.Markdown(
        "Routes JSON FastAPI actives : `/api/health`, `/api/classify`, "
        "`/api/walmart/forecast` et `/api/analysis`."
    )

    with gr.Tab("Classification EuroSAT (CNN)"):
        with gr.Row():
            in_img = gr.Image(type="pil", label="Image satellite")
            in_model = gr.Dropdown(
                choices=[
                    ("CNN n°1 — CNN1_reference.pt (ReLU)", "cnn1"),
                    ("CNN n°2 — CNN2_GELU_focal.pt (GELU)", "cnn2"),
                    ("CNN n°3 — CNN3_LeakyReLU_SGD.pt (LeakyReLU)", "cnn3"),
                ],
                value="cnn2",
                label="Modèle CNN",
            )
        btn_cls = gr.Button("Classifier sur CPU")
        with gr.Row():
            out_probs = gr.Label(num_top_classes=4, label="Probabilités")
            out_cam = gr.Image(type="pil", label="Superposition Grad-CAM (64×64)")
        out_txt = gr.Textbox(label="Résultat")
        btn_cls.click(
            fn=gradio_classify,
            inputs=[in_img, in_model],
            outputs=[out_probs, out_txt, out_cam],
        )

    with gr.Tab("Prévision Walmart WMT (GARCH-LSTM)"):
        btn_wmt = gr.Button("Calculer prévision 20j sur CPU")
        out_wmt = gr.JSON(label="Réponse JSON")
        btn_wmt.click(fn=gradio_walmart, inputs=[], outputs=[out_wmt])

    with gr.Tab("Analyse MLflow"):
        btn_ana = gr.Button("Charger les métriques")
        out_ana = gr.JSON(label="Métriques")
        btn_ana.click(fn=gradio_analysis, inputs=[], outputs=[out_ana])


# FastAPI conserve la priorité sur /api/* et sert Gradio sur /
app = gr.mount_gradio_app(fastapi_app, demo, path="/")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
