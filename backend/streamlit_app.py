"""
Application Streamlit 100 % CPU — Atlas & Signal
- Vision Satellite (EuroSAT 4 classes · CNN1/CNN2/CNN3 · Grad-CAM)
- Prévision d'amplitude boursière Walmart WMT à 20 jours (GARCH-LSTM)
- Analyse expérimentale MLflow (notebooks EuroSAT & Walmart)

Déploiement direct sur Streamlit Community Cloud (CPU gratuit, sans GPU) :
Main file path : `backend/streamlit_app.py`
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageFilter

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from cnn_gradcam import ClassificationIndisponible, MODEL_SPECS, SatelliteInferenceService
from main import get_analysis_payload
from walmart_service import PrevisionIndisponible, WalmartForecastService

WEIGHTS_DIR = BASE_DIR / "weights"
DATA_DIR = BASE_DIR / "data"
SAMPLES_DIR = BASE_DIR.parent / "src" / "assets" / "images"

SAMPLE_IMAGES: dict[str, Path] = {
    "River": SAMPLES_DIR / "sat_river_1796154562938.jpg",
    "PermanentCrop": SAMPLES_DIR / "sat_permanent_crop_1796154562549.jpg",
    "Residential": SAMPLES_DIR / "sat_residential_1796154562643.jpg",
    "SeaLake": SAMPLES_DIR / "sat_sealake_1796154563935.jpg",
}

CLASS_FR_DESC: dict[str, str] = {
    "PermanentCrop": "Cultures permanentes (vergers, vignobles)",
    "Residential": "Zone résidentielle dense (bâti & voirie)",
    "River": "Cours d’eau et berges ripisylves",
    "SeaLake": "Étendue d’eau libre (mer ou lac)",
}


st.set_page_config(
    page_title="Atlas & Signal — EuroSAT CNN & Walmart GARCH-LSTM",
    page_icon="🛰️",
    layout="wide",
)


@st.cache_resource(show_spinner="Chargement des modèles PyTorch sur CPU…")
def load_services() -> tuple[SatelliteInferenceService, WalmartForecastService | None, str | None]:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sat_service = SatelliteInferenceService(WEIGHTS_DIR)
    wmt_service: WalmartForecastService | None = None
    wmt_error: str | None = None
    try:
        wmt_service = WalmartForecastService(WEIGHTS_DIR, DATA_DIR)
    except PrevisionIndisponible as exc:
        wmt_error = str(exc)
    return sat_service, wmt_service, wmt_error


@st.cache_data(ttl=1800, show_spinner="Calcul de la prévision Walmart WMT (yfinance + GARCH-LSTM)…")
def cached_walmart_forecast(_version: int = 1) -> dict[str, Any]:
    _, wmt_service, wmt_error = load_services()
    if wmt_service is None:
        raise PrevisionIndisponible(wmt_error or "Service Walmart non initialisé.")
    return wmt_service.get_forecast()


def apply_perturbation(pil_img: Image.Image, mode: str) -> Image.Image:
    img = pil_img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    if mode == "Flou 3×3":
        return img.filter(ImageFilter.GaussianBlur(radius=1.1))
    if mode == "Bruit gaussien σ=0,06":
        rng = np.random.default_rng(42)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        noisy = np.clip(arr + rng.normal(0.0, 0.06, size=arr.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8))
    return img


def blend_gradcam_overlay(resized_img: Image.Image, cam_grid: list[list[float]], opacity: float) -> Image.Image:
    base = np.asarray(resized_img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    cam = np.asarray(cam_grid, dtype=np.float32)
    heatmap = np.zeros_like(base)
    heatmap[:, :, 0] = 255.0 * cam
    heatmap[:, :, 1] = 64.0 * np.clip(cam - 0.5, 0.0, 1.0)
    alpha = (opacity * cam)[:, :, None]
    overlay = np.clip(base * (1.0 - alpha) + heatmap * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay).resize((256, 256), Image.Resampling.NEAREST)


def build_walmart_plotly(data: dict[str, Any]) -> go.Figure:
    hist_df = pd.DataFrame(data["history"])
    fc_df = pd.DataFrame(data["forecast"])

    fig = go.Figure()

    # Raccord entre le dernier point historique et le premier jour de prévision
    last_hist_date = hist_df["date"].iloc[-1]
    last_price = float(data["lastPrice"])
    band_dates = [last_hist_date] + fc_df["date"].tolist()
    upper_vals = [last_price] + fc_df["upper80"].tolist()
    lower_vals = [last_price] + fc_df["lower80"].tolist()
    central_vals = [last_price] + fc_df["central"].tolist()

    # Bande rose à 80 %
    fig.add_trace(
        go.Scatter(
            x=band_dates + band_dates[::-1],
            y=upper_vals + lower_vals[::-1],
            fill="toself",
            fillcolor="rgba(225, 29, 72, 0.16)",
            line={"color": "rgba(225, 29, 72, 0)"},
            hoverinfo="skip",
            name="Bande d'amplitude 80 %",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=band_dates,
            y=upper_vals,
            mode="lines",
            line={"color": "#E11D48", "width": 1.3, "dash": "dot"},
            name="Borne haute 80 %",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=band_dates,
            y=lower_vals,
            mode="lines",
            line={"color": "#E11D48", "width": 1.3, "dash": "dot"},
            name="Borne basse 80 %",
        )
    )

    # Historique 6 mois
    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=hist_df["close"],
            mode="lines",
            line={"color": "#0F172A", "width": 2.2},
            name="Cours clôture WMT (6 mois)",
        )
    )

    # Repère central plat (modèle d'amplitude sans prédiction directionnelle)
    fig.add_trace(
        go.Scatter(
            x=band_dates,
            y=central_vals,
            mode="lines",
            line={"color": "#DC2626", "width": 2.0, "dash": "dash"},
            name="Repère central plat (dernier cours)",
        )
    )

    fig.add_vline(x=last_hist_date, line_width=1, line_dash="dash", line_color="#94A3B8")
    fig.update_layout(
        height=430,
        margin={"l": 16, "r": 16, "t": 24, "b": 16},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        yaxis_title="Cours WMT ($)",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


# --- Chargement unique des services PyTorch sur CPU ---
sat_service, wmt_service, wmt_init_error = load_services()
sat_status = sat_service.get_status()

st.title("Atlas & Signal — Plateforme d’inférence PyTorch (CPU)")
st.caption("Classification d’images satellites EuroSAT (3 CNN + Grad-CAM) · Prévision d’amplitude Walmart WMT (GARCH-LSTM) · Synthèse MLflow")

tab_home, tab_vision, tab_walmart, tab_analysis = st.tabs(
    [
        "Accueil & État",
        "Vision Satellite (CNN & Grad-CAM)",
        "Bourse Walmart (GARCH-LSTM)",
        "Analyse MLflow",
    ]
)

# ================= TAB 1 : ACCUEIL =================
with tab_home:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Vision Satellite EuroSAT (4 classes)")
        st.write(
            "Trois architectures CNN (`110 724` paramètres, 3 blocs convolutifs `32→64→128`) "
            "entraînées sur `PermanentCrop`, `Residential`, `River` et `SeaLake` en `64×64 px`."
        )
        st.metric("Meilleur modèle (CNN n°2 · GELU + Focal + AdamW)", "98,48 %")
        for mid, info in sat_status["models"].items():
            if info["loaded"]:
                st.success(f"{MODEL_SPECS[mid]['label']} chargé : `{info['file']}`")
            else:
                st.warning(f"{MODEL_SPECS[mid]['label']} non trouvé (`{info['expectedFiles'][0]}` attendu dans `backend/weights/`)")

    with c2:
        st.subheader("2. Bourse Walmart WMT (GARCH-LSTM)")
        st.write(
            "Modèle d’amplitude probabiliste (`best_lstm_prob2.pth`, 24 variables dont `GARCH_logvol`) "
            "calculant une bande d’incertitude à 80 % autour du dernier cours de clôture."
        )
        if wmt_service is not None:
            st.success(f"Modèle Walmart chargé sur CPU (`best_lstm_prob2.pth` + `walmart_config.json`)")
        else:
            st.warning(f"Modèle Walmart indisponible : {wmt_init_error}")

    st.info(
        "Placez vos fichiers exportés dans `backend/weights/` : "
        "`CNN1_reference.pt`, `CNN2_GELU_focal.pt`, `CNN3_LeakyReLU_SGD.pt`, "
        "`eurosat_config.json`, `best_lstm_prob2.pth` et `walmart_config.json`."
    )


# ================= TAB 2 : VISION SATELLITE =================
with tab_vision:
    left_col, right_col = st.columns([5, 7], gap="large")

    with left_col:
        st.subheader("Image à analyser (64×64 px)")
        uploaded = st.file_uploader("Importer une image satellite (PNG, JPG, WebP)", type=["png", "jpg", "jpeg", "webp"])
        available_samples = {k: p for k, p in SAMPLE_IMAGES.items() if p.exists()}

        source_img: Image.Image | None = None
        if uploaded is not None:
            source_img = Image.open(uploaded).convert("RGB")
        elif available_samples:
            chosen_sample = st.selectbox("Ou choisir un échantillon EuroSAT :", list(available_samples.keys()), index=0)
            source_img = Image.open(available_samples[chosen_sample]).convert("RGB")
        else:
            st.warning("Importez une image satellite ci-dessus pour lancer la classification.")

        perturbation = st.radio(
            "Test de robustesse à la perturbation :",
            ["Originale", "Bruit gaussien σ=0,06", "Flou 3×3"],
            horizontal=True,
        )

        selected_model = st.selectbox(
            "Modèle CNN actif :",
            options=["cnn2", "cnn1", "cnn3"],
            format_func=lambda k: f"{MODEL_SPECS[k]['label']} — {MODEL_SPECS[k]['details']}",
        )
        compare_all = st.checkbox("Comparer aussi les 3 CNN simultanément", value=False)
        cam_opacity = st.slider("Intensité de superposition Grad-CAM", min_value=0.0, max_value=1.0, value=0.65, step=0.05)

    with right_col:
        if source_img is not None:
            prepared_img = apply_perturbation(source_img, perturbation)
            buf = io.BytesIO()
            prepared_img.save(buf, format="PNG")
            raw_bytes = buf.getvalue()

            try:
                res = sat_service.predict(raw_bytes, model_id=selected_model)
                st.subheader(f"Prédiction : {res['predictedClass']} ({res['confidence'] * 100:.1f} %)")
                st.caption(f"{CLASS_FR_DESC.get(res['predictedClass'], '')} · Poids : `{res.get('modelFile')}`")

                for cls_name, prob in res["probabilities"].items():
                    c_lbl, c_bar, c_val = st.columns([3, 7, 2])
                    c_lbl.write(f"**{cls_name}**" if cls_name == res["predictedClass"] else cls_name)
                    c_bar.progress(float(min(1.0, max(0.0, prob))))
                    c_val.write(f"`{prob * 100:.1f} %`")

                if res["lowConfidenceAlert"]:
                    if res["riverCropConfusion"]:
                        st.warning(
                            "Alerte d’ambiguïté : confusion fréquente entre **River** et **PermanentCrop** "
                            "(corridors ripisylves / rangées agricoles en 64×64 px)."
                        )
                    else:
                        st.warning("Alerte de confiance modérée (< 72 %). Inspectez la carte Grad-CAM ci-dessous.")

                g1, g2 = st.columns(2)
                with g1:
                    st.caption("Entrée 64×64 px")
                    st.image(prepared_img.resize((256, 256), Image.Resampling.NEAREST), use_container_width=True)
                with g2:
                    st.caption("Carte Grad-CAM (zones décisives en rouge)")
                    if "gradcamGrid" in res:
                        overlay_img = blend_gradcam_overlay(prepared_img, res["gradcamGrid"], cam_opacity)
                        st.image(overlay_img, use_container_width=True)
                    elif res.get("gradcamBase64"):
                        b64_data = res["gradcamBase64"].split(",", 1)[1]
                        st.image(Image.open(io.BytesIO(base64.b64decode(b64_data))), use_container_width=True)

                if compare_all:
                    st.divider()
                    st.markdown("**Comparaison des 3 CNN sur cette image**")
                    rows_cmp = []
                    for mid in ("cnn1", "cnn2", "cnn3"):
                        try:
                            r = res if mid == selected_model else sat_service.predict(raw_bytes, model_id=mid)
                            rows_cmp.append(
                                {
                                    "Modèle": MODEL_SPECS[mid]["label"],
                                    "Classe prédite": r["predictedClass"],
                                    "Confiance": f"{r['confidence'] * 100:.1f} %",
                                    "P(River)": f"{r['probabilities'].get('River', 0) * 100:.1f} %",
                                    "P(PermanentCrop)": f"{r['probabilities'].get('PermanentCrop', 0) * 100:.1f} %",
                                }
                            )
                        except ClassificationIndisponible as exc:
                            rows_cmp.append(
                                {
                                    "Modèle": MODEL_SPECS[mid]["label"],
                                    "Classe prédite": "Indisponible",
                                    "Confiance": "—",
                                    "P(River)": "—",
                                    "P(PermanentCrop)": str(exc),
                                }
                            )
                    st.dataframe(pd.DataFrame(rows_cmp), use_container_width=True, hide_index=True)
            except ClassificationIndisponible as exc:
                st.error(f"Classification impossible : {exc}")


# ================= TAB 3 : BOURSE WALMART =================
with tab_walmart:
    col_title, col_btn = st.columns([8, 2])
    with col_title:
        st.subheader("Prévision d’amplitude boursière Walmart (WMT) à 20 jours")
    with col_btn:
        if st.button("Actualiser WMT", use_container_width=True):
            cached_walmart_forecast.clear()

    try:
        wmt_data = cached_walmart_forecast()
        model_info = wmt_data.get("model", {})
        ev = model_info.get("evaluation", {})
        rng20 = wmt_data["expectedRange20d"]

        if wmt_data.get("earningsInWindow"):
            st.warning(
                f"Résultats trimestriels Walmart prévus dans la fenêtre des 20 prochains jours "
                f"({wmt_data.get('nextEarningsDate')}) : la volatilité réalisée peut dépasser le régime habituel."
            )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Dernier cours WMT",
            f"${wmt_data['lastPrice']:.2f}",
            f"{wmt_data['dailyChangePct']:+.2f} % ({wmt_data['lastDataDate']})",
        )
        k2.metric(
            "Fourchette 20j (80 %)",
            f"${rng20['low']:.2f} – ${rng20['high']:.2f}",
            f"{rng20['pctLow']:+.1f} % / {rng20['pctHigh']:+.1f} %",
        )
        k3.metric(
            "Volatilité journalière (σ)",
            f"{wmt_data['dailySigmaPct']:.2f} %",
            f"± ${wmt_data['dailySigmaUsd']:.2f} / jour",
        )
        k4.metric(
            "Régime de volatilité",
            wmt_data["volatilityRegime"],
            f"Ratio {wmt_data['volatilityRatio']:.2f}× vs 6 mois",
        )

        st.plotly_chart(build_walmart_plotly(wmt_data), use_container_width=True)

        if model_info:
            st.markdown(f"**Modèle :** {model_info.get('name', 'GARCH-LSTM')} · *Source données : `{wmt_data['dataSource']}`*")
            if model_info.get("disclaimer"):
                st.caption(model_info["disclaimer"])
            if ev:
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("NLL_val", f"{float(ev['NLL_val']):.3f}" if "NLL_val" in ev else "—")
                e2.metric("NLL_test", f"{float(ev['NLL_test']):.3f}" if "NLL_test" in ev else "—")
                e3.metric(
                    "NLL_test_constante",
                    f"{float(ev['NLL_test_constante']):.3f}" if "NLL_test_constante" in ev else "—",
                )
                cov = ev.get("couverture_bande_80_test")
                cov_pct = (float(cov) * 100.0 if 0 < float(cov) <= 1 else float(cov)) if cov is not None else None
                e4.metric("couverture_bande_80_test", f"{cov_pct:.1f} %" if cov_pct is not None else "—")

        with st.expander("Voir les 20 points détaillés (central, lower80, upper80)"):
            st.dataframe(pd.DataFrame(wmt_data["forecast"]), use_container_width=True, hide_index=True)

    except PrevisionIndisponible as exc:
        st.error(f"Prévision Walmart indisponible : {exc}")


# ================= TAB 4 : ANALYSE MLFLOW =================
with tab_analysis:
    analysis = get_analysis_payload()

    st.subheader("1. Comparatif des 3 CNN EuroSAT (validation · 1 650 tuiles)")
    cnn_df = pd.DataFrame(
        [
            {
                "Modèle": row["name"],
                "Architecture": row["architecture"],
                "Perte & Optimiseur": row["lossAndOptimizer"],
                "Précision (%)": f"{row['accuracy']:.2f} %",
                "Recall River (%)": f"{row['riverRecall']:.2f} %",
                "F1 macro (%)": f"{row['macroF1']:.2f} %",
            }
            for row in analysis["cnnModels"]
        ]
    )
    st.dataframe(cnn_df, use_container_width=True, hide_index=True)

    col_cm, col_pt = st.columns(2, gap="large")
    with col_cm:
        st.markdown("**Matrice de confusion (jeu de validation)**")
        cm_id = st.radio("Modèle :", ["cnn1", "cnn2", "cnn3"], index=1, horizontal=True, key="cm_radio")
        active_cm = next(m for m in analysis["cnnModels"] if m["id"] == cm_id)
        z_vals = active_cm["confusionMatrix"]
        classes = analysis["classes"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=classes,
                y=classes,
                text=[[str(v) for v in r] for r in z_vals],
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            height=360,
            xaxis_title="Prédiction",
            yaxis_title="Réel",
            yaxis={"autorange": "reversed"},
            margin={"l": 16, "r": 16, "t": 16, "b": 16},
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_pt:
        st.markdown("**Tests de perturbation (%)**")
        pt_df = pd.DataFrame(analysis["perturbations"])
        fig_pt = go.Figure()
        for col_key, label, color in [
            ("cnn1", "CNN n°1", "#94A3B8"),
            ("cnn2", "CNN n°2", "#1D4ED8"),
            ("cnn3", "CNN n°3", "#0D9488"),
        ]:
            fig_pt.add_trace(
                go.Bar(name=label, x=pt_df["condition"], y=pt_df[col_key], marker_color=color)
            )
        fig_pt.update_layout(
            barmode="group",
            height=360,
            yaxis_title="Précision (%)",
            margin={"l": 16, "r": 16, "t": 16, "b": 16},
            legend={"orientation": "h", "y": 1.08},
            template="plotly_white",
        )
        st.plotly_chart(fig_pt, use_container_width=True)

    st.divider()
    st.subheader("2. Évaluation Walmart & Essais initiaux V1–V3")
    st.dataframe(pd.DataFrame(analysis["walmartMlflow"]), use_container_width=True, hide_index=True)

    trial_cols = st.columns(3)
    for idx, trial in enumerate(analysis["walmartInitialTrials"]):
        with trial_cols[idx]:
            st.markdown(f"**{trial['version']}**")
            st.caption(trial["setup"])
            st.error(trial["symptom"])
            st.write(trial["cause"])
