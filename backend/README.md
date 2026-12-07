# Backend Python FastAPI (100 % CPU · PyTorch)

Le serveur Python est entièrement configuré pour fonctionner **sur CPU** (sans GPU ni CUDA) sur Railway, Render, Google Cloud Run, Hugging Face (Docker CPU ou Gradio CPU), ou en local.

## Fichiers attendus dans `backend/weights/`

### Vision Satellite — EuroSAT (4 classes)
- `backend/weights/CNN1_reference.pt` — CNN n°1 (`ReLU · CrossEntropyLoss · AdamW`)
- `backend/weights/CNN2_GELU_focal.pt` — CNN n°2 (`GELU · Focal Loss · AdamW`)
- `backend/weights/CNN3_LeakyReLU_SGD.pt` — CNN n°3 (`LeakyReLU(0.1) · Label Smoothing · SGD`)
- `backend/weights/eurosat_config.json` — Classes, moyenne `[0.32, 0.36, 0.40]` et écart-type `[0.18, 0.12, 0.09]`

### Bourse Walmart — GARCH-LSTM (`WMT`)
- `backend/weights/best_lstm_prob2.pth` — Modèle `LSTMProb2` (amplitude à 80 %)
- `backend/weights/walmart_config.json` — Configuration complète du notebook + paramètres `scaler` (`center`, `scale`)

## Démarrage local (CPU)
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 7860
```

## Démarrage avec interface Gradio optionnelle (CPU)
```bash
python app.py
```
`app.py` monte Gradio sur `/` et expose directement l'API JSON sur `/api/health`, `/api/classify`, `/api/walmart/forecast` et `/api/analysis`.
