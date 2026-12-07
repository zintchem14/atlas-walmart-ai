# Backend & Application Streamlit (100 % CPU · PyTorch)

Ce dossier fonctionne **100 % sur CPU** sans GPU ni carte bancaire, soit directement en **application tout-en-un sur Streamlit Community Cloud**, soit en **API FastAPI** (`main:app`).

## Fichiers attendus dans `backend/weights/`

### Vision Satellite — EuroSAT (4 classes)
- `backend/weights/CNN1_reference.pt` — CNN n°1 (`ReLU · CrossEntropyLoss · AdamW`)
- `backend/weights/CNN2_GELU_focal.pt` — CNN n°2 (`GELU · Focal Loss · AdamW`)
- `backend/weights/CNN3_LeakyReLU_SGD.pt` — CNN n°3 (`LeakyReLU(0.1) · Label Smoothing · SGD`)
- `backend/weights/eurosat_config.json` — Classes, moyenne `[0.32, 0.36, 0.40]` et écart-type `[0.18, 0.12, 0.09]`

### Bourse Walmart — GARCH-LSTM (`WMT`)
- `backend/weights/best_lstm_prob2.pth` — Modèle `LSTMProb2` (amplitude à 80 %)
- `backend/weights/walmart_config.json` — Configuration complète du notebook + paramètres `scaler` (`center`, `scale`)

## Option recommandée (Gratuite, sans carte bancaire) : Streamlit Community Cloud (CPU)
1. Poussez ce dépôt sur GitHub avec vos poids dans `backend/weights/`.
2. Allez sur [share.streamlit.io](https://share.streamlit.io) → **Create app** → sélectionnez votre dépôt GitHub.
3. Indiquez **Main file path** : `backend/streamlit_app.py`.
4. Cliquez sur **Deploy** (Streamlit installe automatiquement `backend/requirements.txt` avec PyTorch CPU).

### Lancement Streamlit en local (CPU)
```bash
pip install -r backend/requirements.txt
streamlit run backend/streamlit_app.py
```

## Option API FastAPI seule (CPU)
```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 7860
```
