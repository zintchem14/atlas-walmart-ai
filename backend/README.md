# Backend Python FastAPI (PyTorch)

Le serveur Python FastAPI est déjà prêt dans ce dossier `backend/`. Il suffit de déposer vos modèles entraînés dans **`backend/weights/`** avec les noms exacts ci-dessous :

## Dossier et noms de fichiers attendus (`backend/weights/`)
- `backend/weights/modele_cnn1.pt` — CNN n°1 (ReLU + CrossEntropy + Adam)
- `backend/weights/modele_cnn2.pt` — CNN n°2 (GELU + Focal Loss + AdamW)
- `backend/weights/modele_cnn3.pt` — CNN n°3 (LeakyReLU + Label Smoothing + SGD)
- `backend/weights/best_lstm_prob2.pth` — LSTM probabiliste Walmart
- `backend/weights/scaler.pkl` (ou `scaler.joblib`) — Scaler scikit-learn de vos variables Walmart
- `backend/weights/walmart_config.json` — Liste des variables, `seq_len`, `sigma_base` et dates de résultats Walmart

> **Note importante :** Les classes PyTorch définies dans `cnn_gradcam.py` (`EuroSATCNN`) et `walmart_service.py` (`ProbLSTM`) doivent correspondre aux couches exactes de vos checkpoints (`state_dict`). Si votre notebook utilise des noms de couches différents, adaptez ces deux classes en conséquence.

## Démarrage local
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Ensuite, démarrez le frontend avec la variable `FASTAPI_URL=http://127.0.0.1:8000` : le serveur relaiera automatiquement `/api/classify` et `/api/walmart/forecast` vers FastAPI.
