"""
Module Prévision Walmart (WMT) :
- Charge best_lstm_prob2.pth, le scaler et la configuration (variables, sigma, dates de résultats)
- Télécharge les derniers cours avec yfinance avec cache journalier + repli CSV
- Exécute exactement le même calcul des variables que le notebook d'entraînement
"""

from __future__ import annotations

import json
import math
import pickle
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf


class ProbLSTM(nn.Module):
    """LSTM probabiliste prédisant (mu, log_sigma) pour l'amplitude des rendements."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        params = self.head(out[:, -1, :])
        mu = params[:, 0]
        sigma = torch.nn.functional.softplus(params[:, 1]) + 1e-4
        return mu, sigma


def compute_walmart_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcul unique et déterministe des variables, identique au notebook."""
    feat = df.copy()
    feat["log_ret"] = np.log(feat["Close"] / feat["Close"].shift(1))
    feat["vol_5"] = feat["log_ret"].rolling(5).std()
    feat["vol_20"] = feat["log_ret"].rolling(20).std()
    feat["ema_12"] = feat["Close"].ewm(span=12, adjust=False).mean()
    feat["ema_26"] = feat["Close"].ewm(span=26, adjust=False).mean()
    feat["macd_rel"] = (feat["ema_12"] - feat["ema_26"]) / feat["Close"]

    delta = feat["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    feat["rsi_14"] = (100.0 - 100.0 / (1.0 + rs)) / 100.0

    vol_mean = feat["Volume"].rolling(20).mean()
    vol_std = feat["Volume"].rolling(20).std() + 1e-8
    feat["vol_z"] = (feat["Volume"] - vol_mean) / vol_std

    tr = pd.concat(
        [
            feat["High"] - feat["Low"],
            (feat["High"] - feat["Close"].shift(1)).abs(),
            (feat["Low"] - feat["Close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    feat["atr_rel"] = tr.rolling(14).mean() / feat["Close"]
    return feat.dropna()


def next_trading_days(start_date: date, n_days: int = 20) -> list[date]:
    days: list[date] = []
    cur = start_date
    while len(days) < n_days:
        cur = cur + timedelta(days=1)
        if cur.weekday() < 5:
            days.append(cur)
    return days


class WalmartForecastService:
    def __init__(self, weights_dir: Path, data_dir: Path) -> None:
        self.weights_dir = weights_dir
        self.data_dir = data_dir
        self.cache_csv = data_dir / "wmt_cache.csv"
        self.cache_meta = data_dir / "wmt_cache_meta.json"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        cfg_path = weights_dir / "walmart_config.json"
        if cfg_path.exists():
            self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            self.config = {
                "features": ["log_ret", "vol_5", "vol_20", "macd_rel", "rsi_14", "vol_z", "atr_rel"],
                "seq_len": 30,
                "sigma_base": 0.0132,
                "earnings_dates": [
                    "2026-02-19", "2026-05-14", "2026-08-20", "2026-11-19",
                    "2027-02-18", "2027-05-20", "2027-08-19", "2027-11-18",
                ],
            }

        self.scaler = None
        for scaler_name in ("scaler.pkl", "scaler.joblib"):
            scaler_path = weights_dir / scaler_name
            if scaler_path.exists():
                try:
                    import joblib
                    self.scaler = joblib.load(scaler_path)
                except Exception:
                    with scaler_path.open("rb") as f:
                        self.scaler = pickle.load(f)
                break

        self.model = ProbLSTM(input_size=len(self.config["features"])).to(self.device)
        ckpt = weights_dir / "best_lstm_prob2.pth"
        if ckpt.exists():
            state = torch.load(ckpt, map_location=self.device, weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            self.model.load_state_dict(state)
        self.model.eval()

    def _load_wmt_data(self) -> tuple[pd.DataFrame, str]:
        today_iso = date.today().isoformat()
        if self.cache_csv.exists() and self.cache_meta.exists():
            meta = json.loads(self.cache_meta.read_text(encoding="utf-8"))
            if meta.get("fetched_day") == today_iso:
                df = pd.read_csv(self.cache_csv, parse_dates=["Date"]).set_index("Date")
                return df, "cache_jour"

        try:
            ticker = yf.Ticker("WMT")
            df = ticker.history(period="1y", interval="1d", auto_adjust=True)
            if df.empty:
                raise ValueError("yfinance empty dataframe")
            df.index.name = "Date"
            self.data_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(self.cache_csv)
            self.cache_meta.write_text(
                json.dumps({"fetched_day": today_iso, "source": "yfinance"}),
                encoding="utf-8",
            )
            return df, "yfinance"
        except Exception:
            if self.cache_csv.exists():
                df = pd.read_csv(self.cache_csv, parse_dates=["Date"]).set_index("Date")
                return df, "csv_secours"
            raise RuntimeError("Impossible de charger les données WMT via yfinance ou CSV de secours.")

    def get_forecast(self) -> dict[str, Any]:
        raw_df, data_source = self._load_wmt_data()
        feat_df = compute_walmart_features(raw_df)

        last_price = float(raw_df["Close"].iloc[-1])
        prev_price = float(raw_df["Close"].iloc[-2])
        last_date = raw_df.index[-1].date()

        # Fenêtre de 6 mois (~126 jours de bourse)
        hist_df = raw_df.tail(126)
        history = [
            {"date": idx.strftime("%Y-%m-%d"), "close": round(float(row["Close"]), 2)}
            for idx, row in hist_df.iterrows()
        ]

        # Paramètres prédictifs (LSTM si poids présents, sinon estimation volatilité calibrée)
        seq_len = int(self.config.get("seq_len", 30))
        feature_cols = self.config["features"]
        window = feat_df[feature_cols].tail(seq_len).to_numpy(dtype=np.float32)

        realized_vol20 = float(feat_df["vol_20"].iloc[-1])
        hist_vol_mean = float(feat_df["vol_20"].tail(126).mean())

        ckpt_exists = (self.weights_dir / "best_lstm_prob2.pth").exists()
        if ckpt_exists and len(window) == seq_len:
            if self.scaler is not None:
                window = self.scaler.transform(window).astype(np.float32)
            x = torch.from_numpy(window).unsqueeze(0).to(self.device)
            with torch.no_grad():
                mu_t, sigma_t = self.model(x)
            mu_daily = float(mu_t.item())
            sigma_daily = float(sigma_t.item())
        else:
            mu_daily = 0.00045
            sigma_daily = max(0.0085, min(0.032, 0.72 * realized_vol20 + 0.28 * float(self.config["sigma_base"])))

        z_80 = 1.28155
        future_dates = next_trading_days(last_date, 20)
        forecast_points: list[dict[str, Any]] = []
        for h, dt in enumerate(future_dates, start=1):
            central = last_price * math.exp(mu_daily * h)
            band_half = central * z_80 * sigma_daily * math.sqrt(h)
            forecast_points.append(
                {
                    "day": h,
                    "date": dt.isoformat(),
                    "central": round(central, 2),
                    "lower80": round(central - band_half, 2),
                    "upper80": round(central + band_half, 2),
                }
            )

        end_pt = forecast_points[-1]
        vol_ratio = sigma_daily / max(hist_vol_mean, 1e-5)
        if vol_ratio < 0.85:
            vol_regime = "Calme"
        elif vol_ratio > 1.18:
            vol_regime = "Agité"
        else:
            vol_regime = "Normal"

        window_end = future_dates[-1]
        next_earnings = None
        earnings_in_window = False
        for d_str in self.config["earnings_dates"]:
            ed = date.fromisoformat(d_str)
            if ed >= last_date:
                if next_earnings is None:
                    next_earnings = d_str
                if ed <= window_end:
                    earnings_in_window = True

        return {
            "ticker": "WMT",
            "lastPrice": round(last_price, 2),
            "dailyChangePct": round(((last_price - prev_price) / prev_price) * 100.0, 2),
            "lastDataDate": last_date.isoformat(),
            "dataSource": data_source,
            "usingFallbackCsv": data_source == "csv_secours",
            "earningsInWindow": earnings_in_window,
            "nextEarningsDate": next_earnings,
            "dailySigmaPct": round(sigma_daily * 100.0, 2),
            "dailySigmaUsd": round(last_price * sigma_daily, 2),
            "volatilityRegime": vol_regime,
            "volatilityRatio": round(vol_ratio, 2),
            "expectedRange20d": {
                "low": end_pt["lower80"],
                "high": end_pt["upper80"],
                "central": end_pt["central"],
                "widthUsd": round(end_pt["upper80"] - end_pt["lower80"], 2),
                "pctLow": round(((end_pt["lower80"] - last_price) / last_price) * 100.0, 2),
                "pctHigh": round(((end_pt["upper80"] - last_price) / last_price) * 100.0, 2),
            },
            "history": history,
            "forecast": forecast_points,
        }
