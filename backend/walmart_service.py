"""
Module Prévision Walmart (WMT) 100 % CPU : GARCH-LSTM (`best_lstm_prob2.pth`).
Le modèle prédit l'amplitude des mouvements (bande d'incertitude à 80 %), pas la direction :
la trajectoire centrale reste au dernier cours.
Les variables sont calculées comme dans le notebook (fichier `walmart_config.json`).
"""

from __future__ import annotations

import json
import math
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf

# À compléter chaque année (fermetures de la Bourse de New York)
JOURS_FERIES_NYSE = {
    date.fromisoformat(d)
    for d in (
        "2026-11-26",
        "2026-12-25",
        "2027-01-01",
        "2027-01-18",
        "2027-02-15",
        "2027-03-26",
        "2027-05-31",
        "2027-06-18",
        "2027-07-05",
        "2027-09-06",
        "2027-11-25",
        "2027-12-24",
    )
}

TICKERS_AUX = {
    "GSPC": "^GSPC",
    "XLP": "XLP",
    "TGT": "TGT",
    "COST": "COST",
    "VIX": "^VIX",
    "TNX": "^TNX",
}

CLES_OBLIGATOIRES = (
    "features",
    "colonnes_mises_a_l_echelle",
    "lookback",
    "horizon",
    "sigma_wmt",
    "z_80",
    "garch",
    "resultats_trimestriels",
    "jours_avant_resultats_plafond",
    "resultats_dans_20j_seuil_jours",
    "architecture",
    "n_features",
)


class PrevisionIndisponible(RuntimeError):
    """La prévision ne peut pas être calculée honnêtement (données ou configuration manquantes)."""


class LSTMProb2(nn.Module):
    """Même architecture que dans le notebook : 1 couche LSTM, 1 moyenne, 1 log-volatilité."""

    def __init__(self, n_features: int, hidden: int = 16, horizon: int = 20, dropout: float = 0.3) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.mu = nn.Linear(hidden, 1)
        self.logsig = nn.Linear(hidden, 1)
        self.horizon = horizon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1, :])
        return self.mu(h).expand(-1, self.horizon), self.logsig(h)


def _lire_json(path: Path) -> dict[str, Any]:
    octets = path.read_bytes()
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return json.loads(octets.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise PrevisionIndisponible(f"Fichier illisible : {path.name}")


def _vers_dates(index_like: Any) -> pd.DatetimeIndex:
    """Index de dates naïves (sans heure ni fuseau), même si les décalages horaires sont mélangés."""
    idx = pd.Index(index_like)
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        return idx.normalize()
    texte = idx.astype(str)
    if pd.Series(texte).str.contains(r"[+-]\d{2}:\d{2}$").any():
        converti = pd.to_datetime(texte, utc=True).tz_convert("America/New_York").tz_localize(None)
        return pd.DatetimeIndex(converti).normalize()
    return pd.DatetimeIndex(pd.to_datetime(texte)).normalize()


def _prochains_jours_bourse(dernier: date, n: int) -> list[date]:
    jours: list[date] = []
    cur = dernier
    while len(jours) < n:
        cur += timedelta(days=1)
        if cur.weekday() < 5 and cur not in JOURS_FERIES_NYSE:
            jours.append(cur)
    return jours


def _garch_logvol(rendements: pd.Series, p: dict[str, float]) -> pd.Series:
    """GARCH(1,1) à paramètres figés (rendements en %), même récurrence que la bibliothèque arch."""
    r = (rendements * 100.0).dropna()
    mu, omega, alpha, beta = p["mu"], p["omega"], p["alpha[1]"], p["beta[1]"]
    e2 = (r.to_numpy() - mu) ** 2
    n = len(e2)
    tau = min(75, n)
    w = 0.94 ** np.arange(tau)
    w = w / w.sum()
    backcast = float((w * e2[:tau]).sum())
    sigma2 = np.empty(n)
    for t in range(n):
        e_prev = backcast if t == 0 else e2[t - 1]
        s_prev = backcast if t == 0 else sigma2[t - 1]
        sigma2[t] = omega + alpha * e_prev + beta * s_prev
    return pd.Series(0.5 * np.log(sigma2), index=r.index).reindex(rendements.index)


def calculer_variables(marche: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Reproduit exactement les 24 variables du notebook."""
    close = marche["Close"]
    f = pd.DataFrame(index=marche.index)
    f["LogReturn"] = np.log(close).diff()
    f["HL_Range"] = (marche["High"] - marche["Low"]) / close
    f["Vol20"] = f["LogReturn"].rolling(20).std()
    vol = marche["Volume"]
    f["Rel_Volume"] = vol / vol.rolling(20).mean()
    f["Dist_MA5"] = close / close.rolling(5).mean() - 1
    f["Dist_MA20"] = close / close.rolling(20).mean() - 1
    f["Mom_5"] = np.log(close / close.shift(5))

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    perte = (-delta.clip(upper=0)).rolling(14).mean()
    f["RSI14"] = 100 - 100 / (1 + gain / (perte + 1e-8))

    for cle in ("GSPC", "XLP", "TGT", "COST"):
        f[f"Ret_{cle}"] = np.log(marche[cle]).diff()
    f["Rel_XLP"] = f["LogReturn"] - f["Ret_XLP"]
    f["Rel_GSPC"] = f["LogReturn"] - f["Ret_GSPC"]
    f["VIX"] = marche["VIX"]
    f["VIX_diff"] = marche["VIX"].diff()
    f["TNX_diff"] = marche["TNX"].diff()

    jour_semaine, mois = f.index.dayofweek, f.index.month
    f["dow_sin"] = np.sin(2 * np.pi * jour_semaine / 5)
    f["dow_cos"] = np.cos(2 * np.pi * jour_semaine / 5)
    f["month_sin"] = np.sin(2 * np.pi * (mois - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (mois - 1) / 12)

    # Résultats trimestriels : prochain résultat strictement après la date, plafonné
    dates_res = pd.DatetimeIndex(
        sorted(
            {
                pd.Timestamp(d)
                for d in list(cfg["resultats_trimestriels"]) + list(cfg.get("resultats_a_venir", []))
            }
        )
    )
    pos = dates_res.searchsorted(f.index, side="right")
    prochain = pd.Series([dates_res[p] if p < len(dates_res) else pd.NaT for p in pos], index=f.index)
    d_next = (prochain - f.index.to_series()).dt.days.fillna(90).clip(upper=cfg["jours_avant_resultats_plafond"])
    f["Jours_avant_resultats"] = d_next.astype(float)
    f["Resultats_dans_20j"] = (d_next <= cfg["resultats_dans_20j_seuil_jours"]).astype(int)

    f["GARCH_logvol"] = _garch_logvol(f["LogReturn"], cfg["garch"]["parametres"])
    return f


class WalmartForecastService:
    def __init__(self, weights_dir: Path, data_dir: Path) -> None:
        self.weights_dir = Path(weights_dir)
        self.data_dir = Path(data_dir)
        self.cache_csv = self.data_dir / "wmt_marche_cache.csv"
        self.cache_meta = self.data_dir / "wmt_marche_cache_meta.json"
        self.device = torch.device("cpu")
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

        cfg_path = self.weights_dir / "walmart_config.json"
        if not cfg_path.exists():
            raise PrevisionIndisponible("walmart_config.json introuvable dans weights/.")
        self.cfg = _lire_json(cfg_path)
        manque = [k for k in CLES_OBLIGATOIRES if k not in self.cfg]
        if manque:
            raise PrevisionIndisponible(f"Configuration incomplète, clés manquantes : {manque}")
        if len(self.cfg["features"]) != int(self.cfg["n_features"]):
            raise PrevisionIndisponible("Le nombre de variables ne correspond pas à la configuration.")

        arch = self.cfg["architecture"]
        self.model = LSTMProb2(
            int(self.cfg["n_features"]),
            hidden=int(arch["hidden"]),
            horizon=int(self.cfg["horizon"]),
            dropout=float(arch.get("dropout", 0.3)),
        ).to(self.device)
        poids = self.weights_dir / "best_lstm_prob2.pth"
        if not poids.exists():
            raise PrevisionIndisponible("best_lstm_prob2.pth introuvable dans weights/.")
        etat = torch.load(poids, map_location="cpu", weights_only=True)
        self.model.load_state_dict(etat, strict=True)
        self.model.eval()

        self.scaler_params = self.cfg.get("scaler")
        self.scaler = None
        if not self.scaler_params:
            scaler_loaded = False
            for scaler_name in ("scaler.pkl", "scaler.joblib"):
                scaler_path = self.weights_dir / scaler_name
                if scaler_path.exists():
                    try:
                        import joblib

                        self.scaler = joblib.load(scaler_path)
                        scaler_loaded = True
                        break
                    except Exception as exc:
                        raise PrevisionIndisponible(
                            f"Impossible de lire {scaler_name} ({exc}). Ajoutez plutôt 'scaler' (center, scale) dans walmart_config.json."
                        ) from exc
            if not scaler_loaded:
                raise PrevisionIndisponible(
                    "Ajoute 'scaler' (center, scale) à walmart_config.json ou fournis un scaler.pkl lisible."
                )

    def get_status(self) -> dict[str, Any]:
        return {
            "device": "cpu",
            "loaded": True,
            "modelName": self.cfg.get("modele", "GARCH-LSTM"),
            "weightsFile": "best_lstm_prob2.pth",
            "configFile": "walmart_config.json",
            "scalerMode": "config_json" if self.scaler_params else "joblib",
        }

    # ---------- Données ----------
    def _telecharger_marche(self) -> pd.DataFrame:
        wmt = yf.Ticker("WMT").history(period="2y", interval="1d", auto_adjust=True)
        if wmt.empty:
            raise PrevisionIndisponible("Aucune donnée WMT reçue de Yahoo Finance.")
        wmt.index = _vers_dates(wmt.index)
        wmt = wmt[~wmt.index.duplicated(keep="last")]
        marche = wmt[["Close", "High", "Low", "Volume"]].astype(float)
        for cle, symbole in TICKERS_AUX.items():
            h = yf.Ticker(symbole).history(period="2y", interval="1d", auto_adjust=True)
            if h.empty:
                raise PrevisionIndisponible(f"Données manquantes pour {symbole}.")
            s = h["Close"].astype(float)
            s.index = _vers_dates(s.index)
            s = s[~s.index.duplicated(keep="last")]
            marche[cle] = s.reindex(marche.index)
        marche = marche.dropna(subset=["Close"])
        marche[list(TICKERS_AUX)] = marche[list(TICKERS_AUX)].ffill()
        # Séance du jour non terminée : on l'écarte (volume partiel)
        maintenant = pd.Timestamp.now(tz="America/New_York")
        if marche.index[-1] == maintenant.tz_localize(None).normalize() and maintenant.hour < 17:
            marche = marche.iloc[:-1]
        return marche

    def _charger_marche(self) -> tuple[pd.DataFrame, str]:
        aujourdhui = date.today().isoformat()
        if self.cache_csv.exists() and self.cache_meta.exists():
            try:
                if _lire_json(self.cache_meta).get("fetched_day") == aujourdhui:
                    return self._lire_cache(), "cache_jour"
            except Exception:
                pass
        try:
            marche = self._telecharger_marche()
            self.data_dir.mkdir(parents=True, exist_ok=True)
            sortie = marche.copy()
            sortie.index = sortie.index.strftime("%Y-%m-%d")
            sortie.to_csv(self.cache_csv, index_label="Date")
            self.cache_meta.write_text(json.dumps({"fetched_day": aujourdhui}), encoding="utf-8")
            return marche, "yfinance"
        except Exception as exc:
            if self.cache_csv.exists():
                return self._lire_cache(), "csv_secours"
            raise PrevisionIndisponible(f"Impossible de charger les données : {exc}") from exc

    def _lire_cache(self) -> pd.DataFrame:
        df = pd.read_csv(self.cache_csv, index_col="Date")
        df.index = _vers_dates(df.index)
        return df.astype(float)

    # ---------- Entrées du modèle ----------
    def _mettre_a_l_echelle(self, fenetre: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.cfg["colonnes_mises_a_l_echelle"])
        valeurs = fenetre[cols].to_numpy(dtype=float)
        if self.scaler_params:
            centre = np.asarray(self.scaler_params["center"], dtype=float)
            echelle = np.asarray(self.scaler_params["scale"], dtype=float)
            fenetre[cols] = (valeurs - centre) / echelle
        else:
            fenetre[cols] = self.scaler.transform(fenetre[cols])
        return fenetre

    # ---------- Prévision ----------
    def get_forecast(self, jusqu_au: str | None = None) -> dict[str, Any]:
        """Calcule la prévision d'amplitude 20 jours sur CPU.
        jusqu_au ('AAAA-MM-JJ') coupe les données à cette date pour tester la fidélité au notebook."""
        marche, source = self._charger_marche()
        if jusqu_au:
            marche = marche.loc[: pd.Timestamp(jusqu_au)]
        f = calculer_variables(marche, self.cfg)

        colonnes = list(self.cfg["features"])
        lookback = int(self.cfg["lookback"])
        fenetre = f[colonnes].tail(lookback).copy()
        if len(fenetre) < lookback or fenetre.isna().any().any():
            raise PrevisionIndisponible("Pas assez de données propres pour construire la fenêtre du modèle.")
        fenetre = self._mettre_a_l_echelle(fenetre)

        x = torch.tensor(fenetre.to_numpy(dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, logsig = self.model(x)
        sigma_j = float(torch.exp(logsig).item()) * float(self.cfg["sigma_wmt"])
        z = float(self.cfg["z_80"])

        close = marche["Close"]
        dernier_prix = float(close.iloc[-1])
        precedent = float(close.iloc[-2])
        derniere_date = close.index[-1].date()
        jours = _prochains_jours_bourse(derniere_date, int(self.cfg["horizon"]))

        points = []
        for h, jour in enumerate(jours, start=1):
            larg = z * sigma_j * math.sqrt(h)
            points.append(
                {
                    "day": h,
                    "date": jour.isoformat(),
                    "central": round(dernier_prix, 2),
                    "lower80": round(dernier_prix * math.exp(-larg), 2),
                    "upper80": round(dernier_prix * math.exp(larg), 2),
                }
            )
        fin = points[-1]

        vol_moyenne = float(f["Vol20"].tail(126).mean())
        ratio = sigma_j / max(vol_moyenne, 1e-5)
        regime = "Calme" if ratio < 0.85 else ("Agité" if ratio > 1.18 else "Normal")

        dates_res = sorted(
            {
                date.fromisoformat(d)
                for d in list(self.cfg["resultats_trimestriels"]) + list(self.cfg.get("resultats_a_venir", []))
            }
        )
        futures = [d for d in dates_res if d > derniere_date]
        prochain_res = futures[0].isoformat() if futures else None
        res_dans_fenetre = any(d <= jours[-1] for d in futures)

        historique = [
            {"date": idx.strftime("%Y-%m-%d"), "close": round(float(v), 2)}
            for idx, v in close.tail(126).items()
        ]

        return {
            "ticker": "WMT",
            "model": {
                "name": self.cfg.get("modele", "GARCH-LSTM"),
                "evaluation": self.cfg.get("evaluation", {}),
                "disclaimer": self.cfg.get("avertissement", ""),
            },
            "lastPrice": round(dernier_prix, 2),
            "dailyChangePct": round((dernier_prix - precedent) / precedent * 100.0, 2),
            "lastDataDate": derniere_date.isoformat(),
            "dataSource": source,
            "usingFallbackCsv": source == "csv_secours",
            "earningsInWindow": res_dans_fenetre,
            "nextEarningsDate": prochain_res,
            "dailySigmaPct": round(sigma_j * 100.0, 2),
            "dailySigmaUsd": round(dernier_prix * sigma_j, 2),
            "volatilityRegime": regime,
            "volatilityRatio": round(ratio, 2),
            "expectedRange20d": {
                "low": fin["lower80"],
                "high": fin["upper80"],
                "central": fin["central"],
                "widthUsd": round(fin["upper80"] - fin["lower80"], 2),
                "pctLow": round((fin["lower80"] - dernier_prix) / dernier_prix * 100.0, 2),
                "pctHigh": round((fin["upper80"] - dernier_prix) / dernier_prix * 100.0, 2),
            },
            "history": historique,
            "forecast": points,
        }
