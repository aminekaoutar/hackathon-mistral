"""Track 1 -- baseline saisonnier et backtest sur 28 jours (M5).

Lit sales_train_validation.csv (ventes journalieres par article-magasin),
retient les 28 derniers jours comme holdout, et prevoit ces 28 jours avec
un modele naif saisonnier (le meme jour de semaine precedent, soit les
7 derniers jours repetes). C'est la barre a battre pour Timestral.

Ce n'est PAS le WRMSSE officiel : celui-ci demande les poids de vente
calcules sur le calendrier complet. Le script rapporte MAE et RMSE, et
ecrit un resume JSON reutilisable pour Langfuse.

Usage :
    python forecast/baseline_backtest.py --data <dossier M5> --out <dossier sortie>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 28
PERIODE = 7  # saisonnalite hebdomadaire


def charger(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(data_dir / "sales_train_validation.csv")
    colonnes_jours = [c for c in df.columns if c.startswith("d_")]
    return df, colonnes_jours


def prevoir_saisonnier(historique: np.ndarray, horizon: int, periode: int) -> np.ndarray:
    """Repete les `periode` derniers jours sur l'horizon. Forme (n_series, horizon)."""
    derniers = historique[:, -periode:]
    repetitions = int(np.ceil(horizon / periode))
    return np.tile(derniers, (1, repetitions))[:, :horizon]


def scorer(prevision: np.ndarray, reel: np.ndarray) -> dict[str, float]:
    erreur = prevision - reel
    return {
        "mae": float(np.mean(np.abs(erreur))),
        "rmse": float(np.sqrt(np.mean(erreur**2))),
        "ventes_moyennes_holdout": float(np.mean(reel)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    df, jours = charger(args.data)
    n_jours = len(jours)
    coupure = n_jours - HORIZON  # les 28 derniers jours sont le holdout

    ventes = df[jours].to_numpy(dtype=float)
    entrainement = ventes[:, :coupure]
    holdout = ventes[:, coupure:]

    prevision = prevoir_saisonnier(entrainement, HORIZON, PERIODE)
    metriques = scorer(prevision, holdout)

    resume = {
        "modele": "naif_saisonnier_7j",
        "jeu": "sales_train_validation",
        "series": int(ventes.shape[0]),
        "jours_entrainement": int(coupure),
        "horizon": HORIZON,
        "d_debut_holdout": jours[coupure],
        "d_fin_holdout": jours[-1],
        "metriques": metriques,
        "note": "Proxy MAE/RMSE, pas le WRMSSE officiel.",
    }

    args.out.mkdir(parents=True, exist_ok=True)
    chemin = args.out / "baseline_resume.json"
    chemin.write_text(json.dumps(resume, indent=2), encoding="utf-8")

    print(json.dumps(resume, indent=2))
    print(f"Resume ecrit : {chemin}")


if __name__ == "__main__":
    main()
