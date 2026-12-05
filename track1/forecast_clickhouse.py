"""Previsions Timestral : lit m5.sales_wide, ecrit m5.backtest et m5.forecasts.

1. Backtest : historique jusqu'a d_1885, prevision comparee a d_1886..d_1913.
2. Prevision finale : historique jusqu'a d_1913, jours d_1914..d_1941.
sales_test n'est jamais lu. Les previsions du backtest ne vont pas dans m5.forecasts.
Par defaut, rien n'est ecrit.

Usage, depuis la racine du depot (utilisateur m5_team dans .env) :
    python -m track1.forecast_clickhouse --top 10 --model mistralai/Timestral-5M
    python -m track1.forecast_clickhouse --top 100 --write
    python -m track1.forecast_clickhouse --couples FOODS_3_090:CA_1 --write
"""

from __future__ import annotations

import argparse

import numpy as np

HORIZON = 28
FIN_BACKTEST = 1885
FIN_HISTORIQUE = 1913
LOT = 16
NOTE = "holdout d_1886-d_1913"

SQL_TOP = """
SELECT agg_level_1, agg_level_2 FROM m5.weights
WHERE level_id = 'Level12'
ORDER BY dollar_sales DESC LIMIT {n:UInt32}
"""
SQL_VENTES = """
SELECT item_id, store_id, sales FROM m5.sales_wide
WHERE concat(item_id, ':', store_id) IN {cles:Array(String)}
ORDER BY item_id, store_id
"""


def nom_modele(model_id: str) -> str:
    """'mistralai/Timestral-209M' -> 'timestral-209M'."""
    return model_id.rsplit("/", 1)[-1].replace("Timestral-", "timestral-")


def contexte(series: list[np.ndarray]) -> np.ndarray:
    """Retire les zeros avant la premiere vente, puis aligne a droite avec des NaN."""
    coupees = [s[np.argmax(s > 0):] if (s > 0).any() else s for s in series]
    longueur = max(len(s) for s in coupees)
    sortie = np.full((len(coupees), longueur), np.nan, dtype=np.float32)
    for ligne, s in enumerate(coupees):
        sortie[ligne, longueur - len(s):] = s
    return sortie


def prevoir(modele, series: list[np.ndarray]) -> list[np.ndarray]:
    """Rend [q10, median, q90], chacun de forme (series, HORIZON), jamais negatif."""
    resultats = []
    for debut in range(0, len(series), LOT):
        sortie = modele.forecast(contexte(series[debut:debut + LOT]), prediction_length=HORIZON)
        lot = []
        for niveau in (0.1, 0.5, 0.9):
            q = sortie.quantile(niveau)
            if hasattr(q, "detach"):
                q = q.detach().cpu().numpy()
            q = np.asarray(q, dtype=float).reshape(-1, HORIZON)
            if not np.isfinite(q).all():
                raise ValueError("Timestral a rendu des valeurs non finies")
            lot.append(np.clip(q, 0, None))
        resultats.append(lot)
    return [np.concatenate([lot[i] for lot in resultats]) for i in range(3)]


def lancer(client, modele, nom: str, couples: list[tuple[str, str]], write: bool) -> dict:
    lignes = client.query(
        SQL_VENTES, parameters={"cles": [f"{i}:{s}" for i, s in couples]}
    ).result_rows
    if len(lignes) != len(set(couples)):
        trouves = {(i, s) for i, s, _ in lignes}
        raise ValueError(f"series introuvables : {sorted(set(couples) - trouves)}")
    cles = [(i, s) for i, s, _ in lignes]
    ventes = [np.asarray(v, dtype=np.float32)[:FIN_HISTORIQUE] for _, _, v in lignes]

    # 1. Backtest : le modele ne voit rien apres d_1885.
    _, median, _ = prevoir(modele, [v[:FIN_BACKTEST] for v in ventes])
    erreurs = []
    for (item, magasin), prevu, v in zip(cles, median, ventes):
        ecart = prevu - v[FIN_BACKTEST:FIN_BACKTEST + HORIZON]
        erreurs.append([item, magasin, nom, float(np.mean(np.abs(ecart))),
                        float(np.sqrt(np.mean(ecart ** 2))), NOTE])

    # 2. Prevision finale.
    q10, median, q90 = prevoir(modele, ventes)
    previsions = [
        [item, magasin, f"d_{FIN_HISTORIQUE + 1 + h}", nom,
         float(q10[n, h]), float(median[n, h]), float(q90[n, h])]
        for n, (item, magasin) in enumerate(cles)
        for h in range(HORIZON)
    ]

    if write:
        client.insert("m5.backtest", erreurs,
                      column_names=["item_id", "store_id", "model", "mae", "rmse", "note"])
        client.insert("m5.forecasts", previsions,
                      column_names=["item_id", "store_id", "d", "model", "q10", "median", "q90"])
    return {"series": len(cles), "erreurs": erreurs, "previsions": previsions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choix = parser.add_mutually_exclusive_group()
    choix.add_argument("--couples", nargs="+", help="ITEM:MAGASIN")
    choix.add_argument("--top", type=int, default=10, help="les N plus gros chiffres d'affaires")
    parser.add_argument("--model", default="mistralai/Timestral-209M")
    parser.add_argument("--write", action="store_true", help="ecrire dans ClickHouse")
    args = parser.parse_args()

    from timestral import TimestralForecaster

    from data_pipeline.ch import get_client

    client = get_client()  # m5_team : l'agent ne peut pas ecrire ces tables
    if args.couples:
        couples = [tuple(c.split(":", 1)) for c in args.couples]
        if any(len(c) != 2 for c in couples):
            parser.error("format attendu : ITEM:MAGASIN")
    else:
        couples = [tuple(r) for r in client.query(SQL_TOP, parameters={"n": args.top}).result_rows]

    nom = nom_modele(args.model)
    modele = TimestralForecaster.from_pretrained(args.model)
    resultat = lancer(client, modele, nom, couples, args.write)
    for item, magasin, _, mae, rmse, _ in resultat["erreurs"][:20]:
        print(f"{item:<18}{magasin:<6} MAE {mae:7.2f}  RMSE {rmse:7.2f}")
    suite = "ecrites" if args.write else "NON ecrites (ajouter --write)"
    print(f"{resultat['series']} series, modele {nom} : previsions {suite}.")


if __name__ == "__main__":
    main()
