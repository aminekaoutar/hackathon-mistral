"""Outils des agents (Track 1) -- contrat partage de la fiche equipe.

Deux sources, choisies par la variable TRACK1_SOURCE :
  - "mock" (defaut) : reponses fictives de forme fixe, hors reseau, pour les tests ;
  - "clickhouse"    : lecture reelle sur ClickHouse, avec get_client(agent=True)
                      (utilisateur agent : lecture seule, pas de sales_test, rule A).

get_forecast et get_backtest_error restent fictifs tant que Dev 2 n'a pas
ecrit m5.forecasts et m5.backtest.

Regle : le LLM ne calcule jamais une quantite. `compute_order` est la seule
source de quantite, et il est deterministe.
"""

from __future__ import annotations

import math
import os
from datetime import date
from typing import Any, Callable

from . import rules

# Fin de l'historique connu pour prevoir la fenetre de test : d_1913 = 2016-04-24.
FIN_HISTORIQUE = date(2016, 4, 24)
# Fenetre de prevision (d_1914 a d_1941) : 2016-04-25 a 2016-05-22.
DEBUT_FENETRE = date(2016, 4, 25)
FIN_FENETRE = date(2016, 5, 22)

# Donnees fictives de forme identique au contrat (mode "mock").
_MOCK_SALES = [
    {"d": f"d_{i}", "date": "2016-01-01", "sales": 2 + (i % 7 == 0)}
    for i in range(1886, 1913)
]
_MOCK_CALENDAR = [
    {"d": f"d_{i}", "date": "2016-04-25", "event_name_1": None,
     "snap_CA": 0, "snap_TX": 0, "snap_WI": 0}
    for i in range(1914, 1942)
]
_MOCK_CALENDAR[5]["event_name_1"] = "Mothers day"
_MOCK_CALENDAR[5]["snap_CA"] = 1
_MOCK_CALENDAR[5]["snap_TX"] = 1
_MOCK_PRIX = 2.5


def _clickhouse() -> bool:
    return os.environ.get("TRACK1_SOURCE", "mock") == "clickhouse"


def _client():
    # Import local : le mode mock ne demande pas clickhouse_connect.
    # ch.py est dans data_pipeline/ depuis le renommage de Dev 1.
    from data_pipeline.ch import get_client

    return get_client(agent=True)


def get_sales(item_id: str, store_id: str, days: int = 56) -> list[dict[str, Any]]:
    """Historique de ventes : lignes (d, date, sales), les plus recentes en dernier."""
    if not _clickhouse():
        return _MOCK_SALES[-days:]
    lignes = _client().query(
        """
        SELECT d, date, sales FROM m5.sales_daily
        WHERE item_id = {item:String} AND store_id = {store:String}
          AND date <= {fin:Date}
        ORDER BY date DESC LIMIT {n:UInt32}
        """,
        parameters={"item": item_id, "store": store_id, "fin": FIN_HISTORIQUE, "n": days},
    ).result_rows
    return [
        {"d": d, "date": str(dt), "sales": int(s)}
        for d, dt, s in reversed(lignes)
    ]


def get_calendar(days: int = 28) -> list[dict[str, Any]]:
    """Evenements et indicateurs SNAP pour les jours de la fenetre de prevision."""
    if not _clickhouse():
        return _MOCK_CALENDAR[:days]
    lignes = _client().query(
        """
        SELECT d, date, event_name_1, snap_CA, snap_TX, snap_WI FROM m5.calendar
        WHERE date BETWEEN {debut:Date} AND {fin:Date}
        ORDER BY date LIMIT {n:UInt32}
        """,
        parameters={"debut": DEBUT_FENETRE, "fin": FIN_FENETRE, "n": days},
    ).result_rows
    return [
        {"d": d, "date": str(dt), "event_name_1": ev,
         "snap_CA": int(ca), "snap_TX": int(tx), "snap_WI": int(wi)}
        for d, dt, ev, ca, tx, wi in lignes
    ]


def get_price(item_id: str, store_id: str) -> dict[str, Any]:
    """Dernier prix de vente liste (table `prices`). sell_price None si non liste."""
    if not _clickhouse():
        return {"item_id": item_id, "store_id": store_id, "sell_price": _MOCK_PRIX}
    lignes = _client().query(
        """
        SELECT sell_price FROM m5.prices
        WHERE item_id = {item:String} AND store_id = {store:String}
        ORDER BY wm_yr_wk DESC LIMIT 1
        """,
        parameters={"item": item_id, "store": store_id},
    ).result_rows
    prix = lignes[0][0] if lignes else None
    return {"item_id": item_id, "store_id": store_id,
            "sell_price": float(prix) if prix is not None else None}


# Timestral d'abord (rule 1). TRACK1_MODEL choisit le modele ; sinon timestral-209M. Si la serie
# n'a pas ce modele, on passe au suivant et la reponse dit quel modele a servi.
MODELE_PAR_DEFAUT = os.environ.get("TRACK1_MODEL", "timestral-209M")
MODELES_DE_SECOURS = ("timestral-209M", "timestral-5M", "naive_7d_events", "naive_7d")


def _modeles(model: str | None) -> list[str]:
    demande = model or MODELE_PAR_DEFAUT
    return [demande] + [m for m in MODELES_DE_SECOURS if m != demande]


def get_forecast(item_id: str, store_id: str, model: str | None = None) -> dict[str, Any]:
    """Quantiles q10, median, q90 par jour sur la fenetre d_1914..d_1941, lus dans m5.forecasts.

    Par defaut Timestral (TRACK1_MODEL, sinon timestral-209M). Seul le dernier calcul de
    chaque jour compte (argMax sur created_at). Si la serie n'a pas ce modele, on prend le suivant
    de MODELES_DE_SECOURS et le champ "model" dit lequel a servi.
    """
    if _clickhouse():
        client = _client()
        for candidat in _modeles(model):
            lignes = client.query(
                """
                SELECT d, argMax(q10, created_at), argMax(median, created_at), argMax(q90, created_at)
                FROM m5.forecasts
                WHERE item_id = {item:String} AND store_id = {store:String} AND model = {model:String}
                  AND toUInt16OrZero(substring(d, 3)) BETWEEN 1914 AND 1941
                GROUP BY d ORDER BY d
                """,
                parameters={"item": item_id, "store": store_id, "model": candidat},
            ).result_rows
            if lignes:
                horizon = [{"d": d, "q10": float(a), "median": float(b), "q90": float(c)}
                           for d, a, b, c in lignes]
                return {"item_id": item_id, "store_id": store_id, "model": candidat,
                        "requested_model": model or MODELE_PAR_DEFAUT, "horizon": horizon}
        return {"item_id": item_id, "store_id": store_id, "model": None,
                "requested_model": model or MODELE_PAR_DEFAUT, "horizon": []}

    jours = []
    for i in range(1914, 1942):
        jours.append({"d": f"d_{i}", "q10": 1.0, "median": 2.0, "q90": 4.0})
    return {"item_id": item_id, "store_id": store_id, "model": "mock", "horizon": jours}


def get_backtest_error(item_id: str, store_id: str, model: str | None = None) -> dict[str, Any]:
    """Erreurs du dernier backtest sur le holdout d_1886..d_1913, lues dans m5.backtest.

    Meme ordre de modeles que get_forecast. "scope" vaut "series" pour l'erreur de cette serie,
    "all" quand seule l'erreur globale du modele existe.
    """
    if not _clickhouse():
        return {"item_id": item_id, "store_id": store_id, "model": "mock",
                "mae": 1.2, "rmse": 2.8, "wrmsse": None}
    client = _client()
    for candidat in _modeles(model):
        lignes = client.query(
            """
            SELECT model, mae, rmse, wrmsse, item_id = 'ALL' FROM m5.backtest
            WHERE model = {model:String} AND note LIKE 'holdout%'
              AND ((item_id = {item:String} AND store_id = {store:String}) OR item_id = 'ALL')
            ORDER BY item_id = 'ALL', created_at DESC LIMIT 1
            """,
            parameters={"item": item_id, "store": store_id, "model": candidat},
        ).result_rows
        if lignes:
            nom, mae, rmse, wrmsse, global_ = lignes[0]
            return {"item_id": item_id, "store_id": store_id, "model": nom,
                    "scope": "all" if global_ else "series",
                    "mae": float(mae), "rmse": float(rmse),
                    "wrmsse": float(wrmsse) if wrmsse is not None else None}
    return {"item_id": item_id, "store_id": store_id, "model": model or MODELE_PAR_DEFAUT,
            "mae": None, "rmse": None, "wrmsse": None}


def compute_order(
    q90: float,
    median: float,
    stock_assumed: float,
    rule: str,
) -> int:
    """Quantite a commander. Seule source de chiffre pour une commande.

    cible = q90 si la regle le demande, sinon la mediane.
    commande = max(0, arrondi au superieur de cible - stock supposé).
    """
    cible = rules.cible_pour(rule, q90=q90, median=median)
    return max(0, math.ceil(cible - stock_assumed))


# Registre des outils : nom du contrat -> fonction. Sert a l'orchestrateur.
REGISTRE: dict[str, Callable[..., Any]] = {
    "get_sales": get_sales,
    "get_calendar": get_calendar,
    "get_forecast": get_forecast,
    "get_backtest_error": get_backtest_error,
    "get_price": get_price,
    "compute_order": compute_order,
}
