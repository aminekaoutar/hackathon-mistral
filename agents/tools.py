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
from datetime import date, timedelta
from typing import Any, Callable

from . import rules

# Fin de l'historique connu pour prevoir la fenetre de test : d_1913 = 2016-04-24.
FIN_HISTORIQUE = date(2016, 4, 24)
# Fenetre de prevision (d_1914 a d_1941) : 2016-04-25 a 2016-05-22.
DEBUT_FENETRE = date(2016, 4, 25)
FIN_FENETRE = date(2016, 5, 22)

# Donnees fictives de forme identique au contrat (mode "mock").
def _date_mock(i: int) -> str:
    """d_i -> sa vraie date (d_1 = 2011-01-29)."""
    return str(date(2011, 1, 29) + timedelta(days=i - 1))


_MOCK_SALES = [
    {"d": f"d_{i}", "date": _date_mock(i), "sales": 2 + (i % 7 == 0)}
    for i in range(1886, 1913)
]
_MOCK_CALENDAR = [
    {"d": f"d_{i}", "date": _date_mock(i), "event_name_1": None,
     "snap_CA": 0, "snap_TX": 0, "snap_WI": 0}
    for i in range(1914, 1942)
]
_MOCK_CALENDAR[13]["event_name_1"] = "Mothers day"  # d_1927 = 2016-05-08
_MOCK_CALENDAR[13]["snap_CA"] = 1                     # jour SNAP fictif en CA et TX
_MOCK_CALENDAR[13]["snap_TX"] = 1
_MOCK_PRIX = 2.5


def _clickhouse() -> bool:
    return os.environ.get("TRACK1_SOURCE", "mock") == "clickhouse"


def _client():
    # Import local : le mode mock ne demande pas clickhouse_connect.
    from data.ch import get_client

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


def get_forecast(item_id: str, store_id: str, model: str = "naive_7d") -> dict[str, Any]:
    """Quantiles q10, median, q90 par jour sur l'horizon de 28 jours, lus dans m5.forecasts.

    Par defaut la prevision naive (baseline) ; passer model="timestral" une fois Timestral pret.
    """
    if _clickhouse():
        # Fenetre d_1914..d_1941 seulement (la table garde aussi le holdout), et pour chaque
        # jour la ligne du dernier run : plusieurs runs du meme modele ne s'additionnent pas.
        lignes = _client().query(
            """
            SELECT d, argMax(q10, created_at), argMax(median, created_at), argMax(q90, created_at)
            FROM m5.forecasts
            WHERE item_id = {item:String} AND store_id = {store:String} AND model = {model:String}
              AND toUInt16OrZero(substring(d, 3)) BETWEEN 1914 AND 1941
            GROUP BY d
            ORDER BY toUInt16OrZero(substring(d, 3))
            """,
            parameters={"item": item_id, "store": store_id, "model": model},
        ).result_rows
        horizon = [{"d": d, "q10": float(a), "median": float(b), "q90": float(c)}
                   for d, a, b, c in lignes]
        return {"item_id": item_id, "store_id": store_id, "model": model, "horizon": horizon}

    jours = []
    for i in range(1914, 1942):
        jours.append({"d": f"d_{i}", "q10": 1.0, "median": 2.0, "q90": 4.0})
    return {"item_id": item_id, "store_id": store_id, "model": "mock", "horizon": jours}


def get_backtest_error(item_id: str, store_id: str, model: str = "naive_7d") -> dict[str, Any]:
    """Erreurs du dernier backtest pour cette serie, lues dans m5.backtest."""
    if not _clickhouse():
        return {"item_id": item_id, "store_id": store_id, "model": "mock",
                "mae": 1.2, "rmse": 2.8, "wrmsse": None}
    lignes = _client().query(
        """
        SELECT model, mae, rmse, wrmsse FROM m5.backtest
        WHERE item_id = {item:String} AND store_id = {store:String} AND model = {model:String}
        ORDER BY created_at DESC LIMIT 1
        """,
        parameters={"item": item_id, "store": store_id, "model": model},
    ).result_rows
    if not lignes:
        return {"item_id": item_id, "store_id": store_id, "model": model,
                "mae": None, "rmse": None, "wrmsse": None}
    nom, mae, rmse, wrmsse = lignes[0]
    return {"item_id": item_id, "store_id": store_id, "model": nom,
            "mae": float(mae), "rmse": float(rmse),
            "wrmsse": float(wrmsse) if wrmsse is not None else None}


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
