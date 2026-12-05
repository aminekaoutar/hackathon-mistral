"""Enregistrement des decisions dans m5.decisions (ClickHouse).

Ecrit avec get_client(agent=True) : l'utilisateur agent peut ajouter des decisions,
mais ne peut pas les approuver (regle 5). La colonne `approved` reste NULL : c'est
un humain qui la renseigne, jamais le pipeline.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

COLONNES = [
    "run_id", "item_id", "store_id", "recommended_order", "rule",
    "stock_assumed", "reasoning", "approved", "created_at",
]


def enregistrer(decisions: list[Any], client=None) -> int:
    """Insere les decisions (objets Decision ou dicts). Rend le nombre de lignes ecrites."""
    if not decisions:
        return 0
    if client is None:
        from data_pipeline.ch import get_client

        client = get_client(agent=True)
    maintenant = datetime.now(timezone.utc).replace(tzinfo=None)
    lignes = []
    for d in decisions:
        get = d.get if isinstance(d, dict) else (lambda k, _d=d: getattr(_d, k))
        lignes.append([
            get("run_id"), get("item_id"), get("store_id"), int(get("recommended_order")),
            get("rule"), float(get("stock_assumed")), get("reasoning"), None, maintenant,
        ])
    client.insert("m5.decisions", lignes, column_names=COLONNES)
    return len(lignes)
