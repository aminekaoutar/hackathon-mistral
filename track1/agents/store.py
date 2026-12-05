"""Enregistrement des decisions et validation humaine (regles 2 et 5).

- `enregistrer` : chaque decision redigee est ecrite dans agents/output/decisions.jsonl
  et, en mode ClickHouse, dans m5.decisions avec approved = NULL (en attente d'un humain).
  Cote ClickHouse on passe par l'utilisateur agent : il peut ajouter une decision.
- `valider` : seul un humain l'appelle (bouton de l'interface, commande /approve du
  terminal). Ce n'est jamais un outil du LLM. Cote ClickHouse on passe par l'utilisateur
  equipe, car l'utilisateur agent ne peut pas valider (regle 5).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SORTIE = Path(__file__).resolve().parent / "output"
DECISIONS = SORTIE / "decisions.jsonl"
VALIDATIONS = SORTIE / "approvals.jsonl"

COLONNES = ["run_id", "item_id", "store_id", "recommended_order", "rule",
            "stock_assumed", "reasoning", "approved"]


def _clickhouse() -> bool:
    return os.environ.get("TRACK1_SOURCE", "mock") == "clickhouse"


def _ajouter_ligne(chemin: Path, ligne: dict[str, Any]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


def enregistrer(decision: dict[str, Any]) -> dict[str, Any]:
    """Ecrit une decision en attente. Rend ou elle a ete ecrite, et l'erreur eventuelle."""
    ligne = {**decision, "approved": None}
    _ajouter_ligne(DECISIONS, ligne)
    statut: dict[str, Any] = {"local": str(DECISIONS), "clickhouse": False}
    if _clickhouse():
        try:
            from data_pipeline.ch import get_client

            get_client(agent=True).insert(
                "m5.decisions", [[ligne[c] for c in COLONNES]], column_names=COLONNES
            )
            statut["clickhouse"] = True
        except Exception as erreur:  # la decision reste dans le fichier local
            statut["erreur_clickhouse"] = str(erreur)[:200]
    return statut


def valider(run_id: str, approuve: bool, par: str = "humain") -> dict[str, Any]:
    """Validation ou refus par un humain. Jamais appele par le LLM."""
    ligne = {"run_id": run_id, "approved": approuve, "by": par,
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    _ajouter_ligne(VALIDATIONS, ligne)
    statut: dict[str, Any] = {"local": str(VALIDATIONS), "clickhouse": False}
    if _clickhouse():
        try:
            from data_pipeline.ch import get_client

            # Comme data_pipeline/approve.py : utilisateur equipe, seulement si encore en attente.
            get_client().command(
                "ALTER TABLE m5.decisions UPDATE approved = {ok:Bool} "
                "WHERE run_id = {run:String} AND approved IS NULL",
                parameters={"ok": approuve, "run": run_id},
                settings={"mutations_sync": 1},
            )
            statut["clickhouse"] = True
        except Exception as erreur:
            statut["erreur_clickhouse"] = str(erreur)[:200]
    return statut
