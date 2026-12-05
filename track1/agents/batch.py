"""Traitement par lot et journal local des decisions (tache 3.6).

Lance le pipeline sur une liste d'articles et de magasins. Chaque decision
est ecrite dans un fichier JSON Lines local : c'est le substitut de la table
`decisions` de ClickHouse tant que Dev 1 n'a pas livre. Les echecs sont notes
avec leur motif, pour le rapport.

Usage :
    python -m track1.agents.batch --couples HOBBIES_1_001:CA_1 HOBBIES_1_002:CA_1
    python -m track1.agents.batch --fichier couples.txt
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any

from . import pipeline

SORTIE_DEFAUT = Path("track1/output/decisions.jsonl")


def lire_couples(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.fichier:
        lignes = Path(args.fichier).read_text(encoding="utf-8").splitlines()
        texte = [l.strip() for l in lignes if l.strip() and not l.startswith("#")]
    else:
        texte = args.couples or []
    couples = []
    for t in texte:
        item, _, magasin = t.partition(":")
        if not item or not magasin:
            raise SystemExit(f"couple invalide (attendu ITEM:MAGASIN) : {t!r}")
        couples.append((item, magasin))
    return couples


def lancer(couples: list[tuple[str, str]], sortie: Path) -> dict[str, int]:
    sortie.parent.mkdir(parents=True, exist_ok=True)
    lot = uuid.uuid4().hex[:8]
    reussis = 0
    echecs: list[dict[str, str]] = []
    decisions: list[Any] = []

    with sortie.open("a", encoding="utf-8") as f:
        for item, magasin in couples:
            run_id = f"{lot}-{item}-{magasin}"
            try:
                decision = pipeline.executer(item, magasin, run_id=run_id)
            except Exception as erreur:  # on garde le lot, on note l'echec
                echecs.append({"item_id": item, "store_id": magasin, "motif": str(erreur)})
                continue
            f.write(json.dumps(decision.as_dict(), ensure_ascii=False) + "\n")
            decisions.append(decision)
            reussis += 1

    resume = {"lot": lot, "total": len(couples), "reussis": reussis, "echecs": len(echecs)}
    if echecs:
        resume["detail_echecs"] = echecs
    if os.environ.get("TRACK1_SOURCE", "mock") == "clickhouse" and decisions:
        # Chaque decision est aussi ecrite dans m5.decisions (approved reste NULL).
        from . import store

        resume["ecrites_clickhouse"] = store.enregistrer(decisions)
    print(json.dumps(resume, ensure_ascii=False, indent=2))
    return resume


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--couples", nargs="*", help="ITEM:MAGASIN")
    parser.add_argument("--fichier", help="fichier texte, un ITEM:MAGASIN par ligne")
    parser.add_argument("--sortie", type=Path, default=SORTIE_DEFAUT)
    args = parser.parse_args()
    lancer(lire_couples(args), args.sortie)


if __name__ == "__main__":
    main()
