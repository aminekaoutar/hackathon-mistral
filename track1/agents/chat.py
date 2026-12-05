"""Conversation en terminal avec l'orchestrateur.

    python -m track1.agents.chat

Le chat lit toujours les vraies tables ClickHouse (jamais le mock, garde pour les tests).

Commandes : /approve RUN_ID, /reject RUN_ID (validation humaine), /reset, /quit.
L'interface web est dans track1/agents/app.py (streamlit run track1/agents/app.py).
"""

from __future__ import annotations

import json
import os

from . import llm, store
from .orchestrator import Orchestrateur


def afficher_tour(tour) -> None:
    for i, e in enumerate(tour.etapes, 1):
        etat = f"ERROR {e.erreur}" if e.erreur else "ok"
        print(f"  {i}. [{e.agent}] {e.outil}({e.entree.get('item_id')}, {e.entree.get('store_id')}) "
              f"{e.ms} ms {etat}")
    print(f"\n{tour.reponse}\n")
    for d in tour.decisions:
        print(f"  pending: {d['run_id']}  order {d['recommended_order']}  rule {d['rule']}"
              f"  -> /approve {d['run_id']}  or  /reject {d['run_id']}")


def main() -> None:
    os.environ["TRACK1_SOURCE"] = "clickhouse"
    o = Orchestrateur()
    mode = "offline (no MISTRAL_API_KEY)" if o.hors_ligne else f"Mistral {llm.modele()}"
    print(f"Inventory desk. Mode: {mode}. Data: live ClickHouse.")
    print("Ask in free text, e.g. 'Should I reorder HOBBIES_1_001 at CA_1?'. /quit to leave.\n")
    while True:
        try:
            texte = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not texte:
            continue
        if texte in ("/quit", "/exit"):
            break
        if texte == "/reset":
            o.reinitialiser()
            print("New conversation.\n")
            continue
        if texte.startswith(("/approve ", "/reject ")):
            commande, _, run_id = texte.partition(" ")
            statut = store.valider(run_id.strip(), commande == "/approve", par="terminal")
            print(json.dumps(statut, ensure_ascii=False), "\n")
            continue
        afficher_tour(o.envoyer(texte))


if __name__ == "__main__":
    main()
