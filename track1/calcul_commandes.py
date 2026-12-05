"""Calcule les commandes a partir des previsions stockees dans m5.forecasts.

Aucun LLM ici : la regle et le calcul sont ceux de l'equipe (agents/rules.py et
agents/tools.compute_order). Par defaut, affiche sans rien ecrire.

Usage, depuis la racine du depot :
    python -m track1.calcul_commandes --model timestral-209M
    python -m track1.calcul_commandes --model timestral-209M --write
"""

from __future__ import annotations

import argparse
import uuid

from .agents import rules, tools

HORIZON = 28
FENETRES = {"forecast": 1914, "holdout": 1886}  # premier jour de chaque fenetre
COLONNES = ["run_id", "item_id", "store_id", "recommended_order",
            "rule", "stock_assumed", "reasoning"]

# argMax : si Timestral a tourne plusieurs fois, seule la derniere valeur compte.
SQL_PREVISIONS = """
SELECT item_id, store_id, count() AS jours, sum(med) AS median, sum(haut) AS q90
FROM (
    SELECT item_id, store_id, d,
           argMax(median, created_at) AS med, argMax(q90, created_at) AS haut
    FROM m5.forecasts
    WHERE model = {model:String} AND d IN {jours:Array(String)}
    GROUP BY item_id, store_id, d
)
GROUP BY item_id, store_id
ORDER BY item_id, store_id
"""

# Dernier prix connu, comme tools.get_price.
SQL_PRIX = """
SELECT item_id, store_id, argMax(sell_price, wm_yr_wk)
FROM m5.prices
WHERE (item_id, store_id) IN (
    SELECT item_id, store_id FROM m5.forecasts WHERE model = {model:String})
GROUP BY item_id, store_id
"""


def calculer(median: float, q90: float, prix: float | None) -> dict:
    """Une serie : totaux sur 28 jours -> regle, stock suppose et quantite."""
    ca = median * prix if prix is not None else 0.0
    regle = rules.choisir_regle(ca)
    stock = rules.stock_suppose(median / HORIZON)
    commande = tools.compute_order(q90=q90, median=median, stock_assumed=stock, rule=regle)
    motif = (f"Regle {regle}. Demande sur {HORIZON} jours : mediane {median:.1f}, "
             f"q90 cumule {q90:.1f}. Stock suppose {stock:.1f}. Commande : {commande}.")
    return {"recommended_order": commande, "rule": regle,
            "stock_assumed": stock, "reasoning": motif}


def lancer(client, model: str, fenetre: str = "forecast", write: bool = False) -> list[dict]:
    debut = FENETRES[fenetre]
    jours = [f"d_{i}" for i in range(debut, debut + HORIZON)]
    parametres = {"model": model, "jours": jours}
    previsions = client.query(SQL_PREVISIONS, parameters=parametres).result_rows
    prix = {(i, s): p for i, s, p in
            client.query(SQL_PRIX, parameters={"model": model}).result_rows}

    run_id = uuid.uuid4().hex[:8]
    decisions = []
    for item, magasin, nb, median, q90 in previsions:
        if nb != HORIZON:
            print(f"IGNORE {item} {magasin} : {nb} jours de prevision au lieu de {HORIZON}")
            continue
        decisions.append({"run_id": run_id, "item_id": item, "store_id": magasin,
                          **calculer(float(median), float(q90), prix.get((item, magasin)))})

    # approved reste NULL : un humain doit valider.
    if write and decisions:
        client.insert("m5.decisions", [[x[c] for c in COLONNES] for x in decisions],
                      column_names=COLONNES)
    return decisions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="timestral-209M")
    parser.add_argument("--fenetre", choices=FENETRES, default="forecast")
    parser.add_argument("--write", action="store_true", help="ecrire dans m5.decisions")
    args = parser.parse_args()
    if args.write and args.fenetre == "holdout":
        parser.error("--write est reserve a la fenetre forecast")

    from data_pipeline.ch import get_client

    decisions = lancer(get_client(agent=True), args.model, args.fenetre, args.write)
    if not decisions:
        raise SystemExit(f"Aucune prevision complete pour le modele {args.model!r}.")
    for x in sorted(decisions, key=lambda x: -x["recommended_order"])[:20]:
        print(f"{x['item_id']:<18}{x['store_id']:<6}{x['recommended_order']:>7}  {x['rule']}")
    suite = "ecrites dans m5.decisions" if args.write else "non ecrites (ajouter --write)"
    print(f"{len(decisions)} commandes {suite}.")


if __name__ == "__main__":
    main()
