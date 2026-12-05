"""Orchestrateur et agents (taches 3.2 a 3.3).

Chemin deterministe : les quatre agents appellent les outils dans l'ordre,
le Critic peut renvoyer le plan une fois, puis le Drafter produit la decision.

Le LLM (Mistral Large 4) n'est pas branche ici. Il remplacera uniquement les
fonctions `planifier` et `rediger` ; les outils, la regle et le Critic
restent les memes. Tant que le LLM n'est pas branche, `rediger` produit un
texte fixe qui cite la regle et les chiffres calcules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from . import critic, llm, rules, tools


@dataclass
class Decision:
    run_id: str
    item_id: str
    store_id: str
    recommended_order: int
    rule: str
    stock_assumed: float
    reasoning: str
    approved: bool = False  # un humain valide avant toute action
    trace: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _etape(trace: list[dict[str, Any]], agent: str, outil: str, sortie: Any) -> None:
    trace.append({"agent": agent, "outil": outil, "sortie": sortie})


def agent_donnees(item_id: str, store_id: str, trace: list) -> dict[str, Any]:
    """Data agent : historique et calendrier."""
    ventes = tools.get_sales(item_id, store_id)
    calendrier = tools.get_calendar()
    prix = tools.get_price(item_id, store_id)["sell_price"]
    _etape(trace, "data", "get_sales", f"{len(ventes)} jours")
    _etape(trace, "data", "get_calendar", f"{len(calendrier)} jours")
    _etape(trace, "data", "get_price", prix)
    return {"ventes": ventes, "calendrier": calendrier, "prix": prix}


def agent_prevision(item_id: str, store_id: str, trace: list) -> dict[str, Any]:
    """Forecast agent : quantiles et erreur de backtest."""
    prevision = tools.get_forecast(item_id, store_id)
    erreur = tools.get_backtest_error(item_id, store_id, prevision.get("model"))  # meme modele que la prevision
    _etape(trace, "forecast", "get_forecast", f"{len(prevision['horizon'])} jours")
    _etape(trace, "forecast", "get_backtest_error", erreur)
    return {"horizon": prevision["horizon"], "erreur": erreur, "modele": prevision["model"]}


def agent_critique(prevision: dict[str, Any], trace: list) -> critic.Verdict:
    """Critic : verifie avant toute action."""
    verdict = critic.critiquer(prevision["horizon"], prevision["erreur"])
    _etape(trace, "critic", "critiquer", {"ok": verdict.ok, "motifs": verdict.motifs})
    return verdict


def agent_redacteur(
    item_id: str,
    store_id: str,
    run_id: str,
    prevision: dict[str, Any],
    donnees: dict[str, Any],
    trace: list,
) -> Decision:
    """Drafter : fixe la regle, calcule la quantite par l'outil, redige le motif.

    Les quantiles sont sommes sur les 28 jours : la commande couvre la demande
    de toute la periode, pas seulement le premier jour.
    """
    horizon = prevision["horizon"]
    q90 = sum(j["q90"] for j in horizon)
    median = sum(j["median"] for j in horizon)
    mediane_jour = median / len(horizon)

    # Chiffre d'affaires prevu : demande mediane sur la periode x prix de vente.
    prix = donnees["prix"]
    ca_horizon = median * prix if prix is not None else 0.0
    regle = rules.choisir_regle(ca_horizon)
    stock = rules.stock_suppose(mediane_jour)

    # Evenements et jours SNAP de la fenetre, SNAP de l'Etat du magasin (CA_1 -> snap_CA).
    snap = f"snap_{store_id.split('_')[0]}"
    evenements = [
        {"d": c["d"], "evenement": c["event_name_1"], "snap": bool(c.get(snap))}
        for c in donnees["calendrier"]
        if c.get("event_name_1") or c.get(snap)
    ]

    commande = tools.compute_order(q90=q90, median=median, stock_assumed=stock, rule=regle)
    chiffres = {
        "regle": regle,
        "q90_periode": round(q90, 2),
        "median_periode": round(median, 2),
        "stock_suppose": round(stock, 2),
        "commande": commande,
        "seuil_fort_ca": rules.SEUIL_FORT_CA,
        "ca_suppose": round(ca_horizon, 2),
        "prix": prix,
        "evenements": evenements,
    }
    _etape(trace, "drafter", "compute_order", chiffres)

    # Texte du LLM si disponible ; sinon texte deterministe, qui cite les memes chiffres.
    texte = llm.rediger(chiffres)
    if texte is None:
        texte = (
            f"Regle {regle} appliquee (chiffre d'affaires suppose {ca_horizon:.0f}, "
            f"seuil {rules.SEUIL_FORT_CA:.0f}). Stock suppose {stock:.0f} "
            f"({rules.JOURS_STOCK_SUPPOSE} jours de demande mediane). "
            f"Commande calculee : {commande}."
        )
        if evenements:
            texte += " Evenements sur la periode : " + ", ".join(
                f"{e['d']} {e['evenement'] or 'jour SNAP'}" for e in evenements
            ) + "."
        _etape(trace, "drafter", "texte", "deterministe")
    else:
        _etape(trace, "drafter", "texte", "mistral")
    motif = texte
    return Decision(
        run_id=run_id,
        item_id=item_id,
        store_id=store_id,
        recommended_order=commande,
        rule=regle,
        stock_assumed=stock,
        reasoning=motif,
        trace=trace,
    )


def executer(item_id: str, store_id: str, run_id: str) -> Decision:
    """Une question, un article, un magasin : de bout en bout."""
    trace: list[dict[str, Any]] = []

    donnees = agent_donnees(item_id, store_id, trace)
    prevision = agent_prevision(item_id, store_id, trace)

    verdict = agent_critique(prevision, trace)
    if not verdict.ok:
        # Une seule reprise : on relit la prevision, puis on refuse si elle reste fausse.
        prevision = agent_prevision(item_id, store_id, trace)
        verdict = agent_critique(prevision, trace)
        if not verdict.ok:
            raise RuntimeError(f"prevision rejetee par le Critic : {verdict.motifs}")

    return agent_redacteur(item_id, store_id, run_id, prevision, donnees, trace)
