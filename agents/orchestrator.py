"""Orchestrateur en texte libre (tache 3.3).

L'utilisateur pose une question en texte libre. Mistral Large (function calling)
planifie, appelle les quatre agents comme outils, puis repond en citant leurs chiffres.

    o = Orchestrateur()
    tour = o.envoyer("Faut-il recommander HOBBIES_1_001 a CA_1 ?")
    tour.reponse    # texte de la reponse
    tour.etapes     # le plan execute : quel agent, quel outil, entree, sortie, duree
    tour.decisions  # decisions redigees pendant ce tour, en attente d'un humain

Regles tenues ici :
- B : le LLM ne calcule rien ; toute quantite vient de compute_order (via draft_decision),
  et les outils donnent deja les totaux et moyennes a citer.
- 5 : aucun outil ne valide une commande. La validation passe par store.valider,
  appele seulement par l'interface (bouton) ou le terminal (/approve).
- Sans cle Mistral, un routeur simple (regex article + magasin) lance les agents
  dans l'ordre fixe : la demo marche hors reseau.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from . import critic, llm, pipeline, rules, store, tools

MAX_APPELS = 10  # appels au LLM par tour, pour eviter une boucle sans fin

MAGASINS = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]
RE_ARTICLE = re.compile(r"\b(?:HOBBIES|HOUSEHOLD|FOODS)_\d_\d{3}\b", re.IGNORECASE)
RE_MAGASIN = re.compile(r"\b(?:CA|TX|WI)_\d\b", re.IGNORECASE)

SYSTEME = f"""You are the orchestrator of an inventory desk for Walmart M5 data (3,049 items, \
10 stores: {", ".join(MAGASINS)}). Item ids look like HOBBIES_1_001, FOODS_3_090, HOUSEHOLD_2_101.
You plan the steps, hand each one to the right agent through a tool call, then answer the user.

Agents (tools):
- ask_data_agent: recent sales history, sell price, events and SNAP days in the forecast window.
- ask_forecast_agent: 28-day forecast quantiles (q10, median, q90) and the backtest error.
- run_critic: checks the forecast before any action (quantiles ordered, error within limit).
- draft_decision: computes the reorder quantity with the fixed rule and records it, pending human approval.

Fixed rules (cite them, never change them):
- Rule "q90" for high-revenue items (forecast revenue over 28 days >= {rules.SEUIL_FORT_CA:.0f}), \
rule "median" for the rest.
- No stock data exists: opening stock is ASSUMED to be {rules.JOURS_STOCK_SUPPOSE} days of median \
demand. Always say it is an assumption.
- The Critic rejects a forecast whose backtest MAE is above {critic.MAE_MAX}.
- Forecast window: 2016-04-25 to 2016-05-22 (d_1914 to d_1941). History ends 2016-04-24.
- Forecasts come from Timestral; if a series has none, a fallback model is used. Always name \
the model given in the tool output ("model").

How to work:
- For a reorder question, call run_critic first, then draft_decision if it passes. \
If the Critic rejects, you may re-check the forecast once, then report the rejection.
- Never do arithmetic and never invent a number: quote only numbers returned by the tools \
(they already give totals and averages). If a number is not in a tool output, say you do not have it.
- You cannot approve or send an order. Every drafted order waits for a human, who approves it \
with the button in the interface. Say so when you draft one.
- If the item or store is missing or unclear, ask the user instead of guessing.
- Answer in the user's language, briefly: the decision, the rule used, the key numbers, \
the assumption, and any events in the window."""


def _fonction(nom: str, description: str, proprietes: dict[str, Any] | None = None) -> dict[str, Any]:
    proprietes = proprietes or {
        "item_id": {"type": "string", "description": "M5 item id, e.g. HOBBIES_1_001"},
        "store_id": {"type": "string", "enum": MAGASINS},
    }
    return {"type": "function", "function": {
        "name": nom, "description": description,
        "parameters": {"type": "object", "properties": proprietes, "required": list(proprietes)},
    }}


OUTILS = [
    _fonction("ask_data_agent", "Data agent: last 56 days of sales (totals and averages included), "
              "sell price, and events / SNAP days of the 28-day forecast window for one item and store."),
    _fonction("ask_forecast_agent", "Forecast agent: 28-day forecast (daily q10, median, q90 and "
              "their 28-day totals) and the latest backtest error (MAE, RMSE, WRMSSE)."),
    _fonction("run_critic", "Critic: checks the forecast of one item and store before any action. "
              "Returns ok and the reasons for a rejection."),
    _fonction("draft_decision", "Drafter: runs the full pipeline (data, forecast, critic, compute_order) "
              "and records a reorder decision pending human approval. Returns the order quantity, "
              "rule, assumed stock and reasoning."),
]

# Agent qui porte chaque outil, pour l'affichage du plan.
AGENT_DE = {"ask_data_agent": "data", "ask_forecast_agent": "forecast",
            "run_critic": "critic", "draft_decision": "drafter"}


@dataclass
class Etape:
    agent: str
    outil: str
    entree: dict[str, Any]
    sortie: Any
    ms: int
    erreur: str | None = None


@dataclass
class Tour:
    question: str
    reponse: str
    etapes: list[Etape] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "mistral"  # "mistral" ou "hors-ligne"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- outils


def _normaliser(item_id: str, store_id: str) -> tuple[str, str]:
    return item_id.strip().upper(), store_id.strip().upper()


def outil_donnees(item_id: str, store_id: str) -> dict[str, Any]:
    ventes = tools.get_sales(item_id, store_id)
    if not ventes:
        raise ValueError(f"aucune vente trouvee pour {item_id} a {store_id} (article ou magasin inconnu ?)")
    calendrier = tools.get_calendar()
    prix = tools.get_price(item_id, store_id)["sell_price"]
    snap = f"snap_{store_id.split('_')[0]}"
    unites = [v["sales"] for v in ventes]
    d28, d7 = unites[-28:], unites[-7:]
    return {
        "item_id": item_id, "store_id": store_id,
        "history_days": len(unites),
        "history_from": ventes[0]["date"], "history_to": ventes[-1]["date"],
        "units_last_28_days": sum(d28),
        "avg_per_day_last_28_days": round(sum(d28) / len(d28), 2),
        "units_last_7_days": sum(d7),
        "days_with_zero_sales_last_28": sum(1 for u in d28 if u == 0),
        "last_7_days": [{"date": v["date"], "sales": v["sales"]} for v in ventes[-7:]],
        "sell_price": prix,
        "window_events": [
            {"d": c["d"], "date": c["date"], "event": c["event_name_1"], "snap": bool(c.get(snap))}
            for c in calendrier if c.get("event_name_1") or c.get(snap)
        ],
    }


def outil_prevision(item_id: str, store_id: str) -> dict[str, Any]:
    prevision = tools.get_forecast(item_id, store_id)
    # Erreur du meme modele que la prevision (Timestral, ou le modele de secours utilise).
    erreur = tools.get_backtest_error(item_id, store_id, prevision.get("model"))
    horizon = prevision["horizon"]
    totaux = {k: round(sum(j[k] for j in horizon), 2) for k in ("q10", "median", "q90")}
    return {
        "item_id": item_id, "store_id": store_id, "model": prevision["model"],
        "requested_model": prevision.get("requested_model", prevision["model"]),
        "days": len(horizon),
        "total_28_days": totaux,
        "median_per_day": round(totaux["median"] / len(horizon), 2) if horizon else None,
        "daily": [{"d": j["d"], "q10": j["q10"], "median": j["median"], "q90": j["q90"]} for j in horizon],
        "backtest": {k: erreur.get(k) for k in ("model", "scope", "mae", "rmse", "wrmsse")},
    }


def outil_critique(item_id: str, store_id: str) -> dict[str, Any]:
    prevision = tools.get_forecast(item_id, store_id)
    erreur = tools.get_backtest_error(item_id, store_id, prevision.get("model"))
    verdict = critic.critiquer(prevision["horizon"], erreur)
    return {"ok": verdict.ok, "reasons": verdict.motifs, "model": prevision.get("model"),
            "mae": erreur.get("mae"), "mae_scope": erreur.get("scope"), "mae_limit": critic.MAE_MAX}


def outil_decision(item_id: str, store_id: str) -> dict[str, Any]:
    run_id = f"chat-{uuid.uuid4().hex[:8]}-{item_id}-{store_id}"
    decision = pipeline.executer(item_id, store_id, run_id=run_id).as_dict()
    trace = decision.pop("trace")
    chiffres = next((t["sortie"] for t in trace if t["outil"] == "compute_order"), {})
    enregistre = store.enregistrer(decision)
    return {
        **decision,
        "approved": None,
        "status": "pending human approval",
        "stock_assumed_note": f"assumption: {rules.JOURS_STOCK_SUPPOSE} days of median demand, no real stock data",
        "figures": chiffres,
        "saved_to": enregistre,
        "pipeline_steps": [f"{t['agent']}.{t['outil']}" for t in trace],
    }


EXECUTEURS: dict[str, Callable[[str, str], dict[str, Any]]] = {
    "ask_data_agent": outil_donnees,
    "ask_forecast_agent": outil_prevision,
    "run_critic": outil_critique,
    "draft_decision": outil_decision,
}


# ---------------------------------------------------------------- orchestrateur


class Orchestrateur:
    """Une conversation. Garde l'historique des messages entre les tours."""

    def __init__(self, appel_llm: Callable[[list, list], dict] | None = None,
                 hors_ligne: bool | None = None):
        self.appel_llm = appel_llm or llm.discuter
        # Hors ligne si pas de cle (et pas de faux LLM injecte pour les tests).
        self.hors_ligne = (not llm.disponible() and appel_llm is None) if hors_ligne is None else hors_ligne
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEME}]
        self.tours: list[Tour] = []
        self.contexte: tuple[str, str] | None = None  # dernier article et magasin, pour le mode hors ligne

    def reinitialiser(self) -> None:
        self.messages = self.messages[:1]
        self.tours = []
        self.contexte = None

    def _executer_outil(self, nom: str, arguments: dict[str, Any], tour: Tour) -> dict[str, Any]:
        debut = time.perf_counter()
        try:
            if nom not in EXECUTEURS:
                raise ValueError(f"outil inconnu : {nom}")
            item_id, store_id = _normaliser(arguments.get("item_id", ""), arguments.get("store_id", ""))
            if not item_id or not store_id:
                raise ValueError("item_id et store_id sont requis")
            sortie = EXECUTEURS[nom](item_id, store_id)
            erreur = None
        except Exception as e:  # l'erreur va au LLM, qui l'explique a l'utilisateur
            sortie, erreur = {"error": str(e)}, str(e)
        ms = int((time.perf_counter() - debut) * 1000)
        tour.etapes.append(Etape(AGENT_DE.get(nom, "?"), nom, arguments, sortie, ms, erreur))
        if nom == "draft_decision" and erreur is None:
            tour.decisions.append(sortie)
        return sortie

    def envoyer(self, question: str) -> Tour:
        if self.hors_ligne:
            tour = self._tour_hors_ligne(question)
        else:
            tour = self._tour_mistral(question)
        self.tours.append(tour)
        return tour

    def _tour_mistral(self, question: str) -> Tour:
        tour = Tour(question=question, reponse="")
        self.messages.append({"role": "user", "content": question})
        for _ in range(MAX_APPELS):
            try:
                message = self.appel_llm(self.messages, OUTILS)
            except llm.ErreurLLM as e:
                tour.reponse = f"Mistral call failed: {e}"
                return tour
            appels = message.get("tool_calls") or []
            assistant: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
            if appels:
                assistant["tool_calls"] = appels
            self.messages.append(assistant)
            if not appels:
                tour.reponse = message.get("content") or ""
                return tour
            for appel in appels:
                fonction = appel.get("function", {})
                nom = fonction.get("name", "")
                try:
                    arguments = fonction.get("arguments") or {}
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                sortie = self._executer_outil(nom, arguments, tour)
                self.messages.append({
                    "role": "tool", "name": nom, "tool_call_id": appel.get("id", ""),
                    "content": json.dumps(sortie, ensure_ascii=False, default=str),
                })
        tour.reponse = "Stopped: too many steps for one question. Try a narrower question."
        return tour

    def _tour_hors_ligne(self, question: str) -> Tour:
        """Sans LLM : on repere article et magasin, puis on lance les agents dans l'ordre fixe."""
        tour = Tour(question=question, reponse="", mode="hors-ligne")
        article = RE_ARTICLE.search(question)
        magasin = RE_MAGASIN.search(question)
        if article or magasin:
            ancien = self.contexte or ("", "")
            self.contexte = (article.group(0).upper() if article else ancien[0],
                             magasin.group(0).upper() if magasin else ancien[1])
        if not self.contexte or not all(self.contexte):
            tour.reponse = ("Offline mode (no MISTRAL_API_KEY): name an item and a store, "
                            "for example \"HOBBIES_1_001 at CA_1\".")
            return tour
        item_id, store_id = self.contexte
        args = {"item_id": item_id, "store_id": store_id}
        donnees = self._executer_outil("ask_data_agent", args, tour)
        if "error" in donnees:
            tour.reponse = f"Data agent failed: {donnees['error']}"
            return tour
        prevision = self._executer_outil("ask_forecast_agent", args, tour)
        verdict = self._executer_outil("run_critic", args, tour)
        if not verdict.get("ok"):
            tour.reponse = f"The Critic rejected the forecast for {item_id} at {store_id}: " + \
                "; ".join(verdict.get("reasons") or [verdict.get("error", "")])
            return tour
        decision = self._executer_outil("draft_decision", args, tour)
        if "error" in decision:
            tour.reponse = f"Drafter failed: {decision['error']}"
            return tour
        tour.reponse = (
            f"Offline mode (no MISTRAL_API_KEY), fixed plan: data, forecast, critic, drafter.\n\n"
            f"**{item_id} at {store_id}: order {decision['recommended_order']} units** "
            f"(rule {decision['rule']}, pending your approval).\n\n"
            f"- Last 28 days: {donnees['units_last_28_days']} units sold.\n"
            f"- Forecast over 28 days: median {prevision['total_28_days']['median']}, "
            f"q90 {prevision['total_28_days']['q90']} (model {prevision['model']}).\n"
            f"- Assumed opening stock: {decision['stock_assumed']:.0f} "
            f"({rules.JOURS_STOCK_SUPPOSE} days of median demand, an assumption).\n\n"
            f"{decision['reasoning']}"
        )
        return tour
