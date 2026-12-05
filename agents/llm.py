"""Client Mistral pour le Drafter (tache 3.2).

Seul le texte de la decision passe par le LLM. Les chiffres viennent de
`compute_order` et sont donnes au modele comme faits a citer, jamais
recalcules par lui.

Sans cle MISTRAL_API_KEY, `rediger` renvoie None et le pipeline utilise le
texte deterministe : le chemin hors reseau reste complet.

Variables d'environnement :
    MISTRAL_API_KEY   cle API (jamais dans le depot)
    MISTRAL_MODEL     nom du modele (defaut : mistral-large-latest)
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

URL = "https://api.mistral.ai/v1/chat/completions"
DELAI_SECONDES = 30
_ENV = Path(__file__).resolve().parents[1] / ".env"


def _charger_env(chemin: Path = _ENV) -> None:
    """Lit KEY=VALUE depuis .env ; les variables deja presentes dans le shell gagnent."""
    if not chemin.exists():
        return
    for ligne in chemin.read_text().splitlines():
        ligne = ligne.strip().removeprefix("export ")
        if ligne and not ligne.startswith("#") and "=" in ligne:
            cle, valeur = ligne.split("=", 1)
            os.environ.setdefault(cle.strip(), valeur.strip().strip("\"'"))


_charger_env()


def modele() -> str:
    return os.environ.get("MISTRAL_MODEL", "mistral-large-latest")


def disponible() -> bool:
    return bool(os.environ.get("MISTRAL_API_KEY"))


def rediger(faits: dict[str, Any]) -> str | None:
    """Demande une justification en francais, a partir de faits deja calcules.

    Rend None si pas de cle, ou si l'appel echoue : l'appelant garde alors le
    texte deterministe.
    """
    cle = os.environ.get("MISTRAL_API_KEY")
    if not cle:
        return None

    consigne = (
        "Tu rediges la justification d'une commande de reassort. "
        "Cite uniquement les chiffres fournis, sans en inventer ni en recalculer. "
        "Trois phrases maximum."
    )
    corps = {
        "model": modele(),
        "messages": [
            {"role": "system", "content": consigne},
            {"role": "user", "content": json.dumps(faits, ensure_ascii=False)},
        ],
        "temperature": 0.2,
    }
    requete = urllib.request.Request(
        URL,
        data=json.dumps(corps).encode("utf-8"),
        headers={"Authorization": f"Bearer {cle}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(requete, timeout=DELAI_SECONDES) as reponse:
            donnees = json.loads(reponse.read().decode("utf-8"))
        contenu = donnees["choices"][0]["message"]["content"]
        if isinstance(contenu, list):
            # Mistral Large 4 renvoie des blocs (reflexion + texte) : on ne garde que le texte.
            contenu = "".join(
                bloc.get("text", "") for bloc in contenu
                if isinstance(bloc, dict) and bloc.get("type") == "text"
            )
        return contenu.strip() or None
    except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError):
        return None


class ErreurLLM(RuntimeError):
    """Echec d'un appel Mistral pendant la conversation (cle, reseau, reponse)."""


def texte_de(contenu: Any) -> str:
    """Texte d'un message Mistral : chaine, ou blocs (reflexion + texte) pour Large 4."""
    if contenu is None:
        return ""
    if isinstance(contenu, list):
        return "".join(
            bloc.get("text", "") for bloc in contenu
            if isinstance(bloc, dict) and bloc.get("type") == "text"
        )
    return str(contenu)


try:
    from observability import langfuse as _langfuse, observe as _observe
except ImportError:  # observability/ absent : appels non traces
    _observe = None


def discuter(messages: list[dict[str, Any]], outils: list[dict[str, Any]]) -> dict[str, Any]:
    """Un tour de chat Mistral avec appel d'outils, trace dans Langfuse quand c'est possible."""
    if _observe is None:
        return _discuter_brut(messages, outils)

    @_observe(name="chat-turn", as_type="generation", capture_input=False, capture_output=False)
    def _tour_trace(messages: list[dict[str, Any]], outils: list[dict[str, Any]]) -> dict[str, Any]:
        _langfuse.update_current_generation(model=modele(), input=messages)
        resultat = _discuter_brut(messages, outils)
        _langfuse.update_current_generation(output=resultat)
        return resultat

    return _tour_trace(messages, outils)


def _discuter_brut(messages: list[dict[str, Any]], outils: list[dict[str, Any]]) -> dict[str, Any]:
    """Un tour de chat Mistral avec appel d'outils (function calling).

    Rend le message de l'assistant : {"content": str, "tool_calls": [...]}.
    Leve ErreurLLM si pas de cle ou si l'appel echoue : l'orchestrateur le montre.
    """
    cle = os.environ.get("MISTRAL_API_KEY")
    if not cle:
        raise ErreurLLM("MISTRAL_API_KEY absente")
    corps = {
        "model": modele(),
        "messages": messages,
        "tools": outils,
        "tool_choice": "auto",
        "temperature": 0.2,
    }
    requete = urllib.request.Request(
        URL,
        data=json.dumps(corps).encode("utf-8"),
        headers={"Authorization": f"Bearer {cle}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(requete, timeout=DELAI_SECONDES * 2) as reponse:
            donnees = json.loads(reponse.read().decode("utf-8"))
    except urllib.error.HTTPError as erreur:
        detail = erreur.read().decode("utf-8", errors="replace")[:300]
        raise ErreurLLM(f"Mistral HTTP {erreur.code} : {detail}") from erreur
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as erreur:
        raise ErreurLLM(f"appel Mistral impossible : {erreur}") from erreur
    try:
        message = donnees["choices"][0]["message"]
    except (KeyError, IndexError) as erreur:
        raise ErreurLLM(f"reponse Mistral inattendue : {str(donnees)[:300]}") from erreur
    return {"content": texte_de(message.get("content")), "tool_calls": message.get("tool_calls") or []}
