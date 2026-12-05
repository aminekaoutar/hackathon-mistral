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
_ENV = Path(__file__).resolve().parents[2] / ".env"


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
    except (OSError, KeyError, IndexError, json.JSONDecodeError):
        # OSError couvre URLError, les delais depasses (TimeoutError) et les coupures reseau.
        return None
