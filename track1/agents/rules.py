"""Regle de decision et hypothese de stock (tache 3.4).

Configuration fixe, ecrite avant tout appel au LLM. Le LLM cite la regle
appliquee ; il ne la choisit pas au hasard et ne calcule aucun chiffre.

- regle "q90"    : commander pour couvrir le q90 (articles a fort chiffre d'affaires)
- regle "median" : commander jusqu'a la mediane (le reste)
- stock suppose : deux semaines de demande mediane (le jeu M5 n'a pas de stock)
"""

from __future__ import annotations

from dataclasses import dataclass

REGLES = ("q90", "median")

# Seuil de chiffre d'affaires sur l'horizon au-dela duquel l'article est
# considere comme a fort enjeu. Valeur de depart, a ajuster avec l'equipe.
SEUIL_FORT_CA = 500.0

# Jours de demande mediane supposes en stock au depart.
JOURS_STOCK_SUPPOSE = 14


@dataclass(frozen=True)
class Decision:
    regle: str
    stock_suppose: float


def choisir_regle(ca_horizon: float) -> str:
    """Regle appliquee a un article selon son chiffre d'affaires prevu."""
    return "q90" if ca_horizon >= SEUIL_FORT_CA else "median"


def stock_suppose(median: float) -> float:
    """Stock de depart suppose : JOURS_STOCK_SUPPOSE jours de demande mediane."""
    return JOURS_STOCK_SUPPOSE * median


def cible_pour(regle: str, q90: float, median: float) -> float:
    """Niveau de stock vise selon la regle."""
    if regle == "q90":
        return q90
    if regle == "median":
        return median
    raise ValueError(f"regle inconnue : {regle!r} (attendu : {REGLES})")
