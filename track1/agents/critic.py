"""Critique avant action (tache 3.2, agent Critic).

Le Critic ne lit que les sorties des autres agents. Il n'a aucun outil.
Il verifie des regles de coherence simples, puis rend un verdict.
Il peut renvoyer le plan une seule fois (le moteur applique cette limite).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Erreur MAE au-dela de laquelle on refuse de s'appuyer sur la prevision.
# Valeur de depart, a fixer avec l'equipe.
MAE_MAX = 5.0


@dataclass
class Verdict:
    ok: bool
    motifs: list[str] = field(default_factory=list)
    renvoyer: bool = False  # vrai si le plan doit etre repris une fois


def critiquer(horizon: list[dict], erreur: dict) -> Verdict:
    """Verifie l'ordre des quantiles jour par jour, puis l'erreur de backtest."""
    motifs: list[str] = []

    if not horizon:
        motifs.append("prevision vide : aucune ligne dans m5.forecasts pour cette serie")

    for jour in horizon:
        q10, med, q90 = jour["q10"], jour["median"], jour["q90"]
        if not (q10 <= med <= q90):
            motifs.append(
                f"{jour['d']} : quantiles non ordonnes (q10={q10}, median={med}, q90={q90})"
            )

    mae = erreur.get("mae")
    if mae is None:
        motifs.append("erreur de backtest absente")
    elif mae > MAE_MAX:
        motifs.append(f"erreur de backtest trop elevee (MAE={mae} > {MAE_MAX})")

    ok = not motifs
    return Verdict(ok=ok, motifs=motifs, renvoyer=not ok)
