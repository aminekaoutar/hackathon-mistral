"""Interface de chat de l'Inventory Desk (Streamlit).

    streamlit run agents/app.py

Texte libre -> orchestrateur Mistral -> agents. Chaque reponse montre le plan execute
(quel agent, quel outil, duree) et les decisions redigees, que seul un humain valide.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit lance ce fichier seul

import streamlit as st  # noqa: E402

from agents import critic, llm, rules, store  # noqa: E402
from agents.orchestrator import Orchestrateur  # noqa: E402

st.set_page_config(page_title="Inventory Desk", page_icon="📦", layout="wide")

COULEUR = {"data": "blue", "forecast": "violet", "critic": "orange", "drafter": "green", "?": "gray"}
EXEMPLES = [
    "Should I reorder HOBBIES_1_001 at CA_1?",
    "What does the forecast look like for FOODS_3_090 at TX_2, and is it reliable?",
    "Are there events or SNAP days in the forecast window for HOUSEHOLD_1_118 at WI_1?",
]


def etat():
    if "orchestrateur" not in st.session_state:
        st.session_state.orchestrateur = Orchestrateur()
        st.session_state.validations = {}
    return st.session_state.orchestrateur


def barre_laterale(o: Orchestrateur) -> None:
    with st.sidebar:
        st.header("📦 Inventory Desk")
        st.caption("Mistral × ClickHouse · M5 forecast window 2016-04-25 → 2016-05-22")

        source = st.radio(
            "Data source", ["mock", "clickhouse"],
            index=0 if os.environ.get("TRACK1_SOURCE", "mock") != "clickhouse" else 1,
            help="mock: fixed sample data, offline. clickhouse: live m5.* tables.",
        )
        os.environ["TRACK1_SOURCE"] = source

        if o.hors_ligne:
            st.warning("No MISTRAL_API_KEY: offline mode, fixed plan (data → forecast → critic → drafter).")
        else:
            st.success(f"Orchestrator: {llm.modele()}")

        st.subheader("Decision rule")
        st.markdown(
            f"- **q90** if forecast revenue ≥ {rules.SEUIL_FORT_CA:.0f}, else **median**\n"
            f"- Opening stock **assumed**: {rules.JOURS_STOCK_SUPPOSE} days of median demand\n"
            f"- Critic rejects MAE > {critic.MAE_MAX}\n"
            f"- Quantities come only from `compute_order`; the LLM never computes\n"
            f"- Every order waits for a human"
        )

        st.subheader("Try")
        for exemple in EXEMPLES:
            if st.button(exemple, use_container_width=True):
                st.session_state.a_envoyer = exemple

        if st.button("New conversation", type="secondary", use_container_width=True):
            o.reinitialiser()
            st.session_state.validations = {}
            st.rerun()


def afficher_plan(tour) -> None:
    if not tour.etapes:
        return
    total = sum(e.ms for e in tour.etapes)
    erreurs = sum(1 for e in tour.etapes if e.erreur)
    titre = f"Plan · {len(tour.etapes)} steps · {total} ms" + (f" · {erreurs} error(s)" if erreurs else "")
    with st.expander(titre, expanded=False):
        for i, e in enumerate(tour.etapes, 1):
            couleur = COULEUR.get(e.agent, "gray")
            etat = f":red[error: {e.erreur}]" if e.erreur else ":green[ok]"
            st.markdown(
                f"**{i}.** :{couleur}-background[{e.agent}] `{e.outil}`"
                f"({e.entree.get('item_id')}, {e.entree.get('store_id')}) · {e.ms} ms · {etat}"
            )
            with st.popover("output"):
                st.json(e.sortie, expanded=1)


def afficher_decision(d: dict) -> None:
    run_id = d["run_id"]
    validations = st.session_state.validations
    with st.container(border=True):
        st.markdown(f"**Reorder decision · {d['item_id']} at {d['store_id']}**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Recommended order", f"{d['recommended_order']} units")
        c2.metric("Rule", d["rule"])
        c3.metric("Opening stock (assumed)", f"{d['stock_assumed']:.0f}")
        chiffres = d.get("figures") or {}
        if chiffres:
            st.caption(
                f"28-day forecast: median {chiffres.get('median_periode')} · q90 {chiffres.get('q90_periode')} · "
                f"forecast revenue {chiffres.get('ca_suppose')} at price {chiffres.get('prix')}"
            )
        st.write(d["reasoning"])
        enregistre = d.get("saved_to") or {}
        if enregistre.get("erreur_clickhouse"):
            st.caption(f":orange[Not saved to ClickHouse: {enregistre['erreur_clickhouse']}]")
        st.caption(f"run_id `{run_id}`")

        if run_id in validations:
            if validations[run_id]:
                st.success("Approved by a human.")
            else:
                st.error("Rejected by a human.")
            return
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("✅ Approve", key=f"ok-{run_id}", type="primary"):
            store.valider(run_id, True, par="interface")
            validations[run_id] = True
            st.rerun()
        if b2.button("❌ Reject", key=f"non-{run_id}"):
            store.valider(run_id, False, par="interface")
            validations[run_id] = False
            st.rerun()
        st.caption("Pending: the agents cannot approve an order.")


def afficher_tour(tour) -> None:
    with st.chat_message("user"):
        st.write(tour.question)
    with st.chat_message("assistant", avatar="📦"):
        afficher_plan(tour)
        st.markdown(tour.reponse or "_(no answer)_")
        for d in tour.decisions:
            afficher_decision(d)


def main() -> None:
    o = etat()
    barre_laterale(o)

    st.title("Inventory Desk")
    st.caption("Ask about any item and store in free text. The orchestrator plans the steps and "
               "hands them to the data, forecast, critic and drafter agents.")

    for tour in o.tours:
        afficher_tour(tour)

    question = st.chat_input("e.g. Should I reorder HOBBIES_1_001 at CA_1?")
    question = question or st.session_state.pop("a_envoyer", None)
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant", avatar="📦"):
            with st.spinner("The agents are working…"):
                o.envoyer(question)
        st.rerun()


main()
