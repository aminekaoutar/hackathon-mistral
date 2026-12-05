"""Tests hors reseau de l'orchestrateur en texte libre (faux LLM scripte)."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from track1.agents import critic, orchestrator, store, tools
from track1.agents.orchestrator import Orchestrateur


def appel(nom, item="HOBBIES_1_001", magasin="CA_1", id_="c1"):
    return {"id": id_, "type": "function",
            "function": {"name": nom, "arguments": json.dumps({"item_id": item, "store_id": magasin})}}


class FauxLLM:
    """Rend les reponses prevues, une par appel, et garde les messages recus."""

    def __init__(self, reponses):
        self.reponses = list(reponses)
        self.recus = []

    def __call__(self, messages, outils):
        self.recus.append([dict(m) for m in messages])
        return self.reponses.pop(0)


class BaseTemp(unittest.TestCase):
    def setUp(self):
        self.dossier = tempfile.TemporaryDirectory()
        d = Path(self.dossier.name)
        self.patches = [
            mock.patch.object(store, "DECISIONS", d / "decisions.jsonl"),
            mock.patch.object(store, "VALIDATIONS", d / "approvals.jsonl"),
            mock.patch.dict(os.environ, {"TRACK1_SOURCE": "mock"}),
            mock.patch("track1.agents.llm.rediger", return_value=None),  # pas de reseau dans le Drafter
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.dossier.cleanup()


class TestOrchestrateurMistral(BaseTemp):
    def test_plan_outils_puis_reponse(self):
        faux = FauxLLM([
            {"content": "", "tool_calls": [appel("run_critic", id_="a")]},
            {"content": "", "tool_calls": [appel("draft_decision", id_="b")]},
            {"content": "Order drafted, pending your approval.", "tool_calls": []},
        ])
        o = Orchestrateur(appel_llm=faux)
        tour = o.envoyer("Should I reorder HOBBIES_1_001 at CA_1?")

        self.assertEqual(tour.reponse, "Order drafted, pending your approval.")
        self.assertEqual([e.agent for e in tour.etapes], ["critic", "drafter"])
        self.assertEqual(len(tour.decisions), 1)
        d = tour.decisions[0]
        self.assertIsNone(d["approved"])
        self.assertEqual(d["recommended_order"], d["figures"]["commande"])  # rule B
        # Les resultats d'outils reviennent au LLM avec leur tool_call_id.
        outils_renvoyes = [m for m in faux.recus[-1] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in outils_renvoyes], ["a", "b"])
        # La decision est ecrite en attente.
        ligne = json.loads(store.DECISIONS.read_text().splitlines()[0])
        self.assertIsNone(ligne["approved"])

    def test_historique_garde_entre_les_tours(self):
        faux = FauxLLM([{"content": "Hello", "tool_calls": []},
                        {"content": "Again", "tool_calls": []}])
        o = Orchestrateur(appel_llm=faux)
        o.envoyer("hi")
        o.envoyer("and now?")
        roles = [m["role"] for m in faux.recus[-1]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])

    def test_erreur_outil_rendue_au_llm(self):
        faux = FauxLLM([
            {"content": "", "tool_calls": [appel("ask_data_agent", item="", id_="x")]},
            {"content": "Which item?", "tool_calls": []},
        ])
        tour = Orchestrateur(appel_llm=faux).envoyer("reorder?")
        self.assertIsNotNone(tour.etapes[0].erreur)
        renvoi = json.loads([m for m in faux.recus[-1] if m["role"] == "tool"][0]["content"])
        self.assertIn("error", renvoi)

    def test_aucun_outil_ne_valide(self):
        noms = {o["function"]["name"] for o in orchestrator.OUTILS}
        self.assertEqual(noms, set(orchestrator.EXECUTEURS))
        self.assertFalse(any("approv" in n for n in noms))

    def test_boucle_limitee(self):
        faux = FauxLLM([{"content": "", "tool_calls": [appel("run_critic")]}] * orchestrator.MAX_APPELS)
        tour = Orchestrateur(appel_llm=faux).envoyer("loop")
        self.assertEqual(len(tour.etapes), orchestrator.MAX_APPELS)
        self.assertIn("too many steps", tour.reponse)

    def test_outils_donnent_les_totaux(self):
        p = orchestrator.outil_prevision("HOBBIES_1_001", "CA_1")
        self.assertEqual(p["total_28_days"]["median"], 56.0)  # 28 jours x 2.0 (mock)
        self.assertEqual(p["median_per_day"], 2.0)
        donnees = orchestrator.outil_donnees("HOBBIES_1_001", "CA_1")
        self.assertEqual([e["event"] for e in donnees["window_events"]], ["Mothers day"])


class TestHorsLigne(BaseTemp):
    def test_routeur_lance_les_quatre_agents(self):
        o = Orchestrateur(hors_ligne=True)
        tour = o.envoyer("should I reorder hobbies_1_001 at ca_1 ?")
        self.assertEqual([e.agent for e in tour.etapes], ["data", "forecast", "critic", "drafter"])
        self.assertEqual(tour.mode, "hors-ligne")
        self.assertIn("pending your approval", tour.reponse)

    def test_contexte_garde(self):
        o = Orchestrateur(hors_ligne=True)
        o.envoyer("HOBBIES_1_001 at CA_1")
        tour = o.envoyer("and at TX_2?")
        self.assertEqual(tour.etapes[0].entree, {"item_id": "HOBBIES_1_001", "store_id": "TX_2"})

    def test_sans_article(self):
        tour = Orchestrateur(hors_ligne=True).envoyer("hello")
        self.assertEqual(tour.etapes, [])


class TestCorrectifs(BaseTemp):
    def test_critic_rejette_prevision_vide(self):
        self.assertFalse(critic.critiquer([], {"mae": 1.0}).ok)

    def test_snap_selon_etat_du_magasin(self):
        cal = tools.get_calendar()
        self.assertIn("snap_WI", cal[0])
        wi = orchestrator.outil_donnees("HOBBIES_1_001", "WI_1")["window_events"]
        self.assertFalse(any(e["snap"] for e in wi))  # le jour SNAP fictif est CA et TX
        tx = orchestrator.outil_donnees("HOBBIES_1_001", "TX_2")["window_events"]
        self.assertTrue(any(e["snap"] for e in tx))

    def test_validation_humaine(self):
        statut = store.valider("run-1", True, par="test")
        self.assertFalse(statut["clickhouse"])
        ligne = json.loads(store.VALIDATIONS.read_text())
        self.assertEqual((ligne["run_id"], ligne["approved"]), ("run-1", True))


if __name__ == "__main__":
    unittest.main()
