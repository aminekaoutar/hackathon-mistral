"""Tests hors reseau des agents Track 1 (unittest, sans dependance)."""

import math
import unittest

from inventory_desk.reorder_agents import critic, pipeline, rules, tools


class TestCompute(unittest.TestCase):
    def test_regle_median(self):
        # cible 2, stock 14*2=28 -> 0 : pas de commande
        self.assertEqual(tools.compute_order(q90=4, median=2, stock_assumed=28, rule="median"), 0)
        # cible 2, stock 1 -> 1
        self.assertEqual(tools.compute_order(q90=4, median=2, stock_assumed=1, rule="median"), 1)

    def test_regle_q90_arrondi_au_superieur(self):
        self.assertEqual(tools.compute_order(q90=4.2, median=2, stock_assumed=0, rule="q90"), math.ceil(4.2))

    def test_regle_inconnue(self):
        with self.assertRaises(ValueError):
            rules.cible_pour("n_importe_quoi", q90=1, median=1)

    def test_choix_de_regle(self):
        self.assertEqual(rules.choisir_regle(rules.SEUIL_FORT_CA), "q90")
        self.assertEqual(rules.choisir_regle(rules.SEUIL_FORT_CA - 1), "median")


class TestCritic(unittest.TestCase):
    def test_quantiles_ordonnes_et_erreur_ok(self):
        horizon = [{"d": "d_1", "q10": 1, "median": 2, "q90": 4}]
        v = critic.critiquer(horizon, {"mae": 1.0})
        self.assertTrue(v.ok)
        self.assertFalse(v.renvoyer)

    def test_quantiles_desordonnes(self):
        horizon = [{"d": "d_1", "q10": 3, "median": 2, "q90": 4}]
        v = critic.critiquer(horizon, {"mae": 1.0})
        self.assertFalse(v.ok)
        self.assertTrue(v.renvoyer)

    def test_erreur_trop_elevee(self):
        horizon = [{"d": "d_1", "q10": 1, "median": 2, "q90": 4}]
        v = critic.critiquer(horizon, {"mae": critic.MAE_MAX + 1})
        self.assertFalse(v.ok)

    def test_erreur_absente(self):
        horizon = [{"d": "d_1", "q10": 1, "median": 2, "q90": 4}]
        v = critic.critiquer(horizon, {"mae": None})
        self.assertFalse(v.ok)


class TestPipeline(unittest.TestCase):
    def test_bout_en_bout_sur_donnees_fictives(self):
        d = pipeline.executer("HOBBIES_1_001", "CA_1", run_id="test-1")
        self.assertIn(d.rule, rules.REGLES)
        self.assertGreaterEqual(d.recommended_order, 0)
        self.assertFalse(d.approved)  # un humain valide toujours
        self.assertEqual(d.stock_assumed, rules.stock_suppose(2.0))  # mediane fictive = 2
        agents = {t["agent"] for t in d.trace}
        self.assertEqual(agents, {"data", "forecast", "critic", "drafter"})

    def test_la_commande_vient_de_compute_order(self):
        d = pipeline.executer("HOBBIES_1_001", "CA_1", run_id="test-2")
        cree = [t for t in d.trace if t["outil"] == "compute_order"][0]["sortie"]["commande"]
        self.assertEqual(d.recommended_order, cree)


if __name__ == "__main__":
    unittest.main()
