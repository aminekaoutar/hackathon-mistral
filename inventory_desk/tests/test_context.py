"""Tests hors reseau : prix, chiffre d'affaires et evenements de la fenetre."""

import os
import unittest
from unittest import mock

from inventory_desk.reorder_agents import pipeline, tools


class TestPrixEtCA(unittest.TestCase):
    def test_ca_est_demande_fois_prix(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            d = pipeline.executer("HOBBIES_1_001", "CA_1", run_id="t")
        cree = [t for t in d.trace if t["outil"] == "compute_order"][0]["sortie"]
        # Mock : mediane 2 par jour sur 28 jours = 56 ; prix mock 2.5 -> CA 140.
        self.assertAlmostEqual(cree["ca_suppose"], 140.0)
        self.assertEqual(cree["prix"], 2.5)
        self.assertEqual(d.rule, "median")  # 140 < seuil 500

    def test_prix_absent_donne_regle_median_sans_crash(self):
        with mock.patch.object(tools, "get_price", return_value={"sell_price": None}):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = pipeline.executer("HOBBIES_1_001", "CA_1", run_id="t")
        cree = [t for t in d.trace if t["outil"] == "compute_order"][0]["sortie"]
        self.assertEqual(cree["ca_suppose"], 0.0)
        self.assertEqual(d.rule, "median")

    def test_regle_q90_au_dessus_du_seuil(self):
        with mock.patch.object(tools, "get_price", return_value={"sell_price": 100.0}):
            with mock.patch.dict(os.environ, {}, clear=True):
                d = pipeline.executer("HOBBIES_1_001", "CA_1", run_id="t")
        self.assertEqual(d.rule, "q90")  # 56 * 100 = 5600 >= 500


class TestEvenements(unittest.TestCase):
    def test_evenement_de_la_fenetre_est_rapporte(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            d = pipeline.executer("HOBBIES_1_001", "CA_1", run_id="t")
        cree = [t for t in d.trace if t["outil"] == "compute_order"][0]["sortie"]
        self.assertEqual(len(cree["evenements"]), 1)
        self.assertEqual(cree["evenements"][0]["evenement"], "Mothers day")
        self.assertIn("Mothers day", d.reasoning)


if __name__ == "__main__":
    unittest.main()
