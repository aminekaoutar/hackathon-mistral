"""Tests hors reseau : lot, journal et repli sans cle Mistral."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from inventory_desk.reorder_agents import batch, llm, pipeline


class TestRepliSansCle(unittest.TestCase):
    def test_sans_cle_rediger_rend_none(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(llm.disponible())
            self.assertIsNone(llm.rediger({"commande": 1}))

    def test_motif_deterministe_cite_la_commande(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            d = pipeline.executer("HOBBIES_1_001", "CA_1", run_id="t")
        self.assertIn(str(d.recommended_order), d.reasoning)
        self.assertIn(d.rule, d.reasoning)


class TestHorizonComplet(unittest.TestCase):
    def test_commande_couvre_la_somme_sur_28_jours(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            d = pipeline.executer("HOBBIES_1_001", "CA_1", run_id="t")
        # Mock : q90 = 4 par jour, median = 2 par jour sur 28 jours.
        cree = [t for t in d.trace if t["outil"] == "compute_order"][0]["sortie"]
        self.assertEqual(cree["q90_periode"], 4.0 * 28)
        self.assertEqual(cree["median_periode"], 2.0 * 28)


class TestLot(unittest.TestCase):
    def test_lot_ecrit_les_decisions_et_compte_les_echecs(self):
        with tempfile.TemporaryDirectory() as tmp:
            sortie = Path(tmp) / "decisions.jsonl"
            couples = [("HOBBIES_1_001", "CA_1"), ("HOBBIES_1_002", "CA_1")]
            with mock.patch.dict(os.environ, {}, clear=True):
                resume = batch.lancer(couples, sortie)
            self.assertEqual(resume["total"], 2)
            self.assertEqual(resume["reussis"], 2)
            self.assertEqual(resume["echecs"], 0)
            lignes = sortie.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lignes), 2)
            self.assertEqual(json.loads(lignes[0])["item_id"], "HOBBIES_1_001")

    def test_un_echec_ne_bloque_pas_le_lot(self):
        original = pipeline.executer

        def faux(item, magasin, run_id):
            if item == "CASSE":
                raise RuntimeError("donnee absente")
            return original("HOBBIES_1_001", "CA_1", run_id=run_id)

        with tempfile.TemporaryDirectory() as tmp:
            sortie = Path(tmp) / "decisions.jsonl"
            with mock.patch.object(pipeline, "executer", side_effect=faux):
                with mock.patch.dict(os.environ, {}, clear=True):
                    resume = batch.lancer([("CASSE", "CA_1"), ("OK", "CA_1")], sortie)
            self.assertEqual(resume["reussis"], 1)
            self.assertEqual(resume["echecs"], 1)
            self.assertEqual(resume["detail_echecs"][0]["item_id"], "CASSE")


if __name__ == "__main__":
    unittest.main()
