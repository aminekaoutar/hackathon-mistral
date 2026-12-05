import unittest
from types import SimpleNamespace

from agents.calcul_commandes import calculer, lancer


class FauxClient:
    def __init__(self):
        self.inserts = []

    def query(self, sql, parameters):
        if "m5.prices" in sql and "sell_price" in sql:
            return SimpleNamespace(result_rows=[("A", "CA_1", 10.0)])
        return SimpleNamespace(result_rows=[("A", "CA_1", 28, 56.0, 112.0),
                                            ("B", "CA_1", 10, 20.0, 40.0)])

    def insert(self, table, rows, column_names):
        self.inserts.append((table, rows, column_names))


class CalculTests(unittest.TestCase):
    def test_fort_chiffre_d_affaires_utilise_q90(self):
        r = calculer(median=56.0, q90=112.0, prix=10.0)
        self.assertEqual((r["rule"], r["recommended_order"]), ("q90", 84))

    def test_sans_prix_utilise_la_mediane(self):
        r = calculer(median=56.0, q90=112.0, prix=None)
        self.assertEqual((r["rule"], r["recommended_order"]), ("median", 28))

    def test_serie_incomplete_ignoree_et_rien_ecrit_par_defaut(self):
        client = FauxClient()
        self.assertEqual([d["item_id"] for d in lancer(client, "m")], ["A"])
        self.assertEqual(client.inserts, [])

    def test_ecriture(self):
        client = FauxClient()
        lancer(client, "m", write=True)
        table, rows, colonnes = client.inserts[0]
        self.assertEqual(table, "m5.decisions")
        self.assertEqual(len(rows[0]), len(colonnes))
        self.assertNotIn("approved", colonnes)


if __name__ == "__main__":
    unittest.main()
