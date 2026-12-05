import unittest
from types import SimpleNamespace

import numpy as np

from forecast.forecast_clickhouse import contexte, lancer, nom_modele


class FauxModele:
    def __init__(self):
        self.contextes = []

    def forecast(self, x, prediction_length):
        self.contextes.append(x)
        niveaux = {0.1: 1.0, 0.5: 2.0, 0.9: 3.0}
        return SimpleNamespace(
            quantile=lambda q: np.full((len(x), 1, prediction_length), niveaux[q]))


class FauxClient:
    def __init__(self):
        self.inserts = {}

    def query(self, sql, parameters):
        ventes = [0] * 3 + [5] * 1910
        return SimpleNamespace(result_rows=[("A", "CA_1", ventes)])

    def insert(self, table, rows, column_names):
        self.inserts[table] = (rows, column_names)


class ForecastTests(unittest.TestCase):
    def test_nom(self):
        self.assertEqual(nom_modele("mistralai/Timestral-209M"), "timestral-209M")

    def test_contexte_retire_les_zeros_et_aligne_a_droite(self):
        x = contexte([np.array([0, 0, 1, 0]), np.array([1, 2, 3, 4])])
        self.assertTrue(np.isnan(x[0, :2]).all())
        self.assertEqual(x[0, 2:].tolist(), [1, 0])

    def test_backtest_sans_fuite_et_ecriture(self):
        client, modele = FauxClient(), FauxModele()
        lancer(client, modele, "timestral-5M", [("A", "CA_1")], write=True)
        self.assertEqual([c.shape[1] for c in modele.contextes], [1882, 1910])
        erreurs, _ = client.inserts["m5.backtest"]
        self.assertEqual(erreurs[0][3], 3.0)
        previsions, colonnes = client.inserts["m5.forecasts"]
        self.assertEqual((len(previsions), previsions[0][2], previsions[-1][2]),
                         (28, "d_1914", "d_1941"))
        self.assertEqual(len(previsions[0]), len(colonnes))

    def test_rien_ecrit_par_defaut(self):
        client = FauxClient()
        lancer(client, FauxModele(), "m", [("A", "CA_1")], write=False)
        self.assertEqual(client.inserts, {})

    def test_serie_inconnue(self):
        with self.assertRaises(ValueError):
            lancer(FauxClient(), FauxModele(), "m", [("A", "CA_1"), ("Z", "CA_1")], write=False)


if __name__ == "__main__":
    unittest.main()
