# Local API credentials

Copy `.env.example` to `.env` at the repository root and fill in the values
from your team. Keep `.env` local: it is ignored by Git and must never be
committed or pasted into chat.

To load the file into a macOS/Linux terminal session before running an agent:

```bash
set -a
source .env
set +a
```

The Python API client can then read `os.environ["MISTRAL_API_KEY"]`, and the
ClickHouse client can read its own variables from the same environment. If
using an agent runner that loads `.env` itself, follow that runner's setup.

The Timestral forecasting script loads Timestral weights locally and does not
use `MISTRAL_API_KEY`.

# Track 1 : inventory desk

Chaine : ClickHouse -> Timestral (prevision q10 / mediane / q90) -> ClickHouse
-> regle de commande en Python -> Mistral redige la justification -> un humain valide.

```bash
source .venv/bin/activate
python -m track1.forecast_clickhouse --top 10 --write      # une seule fois
python -m track1.calcul_commandes --model timestral-209M
TRACK1_SOURCE=clickhouse TRACK1_MODEL=timestral-209M \
  python -m track1.agents.batch --couples HOBBIES_1_354:CA_1
```

- Les quantites sont calculees par Python, jamais par le LLM.
- `sales_test` n'est jamais lu. Backtest sur d_1886-d_1913.

## Resultats (10 series, timestral-209M)

MAE de 2.8 a 20.2 unites par jour ; 3 series sur 10 sous le seuil du Critic (5).

## Limites connues

- Le stock est suppose (14 jours de demande mediane), pas mesure.
- La commande couvre 28 jours alors que le reassort est hebdomadaire.
- Le seuil MAE du Critic est absolu : il penalise les gros vendeurs.
