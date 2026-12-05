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