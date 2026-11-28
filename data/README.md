# data/

Datasets are **not committed** (`*.csv` is gitignored). `make data` creates the
file the pipeline expects:

```
data/customer-churn-Records.csv
```

## Modes

| Mode | When | Command |
|---|---|---|
| synthetic (default) | demo, tests, CI — no network, no credentials | `make data` |
| download | you have a real URL for *Bank Customer Churn Records* | `python scripts/download_data.py --mode download --url <url>` |

The synthetic generator reproduces the exact 18-column schema (`src/schema.py`)
and the real churn drivers — inactive members, 3+ products, low satisfaction,
Germany, high balance — so the model learns a genuine signal and drift demos are
meaningful.

## DVC

`dvc.yaml` tracks this file once `make data` has produced it:

```bash
make data && dvc add data/customer-churn-Records.csv
```

The default remote is a local folder (`.dvc/remote`), so nothing needs cloud
credentials. Point `dvc remote` at S3/GCS for a real deployment.
