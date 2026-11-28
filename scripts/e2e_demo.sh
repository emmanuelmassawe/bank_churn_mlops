#!/usr/bin/env bash
# End-to-end demo of the whole loop, on one laptop, no cloud:
#
#   train champion -> inject drift -> detect -> retrain -> gate -> shadow
#   -> canary 5% -> 25% -> 50% -> 100% -> promote
#
# Every number printed here is produced by the run; nothing is hard-coded.
# Requires the API to be running (or pass --start to let this script run it).
#
#   ./scripts/e2e_demo.sh                 # uses localhost:8000
#   API_URL=http://localhost:8013 ./scripts/e2e_demo.sh
#   ./scripts/e2e_demo.sh --clean         # fresh MLflow DB and prediction log

set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"
PY="${PY:-python}"
WORK="${WORK:-/tmp/e2e}"
CLEAN=0
[[ "${1:-}" == "--clean" ]] && CLEAN=1

say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
num() { "$PY" -c "import json,sys; d=json.load(sys.stdin); print(json.dumps(d, indent=2)[:1200])"; }

mkdir -p "$WORK"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///$WORK/mlflow.db}"
export MONITORING_DIR="${MONITORING_DIR:-$WORK/monitoring}"
export REPORTS_DIR="${REPORTS_DIR:-$WORK/reports}"
export SQLITE_PATH="${SQLITE_PATH:-$WORK/predictions.db}"
export ADMIN_TOKEN="${ADMIN_TOKEN:-demo-admin-token}"

if [[ $CLEAN == 1 ]]; then
  say "clean slate"
  rm -rf "$WORK" && mkdir -p "$WORK"
  echo "removed $WORK"
fi

say "0. environment"
echo "MLflow      : $MLFLOW_TRACKING_URI"
echo "predictions : $SQLITE_PATH"
echo "API         : $API_URL"

say "1. bootstrap champion"
"$PY" -m src.cli train --bootstrap | tail -20

say "2. inject covariate drift (inputs shift, labels still valid)"
"$PY" scripts/simulate_drift.py --mode covariate --requests 800 --seed 5 | tail -2

say "3. monitor: what does the system think?"
set +e
"$PY" -m src.cli monitor | tee "$WORK/monitor.json" | head -40
MONITOR_RC=${PIPESTATUS[0]}
set -e
echo "exit code $MONITOR_RC (10 means 'retrain requested')"

say "4. full cycle: retrain -> gate -> shadow -> canary"
"$PY" -m src.cli cycle --force | tee "$WORK/cycle.json" | head -60

CANARY_VERSION=$("$PY" -c "import json;print(json.load(open('$WORK/cycle.json')).get('challenger_version',''))")
echo "canary version: $CANARY_VERSION"

say "5. live traffic through the API at 5% canary"
for i in $(seq 1 400); do
  AGE=$(( 25 + (i % 45) ))
  BAL=$(( 1000 + (i * 137) % 150000 ))
  curl -s -o /dev/null -X POST "$API_URL/v1/predict" \
    -H 'content-type: application/json' \
    -d "{\"data\":[{\"CreditScore\":650,\"Geography\":\"Germany\",\"Gender\":\"Female\",\"Age\":$AGE,\"Tenure\":3,\"Balance\":$BAL,\"NumOfProducts\":1,\"HasCrCard\":1,\"IsActiveMember\":1,\"EstimatedSalary\":95000.0,\"Satisfaction Score\":3,\"Card_Type\":\"GOLD\",\"Point_Earned\":500}]}"
done
echo "400 requests sent"

say "6. step the canary ladder (5 -> 25 -> 50 -> 100)"
for step in 1 2 3 4; do
  echo "--- advance $step ---"
  "$PY" -m src.cli canary-advance | head -12
  # Feed each step with fresh traffic so the next window is not empty.
  for i in $(seq 1 200); do
    AGE=$(( 30 + (i % 40) ))
    curl -s -o /dev/null -X POST "$API_URL/v1/predict" \
      -H 'content-type: application/json' \
      -d "{\"data\":[{\"CreditScore\":600,\"Geography\":\"France\",\"Gender\":\"Male\",\"Age\":$AGE,\"Tenure\":5,\"Balance\":0.0,\"NumOfProducts\":2,\"HasCrCard\":1,\"IsActiveMember\":0,\"EstimatedSalary\":88000.0,\"Satisfaction Score\":4,\"Card_Type\":\"SILVER\",\"Point_Earned\":400}]}"
  done
done

say "7. final registry state"
"$PY" -m src.cli model-info | head -40

say "done"
echo "artifacts: $WORK"
echo "monitoring reports: $REPORTS_DIR"
