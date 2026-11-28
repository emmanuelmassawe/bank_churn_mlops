# Demo script

A 12-minute demo, written as something you can actually say out loud. Timings are
from real runs; the numbers are the measured ones in `docs/VERIFICATION.md`.

**Setup (before anyone is watching):** `python scripts/download_data.py --mode
synthetic`, once. Everything else is generated live.

---

## 0. The frame (1 min, no terminal)

> "Churn models don't fail loudly. They keep returning confident numbers while the
> world moves underneath them. This system's job is to notice that, retrain, and
> prove the new model is better before it touches a customer — or refuse to."

Then say what you are about to show: drift detected → retrain → gate → shadow →
canary 5/25/50/100 → promote, and the same ladder ending in an automatic rollback.

---

## 1. It serves predictions (1 min)

```bash
uvicorn api.app:app --port 8000
curl -s localhost:8000/readyz | jq
curl -s -X POST localhost:8000/v1/predict -H 'content-type: application/json' \
  -d '{"data":[{"CreditScore":619,"Geography":"Germany","Gender":"Female","Age":42,
       "Tenure":2,"Balance":120000.0,"NumOfProducts":1,"HasCrCard":1,
       "IsActiveMember":1,"EstimatedSalary":101348.88,"Satisfaction Score":3,
       "Card_Type":"DIAMOND","Point_Earned":464}]}' | jq
```

Point at three things: `probability` is a real number between 0 and 1 (not a
class label), `served_by` says which model answered, and `request_id` is the key
that feedback will attach to later.

**Say:** "/readyz is a different question from /healthz. Alive but with no model
loaded shouldn't receive traffic, so readiness answers 'can it predict'."

---

## 2. Drift, and the distinction that matters (3 min)

Start with clean traffic:

```bash
python scripts/simulate_drift.py --mode none --requests 800
python -m src.cli monitor | jq '.trigger, .signals.data_drift_share'
```

`false`, `0.0` — **no false alarm**. (If you skip this, the whole demo looks like
it triggers on anything.)

Now shift the inputs:

```bash
python scripts/simulate_drift.py --mode covariate --requests 800
python -m src.cli monitor | jq '{trigger, severity, cols: .signals.data_drift_columns}'
```

`trigger: true`, share `0.444`, columns `[Age, Balance, EstimatedSalary, Geography]`.

**Say:** "That's the easy case. Here's the one that matters." Add a *concept*
drift window — inputs unchanged, only the label relationship moved:

```bash
python scripts/simulate_drift.py --mode concept --requests 800
python -m src.cli monitor | jq '{reason, share: .signals.data_drift_share, recall: .signals.recall}'
```

Data drift **0.0**, and it still triggers, because measured recall fell from
**0.384 to 0.175**.

**This is the slide.** A monitor that only watches inputs would have said "all
clear" while the model missed two thirds of the customers about to leave.

---

## 3. The whole loop (4 min)

```bash
python -m src.cli cycle --force
```

Narrate the stages as they appear:

1. **monitor** — `trigger: true`, severity `high`.
2. **train** — challenger registered, holdout metrics logged to MLflow.
3. **gate** — `passed: true, reasons: ["all guardrails satisfied"]`. Compare on
   the *fixed* holdout so both models see identical rows.
4. **shadow** — `agreement_rate 0.86`, `mean_abs_delta 0.139`. The challenger saw
   real traffic and never answered a request.

**Say:** "If the gate had failed, we stop here and the champion is untouched.
That's the cheap failure."

> **Have this answer ready:** "Why 86% agreement and not 100%?" Because a
> challenger that agrees with the champion on everything *is the same model*.
> Some disagreement is the point — that's why low agreement only holds the
> rollout instead of rolling it back.

---

## 4. Canary, live traffic (2 min)

```bash
curl -s localhost:8000/v1/admin/rollout -H "authorization: Bearer $ADMIN_TOKEN"
```

5%. Send traffic and then read the *log*, not the config:

```bash
# ... 250 requests in a loop ...
python -m src.cli model-info | jq '.rollout'
```

Show that roughly 5% of served rows are `served_by: challenger` (measured:
**32 of 600 = 5.3%**). Then step:

```bash
python -m src.cli canary-advance    # 5 -> 25
python -m src.cli canary-advance    # 25 -> 50
python -m src.cli canary-advance    # 50 -> 100
python -m src.cli canary-advance    # promote
python -m src.cli model-info | jq '.champion.version'
```

Champion moved **v1 → v6** with no restart and no redeploy.

**Say:** "This is application-level, not an ingress feature — which is why it
works on this laptop exactly as it would in a cluster."

---

## 5. The failure path (2 min)

Don't just describe the rollback — trigger it.

```bash
# seed a canary window where the challenger's recall is 0.0 and its error rate is 0
python -m src.cli canary-advance
```

```
ERROR rolling back: live recall fell 100.0% (0.000 vs 1.000)
INFO  rollback: champion -> 1 (was 6)
action: rollback
```

**Say:** "No human, no alert, no pager. The ladder measured that the challenger
was worse on labelled traffic and reverted in one alias flip — and it did *not*
revert just because the two models disagreed."

**If asked "what if the labels are wrong?"** — the honest answer: this signal is
only as good as the feedback loop, which is why the runbook says to check labelled
volume before believing a concept-drift alert.

---

## 6. Close with the numbers that cost money (1 min)

```bash
python scripts/cost_report.py
```

- one prediction: **$0.000000071** (about 14 million per dollar)
- one retrain cycle: **$0.000261**; worst case at the cap: **$0.016/month**
- the whole demo, on this laptop: **$0.00**
- the fixed always-on bill: **$122/month**, and that's the real cost

**Say:** "Optimising the model moves the seventh decimal place. Only scaling to
zero moves the actual bill — so the architecture is built so the demo costs
nothing and the same code runs in production."

---

## Questions to have ready

| question | answer |
|---|---|
| "Isn't PSI just a threshold?" | Yes — and p-value tests flagged 4 of 9 columns on *undrifted* data at n=7000. Measured both ways; ADR-002. |
| "What if the challenger is better but disagrees 30%?" | It holds, and a human decides. Disagreement isn't harm. |
| "How do you avoid retraining in a loop?" | Cooldown 24 h + `MAX_RETRAINS_PER_DAY=2`, in a pure function with tests for each branch. |
| "Where's the GPU?" | Not needed — 13 tabular features, 100 trees, CPU-bound. |
| "What's not tested?" | Docker/kubectl/kind weren't available here; `docs/VERIFICATION.md` marks those `NOT RUN HERE`. |
| "What would you do with 100× traffic?" | Postgres for the store (already implemented), batch endpoint as default, HPA at 70% CPU, and move the log to a queue instead of a table. |
