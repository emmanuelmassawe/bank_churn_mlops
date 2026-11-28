# Interview notes

What I would actually say, and what I would not claim. Written after building
this, partly as a record of the things that went wrong — because those are the
interesting answers.

---

## The 60-second version

"I built a churn model that can tell when it has gone stale, retrain itself, and
prove the new model is better before a customer sees it — or refuse to. The
interesting part isn't the model (a 100-tree forest, 0.70 ROC-AUC on synthetic
data). It's the machinery around it: drift detection that separates *inputs
moved* from *the world moved*, a quality gate on a fixed holdout, a shadow period,
a canary ladder that promotes at 100% or rolls back on measured harm, and every
one of those decisions unit-tested as a pure function.

It runs on a laptop with no cloud account. CI needs no secrets at all."

---

## The questions I want to be asked

### "What's the hardest bug you hit?"

Three, and all three were found by *running* things, not by tests:

**1. My drift detector was screaming at nothing.** On genuinely unchanged data,
Evidently's default tests flagged 4 of 9 columns — a 44% drift share on a run I'd
built specifically to prove "no drift". K-S and chi-square are p-value tests: at
n=7000 almost any difference is "significant", which is a different question from
"big enough to matter". I switched to effect sizes (PSI for numeric,
Jensen-Shannon for categorical) and the same data gave **0.000**, while the
deliberately shifted window still gave 0.444.

**2. My model was 13× slower than it needed to be.** p50 was 240 ms per request.
The forest was trained with `n_jobs=-1` and served unchanged, so every single-row
prediction spun up a thread pool, distributed 100 trees over it, and waited. For
one row that's pure overhead. `n_jobs=1` at load time → **17.9 ms**. The lesson:
the model isn't always the slow part, and "parallel is faster" is false at n=1.

**3. My MLflow model didn't have `predict_proba`.** `pyfunc.load_model()` returns
a `PyFuncModel` with only `predict()`. Every `/v1/predict` response had
`probability: 0.0`, and — worse — quietly, the canary comparison and prediction
drift were comparing hard labels. Unwrapping with `get_raw_model()` fixed it. The
thing I'd emphasise: the bug was *silent*. It didn't crash, it returned a valid
response with a useless number. That's why there's now a test that asserts all
three call sites go through one helper.

### "Why not just retrain on a schedule?"

I do — `ct.yml` runs nightly. But the interesting part is that it *no-ops* unless
monitoring reported drift, and there's a 24-hour cooldown plus a two-per-day cap.
Untargeted retraining burns compute to produce models that are marginally
different and no better; the gate then rejects most of them and you've paid for
nothing. The trigger is the cheap part; the gate is what makes retraining safe.

### "How do you know the new model is better?"

Three independent checks, each answering a different question:

1. **Fixed holdout** — same rows for every model ever compared. If the holdout
   moved, gate decisions would be meaningless. There's a test asserting it's
   byte-identical across runs.
2. **Shadow** — the challenger scores real traffic and never answers. Agreement
   and probability shift catch "it behaves differently than we understand".
3. **Canary** — 5/25/50/100 with error rate and *measured recall* on labelled
   traffic. Only evidence of harm rolls back.

And I'd flag the honest limit: with synthetic data these numbers are internally
consistent but not commercially meaningful.

### "What would you do differently?"

I'd build the label loop first. Concept drift is undetectable without labels, and
I added the feedback endpoint before I understood that — I had a drift monitor
that could only see inputs, which is exactly the failure it was meant to prevent.
Retrofitting the label path touched the store, the API, the simulator and the
training flow.

I'd also not trust a default in a monitoring library. Both of my worst drift bugs
were "the library did something reasonable and I didn't check."

---

## Things I will say "I don't know" to

Being precise about this is more persuasive than bluffing:

- **"Is 0.70 ROC-AUC good?"** Can't say — the data is generated, with a
  deliberately planted `Complain → Exited` leak that I drop. The number validates
  the pipeline, not the modelling.
- **"How does it perform at 10k req/s?"** Measured 104 req/s on 2 vCPU; I have not
  run it past that, and p99 at concurrency 32 (588 ms) suggests it would not be
  pretty without replicas.
- **"Has this run on a real cluster?"** No. Docker, kubectl and kind weren't
  available in my environment. The manifests are statically checked
  (`tests/unit/test_k8s_manifests.py` proves probe paths exist and CronJob
  commands are real CLI subcommands) but never applied. `docs/VERIFICATION.md`
  says so with `NOT RUN HERE`.
- **"What's the real cost at your company's volume?"** I can price CPU
  ($0.000000071/prediction) but not the dominant term, which is idle
  infrastructure — $122/month for a small always-on stack, and that's the number
  worth arguing about.

---

## Design decisions I'd defend in a review

| decision | defence |
|---|---|
| Canary in the app, not in the ingress | works identically on a laptop and a cluster; no Argo dependency. Trade-off: less precise below ~1%. |
| Rollout state in the DB, not Redis | the DB is already a hard dependency; a TTL cache keeps it off the hot path. Trade-off: a new stateful service to operate if it grows. |
| Held on disagreement, rolled back on harm | a retrain is *supposed* to change predictions. My first version rolled back on agreement < 80% and would have reverted every genuinely improved model — a test caught it. |
| `/metrics` hand-written | six counters, 100 lines, no dependency. A Prometheus client would also need a registry, a multiprocess mode for uvicorn workers, and a config file. |
| SQLite default, Postgres optional | the demo must need nothing. Both sit behind one Protocol, so the switch is a `DATABASE_URL`. |
| Pure domain functions | `should_retrain`, `route`, `canary_verdict`, `compare_models` take values and return values. They're tested in milliseconds with no fixtures — 172 tests in 21 seconds. |

---

## What this project is really evidence of

Not that I can fit a random forest. That I:

- **look at the failure modes**, not just the happy path — and found four real
  defects by running the demo, not by writing tests;
- **measure instead of asserting** — 13.5× latency, 0.44 → 0.00 drift false
  positives, 32/600 canary traffic;
- **write down what I got wrong** — `DECISIONS.md` has ten ADRs including the
  p-value mistake and the canary semantics bug;
- **say when something is unverified** — the Kubernetes path is marked
  `NOT RUN HERE` rather than implied working.

If I had to pick one thing to show, it's §2 of `DEMO.md`: data drift **0.000**,
live recall **0.175** against a **0.384** baseline, alert fired. That single
result is the whole argument for building the label loop and the performance
monitor instead of only watching inputs.
