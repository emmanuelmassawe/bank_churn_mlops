# AGENT_BRIEF.md — Kukamilisha `bank-churn-mlops` kuwa Mfumo Kamili wa MLOps

> Soma faili hili lote kabla ya kuandika code yoyote. Ndiyo maelekezo yako kamili ya kazi.

---

## 0. Kazi yako

Wewe ni senior MLOps engineer (coding agent). Repo hii (`bank-churn-mlops`) ina mfumo wa msingi wa kutabiri churn ya wateja wa benki, lakini imeachwa katikati. Kazi yako ni kuikamilisha kuwa:

**"Mfumo Kamili wa MLOps wenye Automated Retraining na Drift Detection"**

Mfumo ufuatilie **Data Drift** na **Concept Drift** wa model iliyo production. Ubora ukishuka, uanzishe mchakato wa kuifundisha model upya (**CI/CD/CT**) na kuifanyia majaribio kwa **Shadow** kisha **Canary deployment** kabla ya kuibadilisha. Ikishindwa kwenye majaribio, mfumo ufanye **rollback** otomatiki.

**Teknolojia (lazima zote zitumike kwa maana halisi):** MLflow, Evidently AI, Prefect, GitHub Actions, Docker, Kubernetes.

**Lengo la mwisho:** project ya portfolio ambayo mtu yeyote anaweza kuiendesha mwisho-hadi-mwisho kwa amri chache, na demo inayoonyesha mzunguko mzima:

```
drift inagunduliwa → retrain → gate ya ubora → shadow → canary (5→25→50→100%) → promote AU rollback
```

Ujumbe kwa interviewer ambao project hii lazima iuthibitishe: *"Najua jinsi ya kutunza mifumo ya AI idumu kwa miaka mingi bila kuharibika."*

---

## 1. Sheria za kazi

1. **Soma kwanza, andika baadaye.** Kabla ya kubadilisha chochote: `git log --oneline -20`, `git status`, orodha ya files zote, soma kila file kwenye `src/`, `api/`, `tests/`, `.github/`, `Dockerfile`, `requirements*.txt`, `README.md`. Endesha `pytest` ujue baseline.
2. **Andika `PLAN.md`** (isizidi ukurasa mmoja) ikionyesha jinsi utakavyotekeleza phases zote, kisha endelea bila kusubiri idhini. Uliza mtumiaji tu kama umekwama kweli.
3. **Phase kwa phase.** Kila phase iishe na: code + tests + docs fupi + commit. Tumia Conventional Commits (`feat:`, `fix:`, `ci:`, `docs:`, `chore:`, `test:`). Fanya kazi kwenye branch `feat/mlops-complete`, usi-push moja kwa moja kwenye `main`.
4. **Usivunje kilichopo.** Tests 12 zilizopo lazima ziendelee kupita. `/predict`, `/health`, `/` na UI (`/ui/`) viendelee kufanya kazi. Mabadiliko kwenye response ya API yawe *backward compatible* (ongeza fields, usiondoe).
5. **Hakuna secrets kwenye repo.** Kila kitu kupitia env vars + `.env.example`. Kwa GitHub Actions, orodhesha secrets zinazohitajika kwenye README; usizibuni wala kuziandika.
6. **Pin versions** kwenye requirements. Evidently, Prefect na MLflow zina breaking changes kati ya versions. **Kabla ya kutumia API ya library, kagua version iliyosakinishwa** (`pip show`, `help(...)`, docs za version hiyo). Usitegemee kumbukumbu.
7. **Thibitisha kwa kuendesha, usidhani.** Usitangaze phase imekamilika bila kuendesha: `pytest`, `ruff`, `docker build`, `docker compose up`, na demo ya drift. Weka ushahidi (commands + output fupi) kwenye `docs/VERIFICATION.md`.
8. **Hakuna credential ya cloud?** Tumia mbadala wa ndani (docker-compose, `kind`/`minikube`, MLflow ya local) na eleza kwenye README. Mfumo lazima uendeshwe kikamilifu kwenye laptop bila akaunti yoyote ya kulipia.
9. **Ubora wa code:** Python 3.11, type hints, docstrings fupi, `logging` (si `print`), `ruff` kwa lint + format. Tests zisihitaji internet wala credentials (tumia `SKIP_MODEL_LOAD`, MLflow ya `file:` kwenye tmp dir, data ndogo ya synthetic).
10. **Lugha:** README.md kwa Kiingereza (kwa recruiters). `docs/MWONGOZO_SW.md` kwa Kiswahili. Comments za code kwa Kiingereza.
11. **Design, API, latency na cost ni mahitaji ya lazima, si hiari.** Fuata Section 3.2 hadi 3.6 (kanuni za system architecture, API design, latency budget, cost efficiency, trade-offs). Kila ahadi ya performance au gharama ipimwe kwa namba halisi (si makadirio), na kila uamuzi mkubwa wa trade-off uandikwe kama ADR kwenye `docs/DECISIONS.md`.

---

## 2. Hali ya sasa (audit ya commit `fee94ca`, `main`, files 20)

**ML (`src/`)**
- `src/pipeline.py`: `SimpleImputer` → `RobustScaler` (numeric), `SimpleImputer` → `OneHotEncoder` (categorical), kisha **SMOTE** → **RandomForestClassifier** (`n_estimators=100, max_depth=10, max_samples=0.8, class_weight='balanced'`).
- `src/train_flow.py`: Prefect flow `loading_data` → `train_split` → `train_log`; ina-log metrics + model kwa `serialization_format="cloudpickle"`.
- `src/config.py`: settings zote kutoka env vars.
- `src/evaluate.py`: **TUPU (0 KB)**.
- Features 13: `CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Satisfaction Score, Point Earned` (numeric) + `Geography, Gender, Card Type` (categorical). Target: `Exited`. Zinazoachwa: `RowNumber, CustomerId, Surname, Complain`.

**API (`api/app.py`)**: `GET /`, `GET /health` (`ok`/`degraded`), `POST /predict` (503 kama model haijapakiwa), `GET /docs`, `GET /ui/`. Env vars: `MODEL_NAME`, `MODEL_VERSION`, `MODEL_URI`, `MLFLOW_TRACKING_*`, `ALLOWED_ORIGINS`, `PORT`, `SKIP_MODEL_LOAD`.

**Frontend (`front-end/`)**: `index.html` (40 KB, inafanya kazi, CSS/JS inline). `script.js` na `style.css` ni **dead code**.

**Tests (12)**: `tests/test_api.py` (8), `tests/test_pipeline.py` (4).

**CI/CD**: jobs 4: Test & Quality → Secret Scan → Build & Push → Deployment Info. Image: `emmanuely2000/bank-churn-api` (Docker Hub).

**Docker**: `python:3.11-slim`, `EXPOSE 8000`, healthcheck kwa `curl`, `uvicorn api.app:app`. Requirements: packages 14.

**Matatizo yanayojulikana (lazima yarekebishwe):**
1. `src/evaluate.py` ni tupu.
2. `.github/workflows/readme.d` si workflow. Ni README ya zamani (badge ina `YOUR-USERNAME`) iliyoko mahali pasipofaa.
3. `front-end/script.js` na `style.css` ni dead code; README (mstari ~103) bado inaziorodhesha.
4. Hakuna data wala model kwenye repo (`data/*.csv` iko kwenye `.gitignore`, hakuna DVC), hivyo retraining inahitaji download ya manual.
5. Vercel deployment (`bank-churn-mlops`) haifikiki (`HTTP 000`).

---

## 3. Architecture lengwa

```
                    ┌──────────────────────────────────────────────┐
  Client / UI ────► │ FastAPI + Traffic Router                     │
                    │  ├─ champion  (MLflow alias @champion)       │
                    │  ├─ shadow:   mirror ► challenger (log only) │
                    │  └─ canary:   X% ► challenger (hurudisha jibu)│
                    └───────────────┬──────────────────────────────┘
                                    │ kila ombi linarekodiwa
                                    ▼
                    Prediction Log (SQLite / Postgres)
                                    ▲
              POST /feedback ───────┘  (label halisi hufika baadaye)
                                    │
                                    ▼
        Prefect: monitoring_flow (scheduled)
          └─ Evidently: data drift + prediction drift + performance decay
                 │  trigger? (threshold + cooldown + min window)
                 ▼
        Prefect: retrain_flow  (CT)
          └─ validate data → train challenger → evaluate → GATE vs champion
                 │ pass
                 ▼
        Prefect: rollout_flow
          └─ MLflow alias @challenger → SHADOW → CANARY 5/25/50/100%
                 ├─ breach → auto ROLLBACK
                 └─ success → PROMOTE (alias @champion)

  GitHub Actions: ci.yml · cd.yml · ct.yml (cron + dispatch + repository_dispatch)
  Docker Compose (local) · Kubernetes via kind (production-style)
  MLflow = tracking + registry · Evidently = reports · Prometheus = metrics
```

### 3.2 Kanuni za System Architecture (lazima zifuatwe)

1. **Tenganisha hot path na cold path.**
   - *Hot path* (anayemhudumia mtumiaji): FastAPI → validate → preprocess + predict → jibu. Lazima iwe nyepesi: hakuna wito wa MLflow, hakuna DB write ya synchronous, hakuna Evidently, hakuna kusubiri mtandao.
   - *Cold path* (nyuma ya pazia): logging, drift detection, retraining, rollout analysis, reports. Iendeshwe na Prefect/worker tofauti, kamwe isiwe ndani ya process ya API.
2. **Mipaka wazi ya majukumu:** `serving` (API), `monitoring`, `training`, `rollout controller`, `registry/tracking` (MLflow). Vinawasiliana kupitia *state ya pamoja* (DB + MLflow Registry), si kwa kupigiana simu ndani ya ombi la mtumiaji. API haimwiti Prefect wala MLflow ndani ya `/predict`.
3. **Stateless serving:** replicas za API zisihifadhi state muhimu ndani ya process (isipokuwa model iliyopakiwa na cache ndogo). Rollout state na logs ziwe kwenye DB ili replicas zote zifanye maamuzi yanayofanana.
4. **Hexagonal architecture (ports & adapters):** domain logic (`should_retrain`, gates, router decision, metrics) ni pure functions isiyotegemea FastAPI/MLflow/Prefect/DB. Adapters (MLflow, SQLite/Postgres, Evidently, GitHub dispatch, Slack) ziko nyuma ya interfaces (`Protocol`). Matokeo: tests za haraka bila mocks nzito, na vendor kubadilishika kwa urahisi.
5. **SOLID, DRY, KISS, YAGNI:** single responsibility kwa kila module; dependency injection kupitia FastAPI `Depends` (si globals zinazobadilika); composition badala ya inheritance; **entrypoint moja** (`python -m src.cli`) inayotumiwa na Prefect, GitHub Actions na K8s CronJob; **schema moja ya features** (`src/schema.py`) inayotumiwa na API, training, monitoring na tests. Usijenge abstraction isiyo na mtumiaji.
6. **12-factor:** config kwa env vars, logs kwa stdout, dev/prod parity (docker-compose na K8s zitumie image ileile), processes zinazoweza kuzimwa wakati wowote (graceful shutdown: maliza ombi zinazoendelea na ufanye flush ya log queue kwenye SIGTERM).
7. **Idempotency na failure handling:**
   - Kila hatua ya retrain/rollout iwe idempotent (inaweza kurudiwa salama).
   - Kila wito wa nje uwe na timeout na retry yenye exponential backoff.
   - **Degrade gracefully:** challenger akishindwa → jibu litoke kwa champion; MLflow isipopatikana → API iendelee na model iliyopakiwa; log queue ikijaa → tupa logs (na uzihesabu), kamwe usizuie jibu.
8. **Single source of truth ya model:** MLflow Registry (aliases) ndiyo ukweli wa "model gani iko production". Usihifadhi nakala ya pili ya hali hiyo kwingine.
9. **Nyaraka za muundo:** `docs/ARCHITECTURE.md` iwe na mchoro wa C4 (Context + Container) kwa Mermaid, mchoro wa data flow (hot vs cold path), na sequence diagram ya mzunguko wa drift → retrain → shadow → canary → promote/rollback.

### 3.3 API design architecture

- **Versioning:** njia zote mpya ziko chini ya `/v1`. Endpoints za zamani (`/predict`, `/health`) zibaki kama aliases zilizo-deprecated (header `Deprecation: true`) ili UI na tests zilizopo zisivunjike.
- **Endpoints:**

| Method | Path | Kazi |
|---|---|---|
| POST | `/v1/predict` | Utabiri wa mteja mmoja; irudishe `request_id`, `probability`, `prediction`, `model_version` |
| POST | `/v1/predict/batch` | Hadi rows 1,000 kwa ombi; vectorized (DataFrame moja, si loop) |
| POST | `/v1/feedback` | Label halisi kwa `request_id` (upsert, kwa hiyo kutuma mara mbili ni salama) |
| GET | `/v1/model` | Taarifa ya champion/challenger (version, alias, tarehe ya training, metrics) |
| GET | `/healthz` | Liveness: hakuna utegemezi wa nje |
| GET | `/readyz` | Readiness: model imepakiwa na ime-warm-up; `/health` ya zamani ielekee hapa |
| GET | `/metrics` | Prometheus |
| GET/POST | `/v1/admin/rollout`, POST `/v1/admin/reload` | Zinalindwa na `ADMIN_TOKEN` |

- **Contracts:** Pydantic v2 yenye validation kali (ranges, enums za `Geography`/`Gender`/`Card Type`), response models wazi, mifano kwenye OpenAPI. Endelea kukubali majina ya columns (column mapping) yanayokubalika sasa bila kuyavunja.
- **Error format moja:** RFC 7807 (`application/problem+json`) yenye `type`, `title`, `status`, `detail`, `request_id`. Status codes: 422 (validation), 401/403 (admin), 429 (rate limit), 503 (model haipo tayari, pamoja na `Retry-After`).
- **Security:** token ya admin kwa constant-time compare, CORS allowlist (`ALLOWED_ORIGINS`), kikomo cha ukubwa wa request, rate limiting (app-level au ingress), hakuna PII kwenye logs, security headers.
- **Headers za mawasiliano:** `X-Request-ID` (pokea au zalisha, kisha rudisha), `X-Model-Version`, `Server-Timing` (muda wa preprocess/predict).
- **Concurrency:** inference ni CPU-bound, kwa hiyo tumia endpoints za `def` (zinaendeshwa kwenye threadpool) au `run_in_executor`; usizuie event loop. Chagua idadi ya workers kwa kipimo (worker 1 kwa pod + HPA dhidi ya workers wengi kwa pod) na uandike sababu kwenye ADR.
- **Contract tests:** snapshot ya OpenAPI kwenye `tests/contract/`; CI ishindwe kama API imevunjwa bila kuongeza version.
- **Nyaraka:** `docs/API_DESIGN.md` yenye mifano ya `curl`, sampuli za errors na sera ya versioning/deprecation.

### 3.4 Low latency: bajeti na mbinu

**Bajeti ya kuanzia** (server-side, bila mtandao, CPU-only, 1 vCPU, ombi moja). Haya ni malengo ya kuanzia: pima, rekebisha kwa uaminifu, na uandike namba halisi kwenye `docs/PERFORMANCE.md`.

| Kipimo | Lengo |
|---|---|
| `POST /v1/predict` p50 / p95 / p99 | ≤ 15 ms / ≤ 40 ms / ≤ 100 ms |
| `POST /v1/predict/batch` (rows 100) p95 | ≤ 200 ms |
| Overhead ya router (shadow/canary) | ≤ 0.5 ms kwenye hot path |
| Gharama ya kuweka log kwenye queue | ≤ 0.5 ms |
| Shadow kuongeza latency ya jibu | ≈ 0 (≤ 2 ms) |
| Cold start hadi `/readyz` = ok | ≤ 10 s |

**Mbinu (tekeleza na upime kila moja):**
1. **Pakia model mara moja** wakati wa startup (`lifespan`) na fanya warm-up predictions kabla `/readyz` kuwa ok. Kamwe usipakie model kwa kila ombi.
2. **`n_jobs=1` kwa RandomForest wakati wa serving.** Overhead ya joblib/threads kwa row moja mara nyingi ni kubwa kuliko hesabu yenyewe. Pima pia trade-off ya `n_estimators`/`max_depth` dhidi ya ubora (PR-AUC) na latency.
3. **Pima kabla ya kuboresha:** profile hot path (`cProfile`/`py-spy`) kujua bottleneck (mara nyingi ni kujenga DataFrame na preprocessing, si model yenyewe). Epuka kazi zisizo za lazima kwa kila ombi.
4. **Logging nje ya hot path:** buffer ya kwenye memory + background batch writer (angalia Phase 2).
5. **Rollout state kwenye memory** yenye TTL fupi (5 hadi 10 s) badala ya kusoma DB kila ombi; ugawaji wa canary ni hash ya O(1).
6. **Shadow kwa background tasks** na timeout; kamwe isizuie jibu la champion.
7. **Batch endpoint iwe vectorized** (DataFrame moja kwa rows zote).
8. **Hiari: ONNX Runtime** (`skl2onnx`): linganisha na sklearn kwa latency na ukubwa wa model; ikubali tu kama kuna uboreshaji unaopimika **na** predictions zinalingana ndani ya tolerance iliyothibitishwa na test. Hiari pia: LRU cache ndogo, tu kama hit rate imepimwa.
9. **Server:** `uvloop` + `httptools`, keep-alive, gzip kwa responses kubwa za batch tu.
10. **Kubernetes:** readiness probe baada ya warm-up, rolling update bila downtime (`maxUnavailable: 0`), min replicas 2 kwa prod, HPA kwa CPU (target takriban 60%).
11. **Pima kwa mzigo halisi:** `scripts/load_test.py` (Locust au k6) yenye scenarios: steady, spike, batch, na shadow/canary zimewashwa vs zimezimwa. Ripoti p50/p95/p99, RPS na CPU/memory kwenye `docs/PERFORMANCE.md`.
12. **Regression guard kwenye CI:** perf smoke test ndogo inayoshindwa p95 ikizidi bajeti kwa zaidi ya 20%.

### 3.5 Cost efficiency

1. **CPU-only, model ndogo.** Hakuna GPU. Pima ukubwa wa model (MB) na muda wa kuipakia; ipunguze kama haiathiri ubora.
2. **Right-sizing kwa vipimo:** `requests/limits` za CPU na memory zitoke kwenye load test (3.4), si makadirio. Kind/dev: replica 1. Prod: min 2, na HPA yenye scale-down stabilization ili kuepuka kupanda na kushuka mfululizo.
3. **Retraining kwa matukio (event-driven), si kwa ratiba ya mara kwa mara.** Inaanzishwa drift/decay ikigunduliwa. Cron ya kila wiki ibaki kama safety net tu, na iwe na sheria ya "ruka kama hakuna data mpya ya kutosha". Cooldown na `MAX_RETRAINS_PER_DAY` vinadhibiti gharama.
4. **Monitoring nafuu:** drift ikokotolewe kwa **window/sample** (mfano rows za mwisho ≤ 10,000, au stratified sampling), kwa batch (mfano kila saa 6), si kwa kila ombi. Hifadhi Evidently JSON ndogo kila mara na HTML kamili tu kukiwa na alert.
5. **Storage na retention:** sera ya retention kwa prediction log (mfano siku 90 za raw, kisha aggregates tu), parquet iliyobanwa, na usafishaji wa MLflow artifacts/versions za zamani (baki na N za mwisho + `champion` + `previous_champion`). Weka kama script/job (`make cleanup`).
6. **CI nafuu:** cache ya pip na Docker layers (buildx cache), `paths` filters (mabadiliko ya docs tu yasianzishe build), `concurrency` yenye `cancel-in-progress`, scans nzito kwenye `main`/schedule tu.
7. **Image ndogo:** multi-stage, `slim`, bila build tools wala dev dependencies kwenye runtime.
8. **Cost model yenye namba halisi:** `scripts/cost_report.py` ichukue matokeo ya load test na bei kutoka config (`pricing.yaml`) kisha itoe:
   - gharama kwa maombi 1,000 = (gharama ya compute kwa saa ÷ maombi kwa saa kwenye p95 inayokubalika) × 1,000;
   - gharama ya retrain moja (CPU-dakika × bei) na storage kwa GB-mwezi;
   - jumla ya mwezi kwa trafiki mbili (mfano 1 RPS na 50 RPS) kwenye chaguzi mbili za hosting (VM moja ndogo + docker-compose, na managed Kubernetes ndogo).

   **Kagua bei za sasa za watoa huduma kabla ya kuandika namba**; usibuni. Matokeo yaende `docs/COST.md` pamoja na jedwali la trade-off ya latency vs gharama vs ubora.

### 3.6 Maamuzi ya trade-off yanayopaswa kuandikwa kama ADR

Kila moja iwe na: chaguzi zilizozingatiwa, kipimo kilichotumika, uamuzi, na matokeo. Orodha ya chini: logging ya sync vs async; SQLite vs Postgres; canary ya app-level vs K8s; sklearn vs ONNX; worker 1 kwa pod vs wengi; retraining ya ratiba vs matukio; aliases vs stages; ukubwa wa drift window na thresholds.

---

## 4. Phases

### Phase 0 — Usafi na msingi

- **Jaza `src/evaluate.py`:** `evaluate(model, X, y, threshold=0.5) -> dict` (roc_auc, pr_auc, f1, precision, recall, accuracy, confusion matrix) na `compare_models(champion, challenger, policy) -> GateResult` (angalia Phase 4). Ongeza CLI ndogo na tests.
- **`readme.d`:** ondoa kutoka `.github/workflows/`; kama ina maudhui yenye thamani, yahamishie `docs/`; sahihisha badges (`YOUR-USERNAME`).
- **Dead code ya frontend:** chagua moja: (a) toa CSS/JS kutoka `index.html` uziweke kwenye `style.css`/`script.js` na uziunganishe, au (b) futa files hizo. Hakikisha `/ui/` bado inafanya kazi. Sahihisha README.
- **Vercel:** rekebisha au ondoa maelezo yake. Usiache kiungo kilichokufa kwenye README.
- **Data:** ongeza DVC (`dvc init`, track faili ya data, remote ya folder ya local kwa demo) **na** `scripts/download_data.py` kama mbadala (dataset ni "Bank Customer Churn Records"; thibitisha jina halisi la faili kutoka `config.py`). Ongeza `data/README.md`.
- Ongeza `Makefile` (`make install | data | train | test | lint | up | down | demo`), `pyproject.toml` (ruff config), `.pre-commit-config.yaml`, `.env.example`.

**Acceptance:** `pytest` kijani, `ruff` safi, hakuna dead files, README haina viungo vilivyokufa.

### Phase 1 — Training inayorudiwa + Model Registry

- Refactor `train_flow.py`: params kutoka config; gawa data: train / validation / **fixed holdout** (stratified, seed isiyobadilika). Holdout hii haibadiliki kati ya retrains ili kulinganisha kwa haki.
- Log MLflow: params, metrics, `signature`, `input_example`, confusion matrix, feature importance, **data hash** na **git SHA** kama tags.
- Sajili model kwenye Registry kama `bank-churn-model`. **Tumia aliases `champion` na `challenger`, si stages** (stages zimeacha kutumika kwenye MLflow mpya).
- Weka **reference dataset** (data ya training baada ya kuchagua features) kama artifact ya model version (`reference/reference.parquet`) ili monitoring ijue inalinganisha na nini kwa kila version.
- `scripts/promote.py` na `scripts/rollback.py` (hamisha alias; tag `previous_champion` ili rollback iwe ya haraka).
- API ipakie `models:/bank-churn-model@champion` kwa default; `MODEL_URI` override iendelee kufanya kazi. Ongeza `POST /admin/reload` (inalindwa na `ADMIN_TOKEN`) ili kubadili model bila restart.

**Acceptance:** `make train` inazalisha model iliyosajiliwa na alias `champion`; API inaipakia; tests zipo.

### Phase 2 — API v1, Prediction logging na Feedback

**Muundo wa API (fuata 3.3):**
- Refactor `api/` kuwa `v1/` routers, `deps.py` (dependency injection) na `errors.py` (RFC 7807); weka `/healthz` na `/readyz`; ongeza `/v1/predict/batch` na `/v1/model`.
- Weka `/predict` na `/health` za zamani kama aliases zilizo-deprecated; tests za awali ziendelee kupita.
- Tumia `src/schema.py` kama single source of truth ya features.

**Logging na feedback:**

- Kila `/predict` irekodi: `request_id` (uuid), `timestamp`, `model_version`, `served_by` (`champion|challenger|shadow`), features 13, `prediction`, `probability`, `latency_ms`.
- `src/monitoring/store.py`: abstraction yenye SQLite kama default (`data/monitoring/predictions.db`) na Postgres kupitia `DATABASE_URL`. **Uandishi wa logs usiwe kwenye hot path:** tumia queue ya kwenye memory + background batch writer (flush kila N rows au T sekunde, SQLite kwa WAL mode). Queue ikijaa, tupa log na ongeza counter `dropped_logs_total`, kamwe usizuie jibu. Fanya flush ya queue wakati wa shutdown (SIGTERM).
- `POST /feedback` `{request_id, actual}`: label halisi hufika baadaye (kwenye churn ni wiki au miezi baadaye). `/predict` irudishe `request_id` (field mpya, backward compatible).
- **Usihifadhi PII:** `CustomerId` na `Surname` visihifadhiwe kamwe. Ongeza test inayothibitisha hilo.

**Acceptance:** tests za store na feedback zinapita; kuunganisha prediction na label kunafanya kazi.

### Phase 3 — Drift Detection (Evidently)

`src/monitoring/drift.py`:

- **Data drift:** reference vs current window kwa Evidently (`DataDriftPreset` au API inayolingana na version uliyopin). Tumia stattests zinazofaa (numeric: KS/Wasserstein/PSI; categorical: chi-square/Jensen-Shannon). Toa `drift_share`, orodha ya columns zilizo-drift, score kwa kila feature. Config: `DRIFT_SHARE_THRESHOLD` (default 0.3) na `MIN_WINDOW_SIZE` (default 500) ili kuepuka false alarms kwenye sampuli ndogo.
- **Prediction drift:** usambazaji wa `probability` na positive rate vs reference. Ni proxy ya concept drift wakati labels bado hazijafika.
- **Concept drift:** kwa rows zenye labels, hesabu rolling performance (recall, ROC-AUC, F1) vs baseline ya validation. Weka alama kama imeshuka zaidi ya `PERF_DROP_THRESHOLD` (eleza kwenye docs kama ni absolute au relative). Hiari: ADWIN/DDM (`river`) kwenye error stream.
- **Matokeo:** HTML + JSON kwenye `reports/drift/<timestamp>/`, na log kwenye MLflow experiment `monitoring` (artifacts + metrics kama `drift_share`, `perf_recall`).
- **`scripts/simulate_drift.py`** (msingi wa demo): hutuma traffic ya synthetic kwa API na `/feedback`, ikiwa na modes `none`, `covariate` (mf. Age +10, Balance ×1.5, mchanganyiko wa Geography unabadilika), `concept` (uhusiano wa features na churn unabadilika kwa segment fulani), `both`.
- Tests: data bila drift → hakuna trigger; data iliyobadilika → trigger; window ndogo → skip.

**Acceptance:** `python scripts/simulate_drift.py --mode covariate` kisha monitoring inagundua drift; mode `none` haitoi alarm.

### Phase 4 — Orchestration (Prefect) na Automated Retraining (CT)

- **`flows/monitoring_flow.py`:** pakia window → data drift → prediction drift → performance → uamuzi → (ikiwa trigger) anzisha `retrain_flow`.
- **Uamuzi kwenye function safi inayotestika:** `should_retrain(drift, perf, policy) -> Decision(trigger, reason, severity)`. Ongeza **cooldown** (usianzishe retrain zaidi ya mara moja kwa saa 24 kwa default) na `MAX_RETRAINS_PER_DAY` ili kuzuia loop.
- **`flows/retrain_flow.py`:**
  1. kusanya data: training ya awali + rows mpya zenye labels kutoka prediction log;
  2. **validate data** (schema, nulls, ranges; Evidently tests au pandera);
  3. train challenger (tumia tena logic ya `train_flow`);
  4. evaluate kwenye **holdout isiyobadilika** *na* kwenye recent window;
  5. **Gate dhidi ya champion** (thresholds ziwe config): mfano challenger `roc_auc >= champion - 0.005` **na** `recall` kwenye recent window iwe juu kwa angalau `+0.02`;
  6. ikipita, sajili alias `challenger`; ikishindwa, rekodi sababu na usiendelee;
  7. anzisha `rollout_flow`.
- **`prefect.yaml`:** deployments + schedules (production: kila saa 6; demo: kila dakika 2 kupitia env). `notify()` hook: log + hiari `SLACK_WEBHOOK_URL`.
- **Human-in-the-loop (hiari):** `AUTO_PROMOTE=false` inasimamisha kabla ya promotion hadi mtu aidhinishe.

**Acceptance:** `make demo` inaendesha mzunguko mzima wa drift → retrain → gate kwenye machine ya local.

### Phase 5 — Shadow na Canary deployment

- **Router ya application-level (`api/routing.py`):** hali ya rollout (`off|shadow|canary`, `canary_percent`, `challenger_version`) ihifadhiwe kwenye DB. Ugawaji uwe *sticky* na deterministic (hash ya `request_id`/customer).
  - **Shadow:** challenger inaendeshwa kwa `BackgroundTasks`; **haiathiri jibu wala latency**; predictions zote mbili zirekodiwe kwa ulinganisho.
  - **Canary:** X% ya maombi yanajibiwa na challenger.
- **Admin endpoints** (`ADMIN_TOKEN`): `GET/POST /admin/rollout`.
- **`src/rollout/analyzer.py`:** wakati wa shadow linganisha champion vs challenger: agreement rate, usambazaji wa predictions, latency p95, error rate; labels zikiwepo, metrics halisi.
- **Gates (configurable):** idadi ndogo ya maombi (`MIN_SHADOW_REQUESTS`), `error_rate` ndani ya kikomo, `p95_latency <= 1.2× champion`, agreement ndani ya kiwango kilichowekwa.
- **`rollout_flow.py`:** shadow → canary 5% → 25% → 50% → 100%, na ukaguzi kila hatua. **Breach yoyote → rollback otomatiki** (mode `off`, champion inabaki). **Mafanikio → promote** (alias `champion` kwenda version mpya, ya zamani iwe `previous_champion`).
- **Kubernetes-level (mbadala wa production-style):** `api-champion` na `api-challenger` Deployments nyuma ya Service moja, na canary kupitia NGINX Ingress annotations (`nginx.ingress.kubernetes.io/canary`, `canary-weight`) au Argo Rollouts. Eleza kwenye `docs/DECISIONS.md` kwa nini router ya application-level ndiyo ya msingi (inafanya kazi hata docker-compose) na K8s-level ni mbadala.
- Tests: ugawaji wa router unakaribia asilimia iliyowekwa (kwa tolerance ya kitakwimu); shadow haibadilishi response; breach inasababisha rollback.

**Acceptance:** demo inaonyesha shadow → canary → promote, na scenario nyingine ya canary → rollback (challenger mbovu iliyotengenezwa kwa makusudi).

### Phase 6 — CI/CD/CT (GitHub Actions)

- **`ci.yml`** (PR + push): ruff, contract test ya OpenAPI (inashindwa API ikivunjwa), perf smoke test (inashindwa p95 ikizidi bajeti ya 3.4 kwa zaidi ya 20%), pytest na coverage (fail chini ya 80% kwa `src/` na `api/`), secret scan (gitleaks), `docker build` bila push kwenye PR, scan ya image (trivy, hiari), cache ya dependencies.
- **`cd.yml`** (main/tag): build & push image (GHCR kama default kwa sababu inatumia `GITHUB_TOKEN`; Docker Hub ibaki kwa sababu ipo), tags `sha` + semver. Kisha **deploy kwenye `kind` ndani ya CI** (`kubectl apply -k k8s/overlays/ci`, subiri rollout, smoke test ya `/health` na `/predict`). Job ya cluster halisi iwe nyuma ya GitHub Environment `production` (manual approval) na ikimbie tu kama secret `KUBE_CONFIG` ipo.
- **`ct.yml`** (Continuous Training): triggers `schedule` (kila wiki), `workflow_dispatch`, na `repository_dispatch` aina `drift-detected` (inatumwa na Prefect monitoring flow kupitia GitHub API kwa fine-grained PAT; kumbuka matukio ya `GITHUB_TOKEN` hayaanzishi workflows nyingine). Hatua: checkout → setup python → `dvc pull`/download data → `python -m src.cli retrain` → pakia reports kama artifacts → andika jedwali la metrics kwenye `$GITHUB_STEP_SUMMARY` → gate ikipita, alama challenger na anzisha rollout.
- **Njia mbili za CT:** Prefect ndiyo ya msingi, GitHub Actions ni mbadala. Zote ziite entrypoint ileile (`python -m src.cli retrain`) ili logic isinakiliwe mara mbili.
- Tumia `concurrency` groups na `permissions:` za least-privilege. Sahihisha badges za README.

**Acceptance:** `ci.yml` inapita kwenye PR; `ct.yml` inaweza kuendeshwa kwa `workflow_dispatch`; `cd.yml` ina smoke test kwenye kind.

### Phase 7 — Docker na Kubernetes

- **Dockerfile:** multi-stage, non-root user, base iliyopin, healthcheck. Dockerfile ya pili (`Dockerfile.worker`) kwa Prefect flows/retraining kama inahitajika. **Thibitisha model ya cloudpickle inapakia ndani ya image** (Python na sklearn/imblearn versions lazima zilingane na za training).
- **`docker-compose.yml`:** services `api`, `mlflow` (server + Postgres backend + artifact volume/MinIO), `prefect-server`, `prefect-worker`, `postgres`, na hiari `prometheus` + `grafana`. Profiles zieleweke; `make up` / `make demo`.
- **`k8s/` (kustomize):** `base/` (namespace, ConfigMap, `secret.example.yaml`, Deployment + Service ya API, HPA, PodDisruptionBudget, readiness probe (`/readyz`, baada ya warm-up) na liveness probe (`/healthz`), rolling update bila downtime (`maxUnavailable: 0`), resource requests/limits), CronJob ya drift check (mbadala wa Prefect), manifests za MLflow, na `overlays/kind` na `overlays/prod`. `scripts/kind-up.sh` itengeneze cluster na kuitumia.
- Usi-commit secret halisi.

**Acceptance:** `kind create cluster && kubectl apply -k k8s/overlays/kind` inainua API yenye `/health` = ok.

### Phase 8 — Observability

- `/metrics` (Prometheus): idadi ya maombi, latency histogram, predictions kwa `label` na `served_by`, `model_version` info gauge, na gauges za drift (`drift_share`, `perf_recall`) zinazosasishwa na monitoring flow.
- Logging ya JSON yenye `request_id`.
- **SLO na alerts:** metrics za latency (p50/p95/p99), error rate, `dropped_logs_total`, na saturation (CPU, kina cha queue). Weka alert rules kwenye `monitoring/prometheus/alerts.yml` kwa kuvunjwa kwa latency budget (3.4) na error budget.
- Weka headers `Server-Timing` na `X-Model-Version` kwenye responses ili latency na version vionekane kwa mteja.
- Hiari: Grafana dashboard JSON kwenye `monitoring/grafana/`.

### Phase 9 — Performance na Cost benchmarking

- Andika `scripts/load_test.py` (Locust au k6) yenye scenarios za 3.4 (steady, spike, batch, shadow/canary zimewashwa vs zimezimwa).
- Profile hot path, boresha hadi bajeti za 3.4 zifikiwe, au andika wazi pengo lililobaki na sababu.
- Benchmark ya sklearn vs ONNX (hiari) yenye ukaguzi wa parity ya predictions.
- Andika `scripts/cost_report.py` na `pricing.yaml` (3.5); zalisha `docs/COST.md`.
- Tekeleza retention/cleanup (`make cleanup`) na right-size resources za K8s kutoka kwenye vipimo.
- Ongeza perf smoke test kwenye CI kama regression guard.
- Andika `docs/PERFORMANCE.md`: mazingira ya kipimo (CPU, memory, versions), jedwali la p50/p95/p99 na RPS, na ulinganisho wa kabla/baada ya uboreshaji.

**Acceptance:** namba zimepimwa na kuandikwa (si makadirio); kila bajeti imefikiwa au pengo limeelezwa; cost report inazalishwa kwa amri moja.

### Phase 10 — Tests na ubora

- **Unit:** `evaluate`, `should_retrain` (kila tawi), gate logic, router, store, kutoachwa kwa PII.
- **Integration:** API na model ndogo ya fixture → `simulate_drift` → thibitisha retrain inaanzishwa (tumia `prefect_test_harness`).
- **E2E smoke:** `scripts/e2e_demo.sh`.
- Coverage ≥ 80%. Tests zote zipite bila internet.

### Phase 11 — Nyaraka (kwa interview)

- **`README.md` (Kiingereza):** pitch ya aya moja, mchoro wa architecture (Mermaid), jedwali la "kila tool inafanya nini", quickstart ya amri ≤ 5, demo walkthrough (output unayotarajia/screenshots), design decisions na trade-offs, limitations na next steps, badges halali za CI/CD.
- **`docs/ARCHITECTURE.md`**, **`docs/RUNBOOK.md`** (cha kufanya drift alert ikitokea, rollback, model ikishindwa), **`docs/DECISIONS.md`** (ADR fupi, ikijumuisha trade-offs za 3.6), **`docs/API_DESIGN.md`** (contracts, errors, versioning), **`docs/PERFORMANCE.md`** (vipimo vya latency), **`docs/COST.md`** (modeli ya gharama), **`docs/MWONGOZO_SW.md`** (muhtasari wa Kiswahili), **`docs/DEMO.md`**, **`docs/VERIFICATION.md`**.
- **`docs/INTERVIEW_NOTES.md`:** hoja za kuzungumza: Data drift vs Concept drift, kwa nini labels zinachelewa, kwa nini shadow kabla ya canary, jinsi ya kuzuia retraining loops, gating, rollback, gharama na maamuzi ya trade-off.

---

## 5. Muundo unaotarajiwa wa repo

```
bank-churn-mlops/
├── api/                 app.py, routing.py, security.py, errors.py, deps.py,
│                        v1/ (routers: predict, feedback, admin)
├── front-end/           index.html (+ style.css/script.js kama zimeunganishwa)
├── src/
│   ├── config.py  schema.py  pipeline.py  train_flow.py  evaluate.py  cli.py
│   ├── monitoring/      drift.py, store.py, decision.py, metrics.py
│   └── rollout/         analyzer.py, state.py
├── flows/               monitoring_flow.py, retrain_flow.py, rollout_flow.py
├── scripts/             download_data.py, simulate_drift.py, promote.py,
│                        rollback.py, kind-up.sh, e2e_demo.sh,
│                        load_test.py, cost_report.py
├── k8s/                 base/, overlays/{kind,ci,prod}/
├── monitoring/          prometheus.yml, grafana/
├── tests/               unit/, integration/, contract/, perf/
├── docs/                ARCHITECTURE, RUNBOOK, DECISIONS, DEMO, VERIFICATION,
│                        MWONGOZO_SW, INTERVIEW_NOTES,
│                        API_DESIGN, PERFORMANCE, COST
├── .github/workflows/   ci.yml, cd.yml, ct.yml
├── Dockerfile  Dockerfile.worker  docker-compose.yml  prefect.yaml
├── Makefile  pyproject.toml  .pre-commit-config.yaml  .env.example
└── README.md  PLAN.md
```

---

## 6. Mitego ya kiufundi (zingatia)

- **`Complain` ni data leakage** (inahusiana moja kwa moja na `Exited`). Ibaki imeondolewa; ongeza test inayothibitisha.
- **SMOTE ndani ya training pipeline tu** (`imblearn.Pipeline`), kamwe kwenye data ya evaluation. Tathmini kwa PR-AUC na recall, si accuracy peke yake (churn ina class imbalance).
- **cloudpickle ni nyeti kwa versions:** Python, sklearn na imblearn ziwe sawa kati ya training na serving. Pin na ujaribu kupakia ndani ya Docker.
- **Evidently na Prefect zina API tofauti kati ya versions** (mf. Prefect 2 vs 3). Kagua iliyosakinishwa.
- **Window ndogo = false drift.** Tumia `MIN_WINDOW_SIZE` na `drift_share` (si "feature yoyote imebadilika") kwa sababu ya multiple testing.
- **Labels zinachelewa**, kwa hiyo concept drift hugunduliwa kwa kuchelewa. Prediction drift ni ishara ya awali. Andika hili wazi kwenye docs.
- **Retraining loops:** cooldown, `MAX_RETRAINS_PER_DAY`, na challenger lazima ashinde champion kwenye recent data.
- **Shadow isipunguze kasi ya jibu:** tumia background execution.
- **Reproducibility:** seeds zisizobadilika, data hash, git SHA kwenye kila run.
- **Usi-promote bila gate**, hata kwenye deployment ya kwanza.

---

## 7. Definition of Done

- [ ] `evaluate.py` imejazwa; `readme.d` imerekebishwa; dead code imeshughulikiwa; Vercel imeshughulikiwa
- [ ] Training inasajili model kwenye MLflow Registry na aliases `champion`/`challenger`
- [ ] Prediction logging + `/feedback` vinafanya kazi, hakuna PII
- [ ] Data drift, prediction drift na concept drift zinagunduliwa na Evidently; reports zimehifadhiwa
- [ ] Prefect `monitoring_flow` → `retrain_flow` → `rollout_flow` zinafanya kazi mwisho-hadi-mwisho
- [ ] Gate ya ubora na cooldown vimetekelezwa na kujaribiwa
- [ ] Shadow na Canary (5/25/50/100%) zinafanya kazi, na **rollback otomatiki** imethibitishwa
- [ ] `ci.yml`, `cd.yml` (kind smoke test) na `ct.yml` zipo na zinafanya kazi
- [ ] `docker compose up` inainua mfumo mzima; `kind` + `kubectl apply -k` inainua API
- [ ] `/metrics` ipo; coverage ≥ 80%; tests 12 za awali bado zinapita
- [ ] API ina `/v1`, error format moja (RFC 7807), `/healthz` + `/readyz`, batch endpoint, na contract test ya OpenAPI
- [ ] Hot path na cold path vimetenganishwa; logging si synchronous; graceful shutdown imethibitishwa
- [ ] Domain logic iko huru na FastAPI/MLflow/Prefect (hexagonal); `src/schema.py` ndiyo chanzo kimoja cha features
- [ ] Latency imepimwa (p50/p95/p99) na kuandikwa kwenye `docs/PERFORMANCE.md`; perf regression guard ipo kwenye CI
- [ ] `docs/COST.md` ina namba zilizopimwa (gharama kwa maombi 1,000, gharama ya retrain, jumla ya mwezi); retention na right-sizing vimetekelezwa
- [ ] ADRs za trade-offs za 3.6 zimeandikwa
- [ ] `make demo` inaonyesha mzunguko mzima kwa amri moja
- [ ] README, RUNBOOK, DECISIONS, MWONGOZO_SW, INTERVIEW_NOTES na VERIFICATION zimekamilika

---

## 8. Ripoti baada ya kila phase

Toa ripoti fupi yenye: (1) kilichobadilika, (2) jinsi ulivyothibitisha (commands + output fupi), (3) kilichobaki, (4) hatari au maamuzi uliyofanya. Ikiwa umefanya uamuzi wa muundo, uandike kwenye `docs/DECISIONS.md`.

## 9. Anza sasa

1. Soma repo yote na endesha `pytest`.
2. Andika `PLAN.md`.
3. Tengeneza branch `feat/mlops-complete`.
4. Anza **Phase 0**, kisha endelea mpaka Phase 11 bila kusimama isipokuwa umekwama kweli.
