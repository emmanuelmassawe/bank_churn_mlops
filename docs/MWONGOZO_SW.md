# Mwongozo wa Kiswahili

Mwongozo huu unaeleza mfumo mzima kwa Kiswahili. Nyaraka za kiufundi
(`ARCHITECTURE.md`, `RUNBOOK.md`, n.k.) ziko kwa Kiingereza kwa sababu ndiyo lugha
ya msimbo na ya timu nyingi za uhandisi — lakini hakuna sehemu ya mfumo
inayohitaji Kiingereza ili kuielewa.

---

## 1. Mfumo huu unafanya nini?

Mfumo unatabiri **kama mteja wa benki atakiacha benki (churn)**. Lakini sehemu
muhimu si utabiri wenyewe — ni jinsi mfumo unavyojilinda dhidi ya ukweli unaobadilika.

Mzunguko kamili ni huu:

```
drift imegunduliwa → mafunzo upya → ukaguzi wa ubora → kivuli (shadow)
      → canary 5% → 25% → 50% → 100% → kupandishwa hadhi
                                     ↘ ikiwa inashindwa → kurudishwa nyuma kiotomatiki
```

Neno **drift** linamaanisha: ulimwengu umebadilika na modeli haifai tena.

Kuna aina tatu za drift, na mfumo unazichunguza zote:

| Aina | Maana | Mfano halisi |
|---|---|---|
| **Data drift** | Ingizo limebadilika | Umri wa wateja umeongezeka; nchi imebadilika |
| **Prediction drift** | Alama zinazotolewa zimebadilika, ingawa ingizo halijabadilika | Modeli inaanza kutoa uwezekano mkubwa kwa kila mtu |
| **Concept drift** | Uhusiano kati ya ingizo na matokeo umebadilika | Wateja waliokuwa "salama" sasa wanaondoka |

**Concept drift ndiyo hatari zaidi**, kwa sababu data drift inaweza kuwa **sifuri**
na bado modeli iwe imepoteza uwezo wake. Katika jaribio la mfumo huu: data drift
ilikuwa **0.000** wakati `recall` ilishuka kutoka **0.384** hadi **0.175**. Bila
ufuatiliaji wa `recall`, tatizo hili lisingegundulika kamwe.

---

## 2. Kuanza haraka (dakika 10)

Unahitaji Python 3.11 pekee. Hakuna akaunti ya wingu, hakuna kadi ya benki.

```bash
# 1. Sakinisha
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. Data ya mfano
python scripts/download_data.py --mode synthetic

# 3. Fundisha modeli ya kwanza
python -m src.cli train --bootstrap

# 4. Anzisha API
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Kisha fungua:
- `http://localhost:8000/docs` — majaribio ya API
- `http://localhost:8000/ui/` — kiolesura cha majaribio
- `http://localhost:8000/readyz` — uthibitisho kwamba modeli imepakiwa

### Onyesho la mzunguko mzima

```bash
./scripts/e2e_demo.sh
```

Onyesho hili linafanya kila kitu: linatengeneza drift, linagundua, linafanya
mafunzo upya, linapitisha ukaguzi, kisha linapanda canary hatua kwa hatua hadi
100%.

---

## 3. Amri muhimu

| Amri | Inafanya nini |
|---|---|
| `python -m src.cli train --bootstrap` | Mafunzo ya modeli ya kwanza na kuiweka kama champion |
| `python -m src.cli monitor` | Inachunguza drift; exit code 10 = inahitaji mafunzo upya |
| `python -m src.cli cycle` | Mzunguko kamili: chunguza → funza → kagua → canary |
| `python -m src.cli canary-advance` | Inapandisha canary hatua moja |
| `python -m src.cli promote --version N` | Inaweka modeli N kama champion |
| `python -m src.cli rollback` | Inarudisha champion ya awali |
| `python -m src.cli model-info` | Inaonyesha champion na challenger |
| `python scripts/simulate_drift.py --mode covariate` | Inatengeneza trafiki yenye drift |

### Kuelewa matokeo ya `monitor`

```json
{"trigger": true, "severity": "high",
 "reason": "concept drift: live performance dropped beyond threshold"}
```

- `trigger: false` → hakuna tatizo, au tatizo linashughulikiwa (cooldown)
- `trigger: true` → mafunzo upya yanahitajika
- `severity`: `none` < `low` < `medium` < `high`

**Cooldown** ni kizuizi cha makusudi: mafunzo mapya hayaanzi tena ndani ya saa 24,
na si zaidi ya mara 2 kwa siku. Bila kizuizi hiki, drift moja ingesababisha
mafunzo upya kila saa bila mwisho.

---

## 4. Kwa nini mfumo uko hivi?

### Hot path na cold path

Ombi la mteja **halipaswi kamwe** kusubiri uchunguzi wa drift au mafunzo upya.
Kwa hiyo mfumo umegawanywa:

- **Hot path** (millisekunde): hakiki → tabiri → andika kumbukumbu
- **Cold path** (dakika, kwa ratiba): chunguza → amua → funza → kagua → canary

### Kwa nini kuna hatua nyingi kabla ya kupandisha modeli?

Kila hatua inazuia aina tofauti ya kosa:

| Hatua | Inazuia nini |
|---|---|
| Ukaguzi wa ubora | Modeli mbovu kuliko ile iliyopo |
| Shadow (kivuli) | Tabia isiyoeleweka — modeli inatoa majibu tofauti sana |
| Canary 5% | Kuweka wateja wote hatarini kwa modeli mpya |
| Ufuatiliaji wa makosa | Modeli inayovunja maombi |
| Ufuatiliaji wa `recall` | Maamuzi mabaya (inaacha wateja wanaondoka) |

### Kwa nini kutokubaliana hakuleti kurudishwa nyuma?

Hii ni muhimu. Mafunzo upya **yanapaswa** kubadilisha utabiri — ndiyo lengo lake.
Kwa hiyo mfumo unarudisha nyuma **tu** pale panapothibitishwa kuwa na **madhara**:

1. kiwango cha makosa cha challenger kimezidi 5%, **au**
2. `recall` iliyopimwa imeshuka zaidi ya 5%

Kutokubaliana kwingi ni ishara ya kusubiri na kumuita mtu, si ishara ya kurudisha
nyuma. Kurudisha nyuma kwa sababu ya kutokubaliana kungerudisha modeli **zote**
zilizoboreshwa — kosa la kimantiki ambalo jaribio moja liligundua.

---

## 5. Nambari halisi zilizopimwa

Nambari hizi zote zilipimwa kwenye mashine hii: **Intel Xeon @ 2.60GHz, 2 vCPU,
Linux**. Hakuna makisio.

| Kipimo | Thamani |
|---|---|
| Muda wa ombi moja (p50) | **17.86 ms** |
| Muda wa ombi moja (p99) | 29.71 ms |
| Uwezo (2 workers, c=8) | **104 req/s** |
| Gharama ya utabiri mmoja | **$0.000000071** |
| Utabiri kwa dola moja | **14,153,614** |
| Mafunzo upya (mzunguko mmoja) | 28 s → $0.000261 |
| Gharama ya onyesho la laptop | **$0.00** |

**Gharama kubwa si utabiri** — ni miundombinu inayokaa bila kufanya kazi:
takriban **$122/mwezi** kwa usanidi wa uzalishaji. Ndiyo sababu mfumo umetengenezwa
kuendeshwa kwenye laptop bila gharama yoyote.

### Kasoro ambayo ilipunguza muda kwa mara 13.5

Hapo awali ombi moja lilichukua **240 ms**. Sababu: modeli ilikuwa
`n_jobs=-1`, kwa hiyo kila utabiri wa mteja mmoja ulianzisha "thread pool" ya
miti 100 — kazi bure kwa mstari mmoja.

Baada ya kuweka `n_jobs=1` wakati wa kutumikia: **17.86 ms**. Mafunzo yanaendelea
kutumia `n_jobs=-1` kwa sababu hapo usambazaji unasaidia.

---

## 6. Muundo wa mfumo

```
api/                  Tabaka la kutumikia (FastAPI)
├── app.py            Kuanzisha, probes, majina ya zamani
├── routing.py        Ugawaji champion/challenger (SHA-256 buckets)
├── inference.py      Utabiri halisi
└── v1/               Endpoints zilizo na toleo

src/                  Mantiki ya msingi
├── schema.py         Vipengele 13 — chanzo kimoja cha ukweli
├── evaluate.py       Vipimo na ukaguzi wa ubora
├── registry.py       Aliases za MLflow
├── orchestration.py  Mzunguko mzima
└── monitoring/
    ├── drift.py      Data/prediction/concept drift
    ├── decision.py   Kuamua kama mafunzo upya yanahitajika
    └── store.py      Hifadhi ya utabiri (SQLite/Postgres)

flows/                Prefect
k8s/                  Kubernetes (kustomize base + overlays)
scripts/              Zana za utendaji
docs/                 Nyaraka
```

Kanuni moja: **mantiki yote ya maamuzi ni kazi safi (pure functions)** — inaweza
kujaribiwa bila database, bila MLflow, bila mtandao.

---

## 7. Kubernetes

```bash
./scripts/kind-up.sh              # tengeneza cluster ya ndani
./scripts/kind-up.sh --delete     # futa kila kitu
```

Kuna sehemu mbili:

- `k8s/base/` — kile kinachofanana katika mazingira yote
- `k8s/overlays/dev/` — replica 1, ratiba za haraka (kwa onyesho)
- `k8s/overlays/prod/` — replica 3, Postgres, TLS, HPA

**Tahadhari:** Docker, kubectl na kind **hazipo** kwenye mazingira ambamo mfumo
uliandikwa. Kwa hiyo manifests zimehakikiwa kwa YAML na majaribio ya kimuundo
(`tests/unit/test_k8s_manifests.py`) lakini **hazijawahi kutumika kwenye cluster
halisi** hapo. `docs/VERIFICATION.md` inaonyesha hili kwa alama `NOT RUN HERE`.

Ninapendelea kusema hivi wazi kuliko kudai kitu ambacho hakikufanyika.

---

## 8. Siri (secrets)

**Hakuna siri yoyote ndani ya hazina (repository).** Kila kitu kinakuja kutoka
mazingira:

```bash
cp .env.example .env    # kisha jaza
```

Katika GitHub, orodha kamili ya siri zinazohitajika iko kwenye `README.md`
(sehemu ya *Required secrets*). Jaribio `tests/unit/test_workflows.py` litashindwa
ikiwa workflow itaanza kutumia siri isiyoorodheshwa.

---

## 9. Matatizo ya kawaida

| Dalili | Sababu inayowezekana | Suluhisho |
|---|---|---|
| `/readyz` inarudisha 503 | Modeli haijapakiwa | `python -m src.cli train --bootstrap`, kisha `POST /v1/admin/reload` |
| `monitor` inarudisha `trigger: false` na "cooldown" | Kizuizi cha makusudi | Si kosa — subiri, au tumia `--force` kwa onyesho |
| Canary inakwama kwenye `hold` | Trafiki haitoshi | Ongeza maombi; kiwango cha chini ni 50 |
| Utabiri ni wa polepole sana | `n_jobs=-1` | Angalia logi: `serving n_jobs=1` inapaswa kuonekana |
| Admin API inarudisha 503 | `ADMIN_TOKEN` haijawekwa | Weka kwenye Secret, si kwenye msimbo |

Orodha kamili iko kwenye `RUNBOOK.md` (Kiingereza).

---

## 10. Kile ambacho sikufanya, na kwa nini

Uaminifu ni sehemu ya kazi hii:

- **Hakuna Docker/kubectl/kind** kwenye mazingira — kwa hiyo sehemu za cluster
  zimehakikiwa kwa maandishi tu.
- **Hakuna Kaggle** — data ni ya mfano (synthetic) iliyoundwa na
  `scripts/download_data.py`. Muundo ni sawa na data halisi, lakini nambari za
  utendaji si za benki halisi.
- **Nambari za utendaji ni za vCPU 2** — si za seva kubwa. Umbo la mkunjo ndilo
  linalohamishika, si thamani kamili.
- **Hakuna Redis, Kafka, wala feature store** — kwa ukubwa huu ni miundombinu ya
  ziada isiyo na faida. Sababu zimeandikwa kwenye `DECISIONS.md`.

Kila moja ya maamuzi haya ni sahihi kwa ukubwa huu na yanaweza kuwa makosa kwa
trafiki mara kumi zaidi. Nyaraka zinaonyesha mipaka hiyo badala ya kuificha.
