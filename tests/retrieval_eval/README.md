# Retrieval Quality Evaluation Dataset (`search_knowledge`, G4-7)

Evaluates `vehicle-mcp`'s hybrid FTS5 + `sqlite-vec` (`multilingual-e5-small`, RRF) retrieval over
the indexed fault catalog and platform idea docs (`vehicle-defs/docs/ideas/`).

## Dataset Composition

Per locale (`en` in `queries.json`, `tr` in `locales/tr.json`), paired 1:1 across locales with
identical expected targets and splits:

- **214 answerable queries per locale** (104 pre-existing + 70 authored in G4-7 + 40 authored in T84, see below):
  - `old_catalog` (32): authored fault-catalog queries from G2-2 (`en-01..32` / `tr-01..32`).
  - `old_docs` (10): authored doc-section queries from G2-2 (`en-33..42` / `tr-33..42`).
  - `old_holdout` (62): verbatim fault-catalog complaint phrases (`ho-en-*` / `ho-tr-*`).
  - `new_catalog` (35): newly authored rider-phrased fault questions covering all 31 displayable
    catalog faults (`en-g4-01..35` / `tr-g4-01..35`).
  - `new_docs` (35): newly authored engineering/platform doc questions covering all indexed
    `docs/ideas/*.md` files (`en-g4-36..70` / `tr-g4-36..70`).
- **20 weak (out-of-domain) queries per locale** (6 pre-existing + 8 from G4-7 + 6 from T84) for
  noise checks.

All newly authored queries were written directly from the fault catalog and `docs/ideas/*.md`
sources without reusing any text from `vehicle-ml`'s held-out eval or `vehicle-server`'s
`chat-eval` suites.

### T84 additions (2026-12-17): Turkish-first rider wording

40 more paired answerable queries and 6 more weak queries per locale (ids `en-t84-*` /
`tr-t84-*`). Each was written in Turkish first, in the words a rider uses rather than the
catalog's: idioms and similes ("daktilo gibi tıkırdıyor", "motor nefessiz kalıyor"), slang
("kavrama", "maşa", "manyeto", "baklalar") and indirect symptom descriptions, then translated to
plain English for the paired file. Strata: 30 fault-catalog queries over 28 displayable faults,
10 doc queries (CL250 electrical baseline and the `can-data-expansion` V-tasks), 6 weak. None
reuses a catalog complaint phrase or an existing query. The same seeded 50/50 split per stratum
gives 15 + 5 new `test` items and 3 new weak `test` items, so `test` grows from 36 to 56
answerable queries per locale; nothing was tuned on them.

## Split Procedure (`seed = 20261127`)

The shipped retrieval parameters (`min_similarity`, `lexical_top_n`, see `tuning.json`) were chosen
on the 42 answerable + 6 weak pre-existing `tune` items and vetoed on the 62 pre-existing `holdout` items. Those
items are therefore not clean for measurement, so **each old item keeps its original split**
(`tune` stays `tune`, `holdout` stays `holdout`) and `test` holds **only new G4-7 and T84 items**.

The 70 new answerable items and 8 new weak items per locale (ids containing `-g4-`) are split
50 / 50 into `tune` and `test`, stratified by stratum (`new_catalog`, `new_docs`, new weak), with
`random.Random(20261127)` shuffling each sorted stratum and taking `len(rows) // 2` for `tune`.
Both locales share the same assignment per paired item.

| Stratum | `tune` | `test` | `holdout` | Total |
|---|---:|---:|---:|---:|
| old answerable (authored, G2-2) | 42 | 0 | 0 | 42 |
| old `holdout` (catalog complaint phrases) | 0 | 0 | 62 | 62 |
| `new_catalog` | 17 | 18 | 0 | 35 |
| `new_docs` | 17 | 18 | 0 | 35 |
| T84 catalog | 15 | 15 | 0 | 30 |
| T84 docs | 5 | 5 | 0 | 10 |
| **Answerable total (per locale)** | **96** | **56** | **62** | **214** |
| weak (out-of-domain), 6 old + 8 G4-7 + 6 T84 | 13 | 7 | 0 | 20 |

`test` is small (56 per locale), so differences of a few points between runs are noise.

## Evaluation Protocol (Read-Only `test` Rule)

- **Never tune retrieval weights, cutoffs, synonym tables, or chunking on `test`.** Use `tune`
  for any development iteration, and report final metrics on `test` only.
- Always build the evaluation index with `--exclude-holdout` so verbatim catalog complaint phrases
  in the `holdout` and `test` splits are removed from the indexed complaint chunks and fault `Complaints:`
  lines before scoring (preventing exact-match inflation).

```bash
# 1. Build a temporary evaluation index (excludes verbatim test/holdout complaint phrases)
VEHICLE_SERVER_URL=http://127.0.0.1:8000 VEHICLE_API_TOKEN=... \
  uv run --extra rag vehicle-mcp-index build \
    --db /tmp/rag-eval.sqlite --rebuild --exclude-holdout \
    --docs ../vehicle-defs/docs/ideas

# 2. Measure recall@1, recall@5 and MRR per locale on `test` only
uv run --extra rag vehicle-mcp-index eval \
  --db /tmp/rag-eval.sqlite --split test --locales en tr --show-misses
```

## Measured results (`test` split, current retrieval, measure only)

Index built from the fault catalog served by a local `vehicle-server` (defs v0.33.0, 31 displayable
faults plus unconfirmed `data_only` entries) and `vehicle-defs/docs/ideas`, with `--exclude-holdout`;
commands as above, 2026-11-27. n = 36 answerable queries per locale, so treat differences of a few
points as noise.

| Locale | n | recall@1 | recall@5 | MRR |
|---|---:|---:|---:|---:|
| en | 36 | 0.583 | 0.917 | 0.734 |
| tr | 36 | 0.194 | 0.417 | 0.279 |

Observations (not acted on in this task): the `faults/unconfirmed#data only` catalog chunk often
ranks first on Turkish and short fault queries, and Turkish queries over the English-only
`docs/ideas` chunks are mostly vector-only hits. Any fix is a separate task tuned on `tune` only.

Note: `en-02` (`tune`) was reworded in G4-7 because its old text was identical to the `holdout`
phrase `ho-en-ENG-001-2`; the `tune` numbers in `tuning.json` predate this and move by at most one item.

### 2026-11-29: per-entry data-only groups, one data-only hit, `data_only_weight` (G8-3c)

- **Provenance:** synthetic (the authored queries of this directory; no ride or personal data).
- **Code and model:** `vehicle-mcp` commit `78cce07` (branch `claude/rag-unconfirmed`, base `07e26da`), `intfloat/multilingual-e5-small@614241f622f5`. Baseline = `07e26da` unchanged.
- **Corpus:** fault catalog from `vehicle_server.faults` over `vehicle-defs` v0.35.0-4 (319 chunks with `--exclude-holdout`) plus `docs/ideas` (355 chunks); 674 chunks per index. The docs grew since the 2026-11-28 run, so absolute numbers differ slightly from the earlier tables.
- **Change:** each unconfirmed entry gets its own opaque group (`unconfirmed:<12 hex of sha256(id)>`) instead of the shared `unconfirmed` group; at most one data-only hit per search; `data_only_weight` multiplies the fused score of data-only groups (default 0.25, picked on `tune`).
- **Protocol:** `--exclude-holdout` index; parameters compared on `tune` only (n = 76 answerable + 10 weak per locale), the frozen `test` split (n = 36) evaluated once per arm shown.

`tune` split:

| Arm | EN R@1 | EN R@5 | EN MRR | EN weak | TR R@1 | TR R@5 | TR MRR | TR weak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| main baseline | 0.855 | 0.987 | 0.907 | 1.80 | 0.395 | 0.671 | 0.499 | 1.30 |
| per-entry groups, weight 1.0 | 0.842 | 0.987 | 0.901 | 1.80 | 0.395 | 0.645 | 0.491 | 1.30 |
| weight 0.75 | 0.842 | 0.987 | 0.901 | 1.80 | 0.474 | 0.645 | 0.538 | 1.30 |
| weight 0.5 | 0.842 | 0.987 | 0.901 | 1.80 | 0.474 | 0.645 | 0.541 | 1.30 |
| **weight 0.25 (default)** | 0.842 | 0.987 | 0.904 | 1.80 | 0.487 | 0.658 | 0.551 | 1.30 |

Turkish `tune` queries whose rank 1 is a data-only hit: baseline 27/76, weight 1.0 27/76 (one group per entry alone does not remove them), weight 0.5 7/76, weight 0.25 3/76.

`test` split (n = 36 per locale; one deterministic run per arm):

| Arm | EN R@1 | EN R@5 | EN MRR | TR R@1 | TR R@5 | TR MRR |
|---|---:|---:|---:|---:|---:|---:|
| main baseline | 0.639 | 0.917 | 0.769 | 0.194 | 0.417 | 0.279 |
| per-entry groups, weight 1.0 | 0.639 | 0.917 | 0.769 | 0.194 | 0.417 | 0.279 |
| **weight 0.25 (default)** | 0.639 | 0.917 | 0.769 | 0.222 | 0.417 | 0.312 |

Reading: the structural fix removes most data-only rank-1 hits and lifts Turkish `tune` R@1 by 0.092 and MRR by 0.052 without touching EN R@5 or weak-query noise (EN R@1 loses one query, 0.855 to 0.842). On `test` the gain is one Turkish query (R@1 +0.028, MRR +0.033), which is within n = 36 noise; Turkish R@5 stays 0.417, so the Turkish to English docs gap is not closed by this change.

### 2026-12-02: Turkish query translation (dictionary)

- **Provenance:** synthetic (the authored queries of this directory; no ride or personal data).
- **Change:** a Turkish query is extended with English terms from `translations` in `src/vehicle_mcp/locales/tr.json` before both the embedding and the BM25 arm (`matching.translate`, `search.py`). Deterministic, no model. Disable with `VEHICLE_MCP_RAG_TRANSLATE_QUERY=0` or `eval --no-translate-query`.
- **Corpus and protocol:** the 2026-11-29 setup: fault catalog from a local `vehicle-server` plus `vehicle-defs/docs/ideas` (697 chunks), `--exclude-holdout` index. The dictionary was developed against `tune` only (hybrid weight sweeps were not run); `test` was measured once per arm after the dictionary was frozen.

| Split | Locale | Arm | R@1 | R@5 | MRR |
|---|---|---|---:|---:|---:|
| tune (n = 76) | en | before / after | 0.842 / 0.842 | 0.987 / 0.987 | 0.904 / 0.904 |
| tune (n = 76) | tr | before | 0.487 | 0.658 | 0.551 |
| tune (n = 76) | tr | after | 0.592 | 0.803 | 0.684 |
| test (n = 36) | en | before / after | 0.639 / 0.639 | 0.917 / 0.917 | 0.769 / 0.769 |
| test (n = 36) | tr | before | 0.222 | 0.417 | 0.312 |
| test (n = 36) | tr | after | 0.333 | 0.667 | 0.461 |
| holdout (n = 62) | tr | before / after | 0.210 / 0.323 | 0.387 / 0.468 | 0.277 / 0.383 |

English is unchanged because the translation applies to non-English locales only. Weak-query noise for Turkish on `tune` rose from 1.30 to 1.50 hits per out-of-domain query. `tune` and `test` are small (76 and 36), so treat single-digit point changes as noise; the Turkish R@5 gain on `test` is 9 of 36 queries. The dictionary covers fault and platform vocabulary and does not handle idioms ("sewing machine"-style similes) or unseen jargon.

### 2026-12-06: Turkish floor, hybrid weight sweep, dictionary additions (T84)

- **Provenance:** synthetic (the authored queries of this directory; no ride or personal data).
- **Corpus and protocol:** fault catalog from a local `vehicle-server` plus `vehicle-defs/docs/ideas` (773 chunks, the docs grew since 2026-12-02), `--exclude-holdout` index, model `intfloat/multilingual-e5-small@614241f622f5`. Every parameter was chosen on `tune` only (n = 76 answerable + 10 weak per locale); `test` (n = 36) was evaluated once for the tuned arm and once for the shipped default. Raw sweep tables (defs PR #263): `vehicle-defs/docs/test-results/rag/2026-12-06-tr-floor-sweep/`.
- **Sweep result (tune; figures before the dictionary entries, the committed sweep files include them and are about 0.01 higher):** `rrf_k` (10 to 100) changes nothing for Turkish (rank ties only). Weighting FTS above vector (2:1) lifts Turkish R@1 0.592 to 0.632 but costs English R@1 0.842 to 0.803, so it only makes sense per locale. A cosine floor of 0.86 cuts Turkish weak-query hits 1.50 to 0.40 for -0.013 R@5; a wider lexical gate (`lexical_top_n` 5) lifts Turkish R@5 0.776 to 0.882 but adds weak hits, which the floor offsets. Selected Turkish combination: `min_similarity` 0.86, `fts_weight` 2.0, `lexical_top_n` 5.
- **Change:** `RetrievalSettings.locale_overrides` (per-locale `min_similarity`, `fts_weight`, `lexical_top_n`), applied by `KnowledgeSearch` for the query locale; explicit constructor arguments still win. The tuned Turkish values are **opt-in**: `VEHICLE_MCP_RAG_LOCALE_OVERRIDES=1` (or any `VEHICLE_MCP_RAG_TR_MIN_SIMILARITY` / `_TR_FTS_WEIGHT` / `_TR_LEXICAL_TOP_N`), `eval --locale-overrides`. Default behaviour is unchanged. Nine plain-translation dictionary entries were added (sewing machine, clunk, tail, chassis, engage, came on, neutral, lever) for `tune` misses.

| Split | Locale | Before (2026-12-06 corpus, #52 dictionary) | Default after (dictionary entries) | Tuned overrides on |
|---|---|---|---|---|
| tune (n = 76) | en | R@1 0.842, R@5 0.987, MRR 0.901 | unchanged | unchanged |
| tune (n = 76) | tr | R@1 0.592, R@5 0.776, MRR 0.671, weak 1.50 | R@1 0.592, R@5 0.789, MRR 0.678, weak 1.50 | R@1 0.605, R@5 0.882, MRR 0.724, weak 1.00 |
| test (n = 36) | en | R@1 0.611, R@5 0.917, MRR 0.750 | unchanged | unchanged |
| test (n = 36) | tr | R@1 0.333, R@5 0.667, MRR 0.461, weak 2.00 | unchanged | R@1 0.250, R@5 0.583, MRR 0.394, weak 2.50 |
| holdout (n = 62) | tr | R@1 0.323, R@5 0.484, MRR 0.386 | unchanged | R@1 0.306, R@5 0.597, MRR 0.421 |

Reading: the tuned Turkish settings improve `tune` and holdout R@5 but lose three `test` queries at rank 1 and two at rank 5 (n = 36, so inside noise, but the sign disagrees with `tune`), so they stay opt-in until more Turkish queries exist. The English-only corpus remains the limit: the remaining Turkish misses are mostly `docs/ideas` sections and symptom queries the dictionary cannot bridge.

### 2026-12-23: the grown query set, default against the Turkish overrides (T84)

- **Provenance:** synthetic (the authored queries of this directory; no ride or personal data).
- **Question:** should the opt-in Turkish settings of 2026-12-06 become the default? They were left opt-in because `test` was small and disagreed with `tune`.
- **Corpus and protocol:** fault catalog from a local `vehicle-server` (commit `67a4334`) plus `vehicle-defs/docs/ideas` (774 chunks), `--exclude-holdout` index, `intfloat/multilingual-e5-small@614241f622f5`. Retrieval code as on `main` (v0.3.0). One deterministic run per arm; nothing was tuned. `overrides` = `eval --locale-overrides`.

| Split | Locale | Arm | R@1 | R@5 | MRR | Weak hits |
|---|---|---|---:|---:|---:|---:|
| tune (n = 96) | tr | default | 0.531 | 0.740 | 0.622 | 1.92 |
| tune (n = 96) | tr | overrides | 0.562 | 0.833 | 0.674 | 0.85 |
| test (n = 56) | tr | default | 0.357 | 0.661 | 0.465 | 1.43 |
| test (n = 56) | tr | overrides | 0.268 | 0.625 | 0.409 | 1.57 |
| holdout (n = 62) | tr | default | 0.323 | 0.484 | 0.386 | - |
| holdout (n = 62) | tr | overrides | 0.306 | 0.597 | 0.421 | - |
| tune (n = 96) | en | both | 0.771 | 0.969 | 0.846 | 1.77 |
| test (n = 56) | en | both | 0.607 | 0.893 | 0.735 | 2.14 |
| holdout (n = 62) | en | both | 0.565 | 0.839 | 0.671 | - |

Turkish queries won and lost by the overrides, per query:

| Split | Rank 1 won / lost | Top 5 won / lost |
|---|---:|---:|
| tune (n = 96) | 4 / 1 | 10 / 1 |
| test (n = 56) | 2 / 7 | 3 / 5 |
| test, T84 items only (n = 20) | 1 / 3 | 2 / 1 |
| holdout (n = 62) | 2 / 3 | 10 / 3 |

Reading: the overrides still help on `tune`, where they were chosen, and still lose rank 1 on `test`; the T84 items alone point the same way at rank 1. Each difference on `test` is a handful of queries, so the size is uncertain, but there is no evidence for making the overrides the default. They stay opt-in. The holdout top-5 gain comes from catalog complaint phrases, which are closer to the catalog's wording than a rider's question.
