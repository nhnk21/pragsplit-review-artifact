# Dataset Card: PragSplit Evaluation Benchmarks

## Task Summary

Each comment is annotated with six binary pragmatic markers (`implicit`, `sarcasm`, `irony`,
`idiom`, `code_switch`, `mocking`), a three-way intended polarity label (`negative`, `neutral`,
`positive`), and a seven-way emotion label (`anger`, `disgust`, `enjoyment`, `fear`, `sadness`,
`surprise`, `other`). In PragSplit, the six pragmatic heads are partitioned functionally into:

- **Evaluative discourse heads (4):** `implicit`, `sarcasm`, `irony`, `mocking`.
- **Token-local lexical heads (2):** `idiom`, `code_switch`.

## Paper-to-Manifest Split Alias Mapping

To keep filenames concise and backwards-compatible with training/evaluation scripts, manifests
and summary JSON keys use the following one-to-one mapping to paper benchmark names:

- `v1` -> **In-Domain (`v1`)** (`train`, `dev`, `test`, `v1_test_clean`)
- `H4` (`h4_*`, `tier1_h4_*`) -> **`CrossSource`** (`ViGoEmotions -> UIT-VSMEC` and `UIT-VSMEC -> ViGoEmotions`)
- `H6` (`h6_*`, `tier2_h6_*`) -> **`CrossPlatform`** (`h6_random_600` = **`CP-Random`**, `h6_challenge_400` = **`CP-Challenge`**)

## Split Inventory

| Benchmark | Split | Rows | Source Composition | Deduplication Audit |
|---|---|---:|---|---|
| In-Domain (`v1`) | `train` | 8,412 (8,352 deduped vs. `dev`) | `ViGoEmotions`, `UIT-VSMEC` | 60 train rows removed vs. `dev` (>=0.85) |
| In-Domain (`v1`) | `dev` | 2,104 | `ViGoEmotions`, `UIT-VSMEC` | Untouched development split |
| In-Domain (`v1`) | `test` (`full` / `clean`) | 2,106 / 2,047 | `ViGoEmotions` (1,477), `UIT-VSMEC` (629) | 59 rows flagged in `v1_test_clean` (49 train-test dups + 10 punct/emoji noise) |
| Held-Out-Source (`H4`) | `ViGoEmotions -> UIT-VSMEC` | 6,207 tr / 1,104 val / 629 test | Cross-source transfer | Cross-source and train-val >=0.85 deduped |
| Held-Out-Source (`H4`) | `UIT-VSMEC -> ViGoEmotions` | 2,665 tr / 471 val / 1,477 test | Cross-source transfer | Cross-source and train-val >=0.85 deduped |
| Cross-Platform (`H6`) | `h6_random_600` | 600 | `ViCTSD` (300), `VOZ-HSD` (300) | 1 near-duplicate vs. `v1/train+dev` logged |
| Cross-Platform (`H6`) | `h6_challenge_400` | 400 | `VOZ-HSD` (343), `ViCTSD` (57) | 1 near-duplicate vs. `v1/train+dev` logged |
| Cross-Lingual (`BESSTIE`, EN) | `train` / `dev` / `test` | 7,515 / 1,330 / 1,211 | `en-AU`, `en-IN`, `en-UK` (Google Places, Reddit) | 18 train rows removed (>=0.85) |
| Zero-Shot Implicit (`ViISA`, VI) | `eval` | 302 | 260 negative / 42 positive | 0 overlap vs. `v1/train+dev` |
| Sentiment Retention (`UIT-VSFC`) | `clean_test` | 3,164 (of 3,166) | Student feedback (3-way polarity) | 2 near-duplicates removed vs. `v1/train+dev` |
| Emotion Retention (`UIT-VSMEC`, optional) | `clean_test` | 690 (of 693) | Official UIT NLP Group emotion test (optional clean manifest, unused in paper tables) | 3 near-duplicates removed vs. `v1/train+dev` |

## Human Annotation Disagreement Summary (`v1/test`, n=2,106)

- **Pragmatic labels (all 6 heads exact):** 1,817 agreed (86.3%), 289 disagreed (13.7%).
- **Intended polarity:** 1,972 agreed (93.6%), 134 disagreed (6.4%).
- **Positive pragmatic counts (`v1/test`, n=2,106):** `implicit=166` (7.88%), `sarcasm=131`
  (6.22%), `irony=110` (5.22%), `idiom=162` (7.69%), `code_switch=172` (8.17%),
  `mocking=203` (9.64%).
- **Human cue-span annotations (`v1/test` evaluation only, never model input):** 552 rows carry
  explicit human cue spans used strictly for post-hoc token-attribution faithfulness analysis.

## Out-of-Source `H6` Natural Prevalence & Length Strata

- `h6_random_600` positive counts: `implicit=78` (13.0%), `sarcasm=5` (0.83%), `irony=34` (5.7%),
  `idiom=16` (2.7%), `code_switch=109` (18.2%), `mocking=71` (11.8%).
  Length strata: `short_le15=244`, `mid_16_30=191`, `long_gt30=165`.
- `h6_challenge_400` positive counts: `implicit=115` (28.8%), `sarcasm=56` (14.0%), `irony=92` (23.0%),
  `idiom=130` (32.5%), `code_switch=128` (32.0%), `mocking=197` (49.3%).
  Length strata: `short_le15=85`, `mid_16_30=123`, `long_gt30=192`.
- Internal 50-item blind spot-check (`25` random + `25` challenge): `42/50` (84.0%) standalone
  clear (`44.4%` short, `86.4%` mid, `100.0%` long; `92.7%` mid+long), `49/50` (98.0%,
  Cohen's kappa = 0.966) blind polarity agreement, `38/50` (76.0%, kappa = 0.516) any-pragmatic
  agreement.
