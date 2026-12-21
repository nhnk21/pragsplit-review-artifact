# PragSplit Data Companion

This package provides the license-compliant, ID-only data manifests, split reconstruction
utilities, and machine-readable aggregated evaluation summaries accompanying the PragSplit
manuscript.

## Redistribution Policy

To respect upstream licenses and dataset terms of use, this companion package distributes
**zero raw social-media comment texts** from restricted Vietnamese sources (`ViGoEmotions`,
`UIT-VSMEC`, `ViCTSD`, `VOZ-HSD`, `UIT-VSFC`, and `ViISA`). Instead, every split manifest
contains:

- Canonical `example_id` and upstream `source_record_id` keys,
- UTF-8 `text_sha256` integrity digests,
- Multi-label pragmatic annotations, intended polarity, and emotion labels,
- Integer character-offset spans (`[start, end)`) for training-only cue supervision, and
- Exact near-duplicate exclusion lists (stripped-punctuation exact match and character
  similarity >= 0.85).

Publicly redistributable English `BESSTIE` (CC-BY-4.0) is indexed identically by split IDs
and can be obtained directly from the official Hugging Face release (`unswnlporg/BESSTIE`).

## Package Structure

- `DATASET_CARD.md`: Detailed corpus composition, label taxonomy, split sizes, and IAA summary.
- `ANNOTATION_RUBRIC.md`: Operational annotation rubric and boundary rules for all six pragmatic
  heads, conventionalized loanword exclusions, idiom boundaries, standalone-clarity guidelines,
  and adjudication protocol (zero raw restricted comment text).
- `LICENSE`: Licensing terms for newly authored non-text annotations (`CC-BY-NC-4.0`) and scripts
  (`MIT`), subject to upstream dataset licenses in `SOURCE_NOTICES.md`.
- `LABEL_SCHEMA.json`: Canonical label ordering, lexical vs. evaluative partition, and `ViISA`
  3-to-2 renormalization rule.
- `SOURCE_NOTICES.md`: Upstream source attributions, citations, and licensing notes.
- `manifests/`:
  - `v1_splits.jsonl`: ID-only manifest for all 12,622 in-domain records (`train`, `dev`, `test`),
    with boolean split-membership flags (`in_dev_deduped_train` on train rows; `in_v1_test_clean`
    on test rows) and train-time human cue/surface offsets (`train_supervision_offsets`, mapped to
    `train_only` during reconstruction by `scripts/reconstruct_splits.py`).
  - `v1_dedup_exclusions.json`: Exact near-duplicate and noise exclusion audit (`train` vs. `dev`
    and `v1/test` vs. `v1/train`).
  - `h4_bidirectional_splits.json`: Held-out-source (`CrossSource`, internal alias `H4`)
    bidirectional transfer splits (`ViGoEmotions -> UIT-VSMEC` and `UIT-VSMEC -> ViGoEmotions`).
  - `h6_splits.jsonl`: ID-only manifest for the 1,000 out-of-source `CrossPlatform` (internal
    alias `H6`) records (`h6_random_600` = `CP-Random` and `h6_challenge_400` = `CP-Challenge`,
    with length strata).
  - `h6_spotcheck_50_summary.json`: Aggregate blind standalone-clarity and agreement statistics
    on a 50-item stratified sample of `H6`.
  - `v1_test_eval_cue_offsets.json`: Evaluation-only integer `[start, end)` character-offset spans
    for the 552 cued `v1/test` items (zero raw comment texts) used to reconstruct
    `v1_test_human_cues.json` locally for post-hoc attribution analysis.
  - `external_splits.json`: Split IDs, `text_sha256` digests, canonical non-text labels, and
    deduplication exclusion lists for `BESSTIE`, `ViISA`, `UIT-VSFC`, and `UIT-VSMEC`.
  - `protocol_freeze_provenance.json`: Machine-readable SHA-256 provenance of all split manifests,
    `frozen_primary` (`S=5`) vs. `post_freeze_exploratory` (`S=3`) classification, clean-vs-full
    split mapping, and checkpoint/parameter provenance notes.
- `results_summary/`: Machine-readable aggregated metrics and 10,000-resample paired bootstrap
  summaries backing all tables and figures in the paper, including the full 588-row
  `post_freeze_exploratory_contrasts_147x4.json` (`147` contrasts x `4` metrics), held-out `B1`
  and matched `B1+ASL+PoolMid` lexical specialist contrasts, full 5-seed and 10-seed paired
  `mDeBERTa-v3-base` (`Flat+PoolMid`, `Branch-Adapter+Cue`, `PragSplit`) stability & variance
  tests, exact 1-factor `PragSplit (eta=1.0)` and `+Fork (eta=1.0)` controls, supervised
  `Qwen2.5-7B-Instruct` LoRA OOD comparator, per-source `CP-Random` (`ViCTSD` vs. `VOZ-HSD`)
  diagnostics, selective-polarity `AURC`/`E-AURC`, fixed-coverage Risk@Coverage
  (`70%/80%/90%/100%`), transported `v1/dev`-frozen threshold risk & realized coverage,
  unseen-cue lexical generalization diagnostics, per-head classwise ECE, stratified 5-strata +
  paired-CI faithfulness, and the 2x2 factorial DiD summary.
- `predictions_replay/`: License-safe, ID-only numeric prediction replay archive (`manifest.json`
  plus seven compressed `.npz` archives totaling ~12.9 MB / ~12.3 MiB, including `v1/dev`
  temperature-scaled polarity probabilities, full 10-seed `mDeBERTa` stability controls, exact
  1-factor `eta=1.0`, and `Qwen2.5-7B-Instruct` LoRA OOD predictions in
  `controls_s10_and_qwen7b.npz`, containing zero raw comment text and zero Vietnamese diacritics)
  enabling independent CPU recomputation of all headline frozen contrasts and mechanistic controls
  via `scripts/replay_frozen_contrasts.py` in `PragSplit_Software.zip`.
- `scripts/reconstruct_splits.py`: Joins upstream corpora onto the ID-only manifests and verifies
  `text_sha256` integrity.
- `scripts/verify_manifests.py`: Verifies `CHECKSUMS.sha256`, `predictions_replay/` archive
  integrity, split counts, and absence of restricted raw text fields or Vietnamese diacritics.
- `CHECKSUMS.sha256`: SHA-256 digests for all files in this package.

## Quick Verification

```bash
python scripts/verify_manifests.py
```

## Reconstructing Local Splits

After obtaining the upstream datasets from their official maintainers (see `SOURCE_NOTICES.md`),
place the upstream JSONL/CSV/TSV/Parquet files in a local folder (for example `./upstream/`) and run:

```bash
python scripts/reconstruct_splits.py   --upstream-dir ./upstream   --manifests-dir ./manifests   --out-dir ./reconstructed_data   --include-external
```

Add `--phobert-segment` (with `--segmenter pyvi` or `--segmenter vncorenlp [--vncorenlp-dir /path/to/vncorenlp]`, default `pyvi`) to emit `text_phobert` word-segmented fields AND automatically re-project `cue_spans_phobert_char` from `cue_spans_char` onto the segmented string for `PhoBERT-base-v2` training/evaluation (omit `--include-external` if you only need Vietnamese `v1`/`CrossSource (H4)`/`CrossPlatform (H6)`).

Optional Python prerequisites for `scripts/reconstruct_splits.py` (standard-library only by default for JSONL/CSV/TSV without segmentation):
- `pyvi` (`pip install pyvi`): required only when passing `--phobert-segment --segmenter pyvi`.
- `py_vncorenlp` (`pip install py_vncorenlp`, plus a local VnCoreNLP model directory via `--vncorenlp-dir`): required only when passing `--phobert-segment --segmenter vncorenlp`.
- `pyarrow` (`pip install pyarrow`) or `pandas`: required only when ingesting `.parquet` upstream files under `--upstream-dir`.

Output subdirectories align directly with the `--data-dir data_dev`, `--data-heldout-dir data_heldout`, and `--data-external-dir data_external` defaults in `PragSplit_Software.zip`:

- `data_dev/p1_v1_dev/{train.jsonl, dev.jsonl}` (`train.jsonl` is dev-deduped, 8,352 rows)
- `data_heldout/tier1_h4_test/{vigo_to_vsmec, vsmec_to_vigo}/{train.jsonl, val.jsonl, test.jsonl}`
- `data_heldout/tier2_h6/{h6_random_600.jsonl, h6_challenge_400.jsonl}`
- `data_heldout/tier4_v1_test/{v1_test_full.jsonl, v1_test_clean.jsonl}` (filtered by JSON key `in_v1_test_clean`; train-time cue offsets are mapped from `manifests/v1_splits.jsonl -> train_supervision_offsets -> train_only`, while evaluation-only test cue offsets live in `manifests/v1_test_eval_cue_offsets.json` -> `v1_test_human_cues.json`)

By default `scripts/reconstruct_splits.py` fails fast (non-zero exit) if ANY expected split has unmatched/missing rows, printing exact `matched / expected` counts per split. Pass `--allow-partial` only for partial local subsets or synthetic smoke tests.
