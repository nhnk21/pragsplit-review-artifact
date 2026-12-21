# PragSplit: Lexical Interference and Cue Grounding in Vietnamese Pragmatic Sentiment

This software package provides the reference implementation, configuration files, evaluation utilities, diagnostic scripts, and unit tests for PragSplit.

## Overview

PragSplit addresses representation interference, negativity-prior shortcuts, and probability miscalibration in multi-label pragmatic sentiment analysis through three components:

1. **Functional Task Fork (M1)**: Clones the top `K` transformer encoder layers into an evaluative branch (shared by `implicit`, `sarcasm`, `irony`, `mocking`, and `polarity_intended`) and a lexical branch (shared by `idiom` and `code_switch`), with gradient scaling (`0.5`) on the evaluative branch into the shared trunk.
2. **Detached Human Cue-Span Grounding (M2)**: Uses training-only human cue-span supervision via an attention pooling head over a detached evaluative pass `EvalLayers(sg(H_shared))`, stopping auxiliary span-supervision gradients from propagating into the shared trunk and lexical layers. At inference, no cue inputs are passed, and the concatenated representation `e_rep = [h_cls; c_eval]` feeds both `eval_head` and `pol_head`.
3. **Uniform Asymmetric Loss and Out-of-Fold Calibration (M4)**: Trains all six pragmatic heads with Asymmetric Loss (`gamma_neg=3.0`, `m=0.05`) and fits per-head out-of-fold Platt scaling and polarity temperature scaling on the development split before frozen single-pass evaluation on held-out test sets. `configs/conditions/p6_v2_cue_det.yaml` retains the dev-frozen primary evaluative non-negative polarity weight (`w=2.0`) to reproduce the locked primary runs, while `configs/conditions/p6_v2_w1.yaml` provides the simpler `w=1.0` setting recommended as an exploratory simpler default per Table 22.

An adapted variant (`PragSplit-BESSTIE`) transfers the functional fork, Asymmetric Loss, and zero-initialized residual coupling to binary sarcasm and sentiment classification on English BESSTIE without cue supervision.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10+ and PyTorch 2.1+ are recommended. Reference tests and GPU training were verified on **Python 3.13, PyTorch 2.11.0+cu128, Transformers 4.51.3, Accelerate 1.16.0, NumPy 2.5.4, scikit-learn 1.9.1, and SciPy 1.18.1** (`scripts/run_causal_faithfulness.py` automatically enforces eager self-attention extraction with a manual scaled dot-product fallback for PyTorch SDPA / Transformers 5.x compatibility). A CUDA-capable GPU is required for fine-tuning and local 7B LLM evaluation; the unit test suite and frozen-prediction replay run on CPU.

## Repository Structure

```text
.
|-- src/
|   |-- constants.py                # Canonical label spaces and held-out path guards
|   |-- data/                       # Dataset loading, deduplication, cue supervision, text cleaning
|   |-- models/                     # PragSplit, PragSplit-BESSTIE, baselines, losses, calibration
|   |-- train/                      # Training loop, dataset collation, HPO, experiment entrypoint
|   `-- eval/                       # Metrics, hierarchical bootstrap, held-out evaluator, local LLM runner
|-- scripts/
|   |-- run_ablation_suite.py       # Multi-seed ablation and control runner (all 4 backbones + all post-freeze controls)
|   |-- run_train_and_eval.py       # Train with checkpoint export and run held-out evaluation
|   |-- eval_heldout_checkpoint.py  # Single-pass held-out checkpoint evaluator
|   |-- run_cross_source_h4.py      # Bidirectional cross-source transfer runner
|   |-- run_besstie.py              # Cross-lingual English BESSTIE trainer, ablations, and evaluator (S=5)
|   |-- run_qwen7b_lora_ood.py      # Supervised Qwen2.5-7B-Instruct pure-PyTorch LoRA multi-task OOD comparator
|   |-- run_causal_faithfulness.py  # Calibrated within-model causal intervention, pol_grad/eval4_grad, 5-strata erasure, and 10k paired CIs
|   |-- run_constructed_vi_qualitative.py  # Author-constructed Vietnamese qualitative probe (zero corpus overlap)
|   |-- benchmark_efficiency.py     # Post-fork params, VRAM, bs=64 throughput, and batch=1 p50/p95 latency (encoders + 7B LLMs)
|   |-- run_heldout_bootstrap.py    # 10,000-resample hierarchical paired bootstrap + Holm correction (S=5 BESSTIE & VI)
|   `-- replay_frozen_contrasts.py  # Independent CPU replay of all headline contrasts from Data.zip/predictions_replay/ (no GPU/raw text)
|-- analysis/
|   |-- exact_bpe_cue_faithfulness.py  # Exact HF-tokenizer cue-span attention faithfulness evaluation
|   |-- mechanistic_diagnostics.py     # Disagreement uncertainty (AUROC) and selective risk (AURC)
|   `-- run_diagnostics_batch.py       # Batch runner across multi-seed predictions
|-- configs/
|   |-- backbones/                  # Backbone YAML configs aligned with Table 9 (PhoBERT-v2, ViSoBERT, mDeBERTa-v3, XLM-R-large)
|   |-- conditions/                 # Primary (B0-B3, P4_v2-P6_v2, P7_v2_m3_ablated) and all post-freeze control YAMLs
|   `-- llm_prompts/                # Fixed VI (ID-only exemplars), EN BESSTIE, and B3/Fork+Rat teacher rationale prompt specs
|-- paper_assets/
|   |-- generate_paper_assets.py    # LaTeX table and vector PDF figure generator (reads per-seed runs in results_dev/ and results_heldout/)
|   `-- draw_arch_figure.py         # Vector architecture diagram generator
|-- tests/                          # CPU unit tests for models, losses, guards, metrics, and LLM parsing
|-- requirements.txt
|-- LICENSE
`-- CHECKSUMS.sha256
```

## Running Unit Tests

All unit tests run on CPU without downloading external model weights or reading restricted datasets:

```bash
python -m pytest -q
```

## Reproducing Experiments

Prepared splits follow the JSONL schema documented in the companion Data package (`PragSplit_Data.zip`), which provides ID-only split and deduplication manifests alongside reconstruction scripts for licensed upstream corpora. To respect upstream dataset redistribution terms, `configs/llm_prompts/vi_pragmatic_prompts_v2.json` stores only `example_id` and gold labels for the 8-shot exemplars; pass `--exemplar-source-jsonl path/to/reconstructed/v1/train.jsonl` at runtime to hydrate exemplar texts locally.

### 1. Development Ablation Ladder

```bash
python scripts/run_ablation_suite.py   --backbone phobert_base_v2   --sandboxes p1_v1_dev   --p1-conditions b2 p4_v2 p5_v2 p6_v2 p7_v2   --b2-lr 5e-5 --p4-lr 5e-5 --p5-lr 5e-5   --fork-layers 3   --seeds 17 29 43 59 71   --output-root runs_ablation
```

*Optional rationale-distillation baselines (`b3` and `p5_rat`):* Because LLM-generated teacher rationales are withheld from the public release to respect upstream dataset redistribution terms, `b3` and `p5_rat` are omitted from the default command above. To reproduce them, first generate teacher rationales locally using `configs/llm_prompts/vi_rationale_teacher_prompt.json` over your reconstructed training split (populating `train_only.teacher_rationale` and `teacher_rationale_mask=True`), then pass `--p1-conditions b3 p5_rat`. (`src/train/run_experiment.py` fails fast with a clear `ValueError` if `lambda_rat > 0` is run on a split with zero active rationales.)

*Note on mechanistic controls, batch sizes, and Appendix Table 11 secondary baselines:* All de-confounding and Pareto controls reported in Tables 4 and 23–24 are included with full YAML configs and CPU unit tests, including `p4_flat_pool_mid.yaml` (`Flat+PoolMid`), `p4_par_asym.yaml` (`Unforked-Asym`), `p4_adapter.yaml` (`Branch-Adapter`), `p4_adapter_cue.yaml` (`Branch-Adapter + Cue`), `p6_v2_no_gscale.yaml` (`PragSplit eta=1.0`), `sym_fork_semantic.yaml` (`Sym-Fork`), and `sym_fork_rand1.yaml` (`Sym-Rand-1`), along with the supervised `Qwen2.5-7B-Instruct` LoRA OOD comparator (`scripts/run_qwen7b_lora_ood.py`). The lexical `B0` TF-IDF baseline runs directly via `python -m src.train.run_experiment --condition B0 --sandbox p1_v1_dev --data-dir data_dev --output-dir runs_ablation/b0 --seeds 17 29 43 59 71`. Secondary in-domain reference runners reported only in Appendix Table 11 (`Vistral-7B` QLoRA SFT and external `gpt-4o-mini` API evaluation) are omitted from this self-contained package; their hyperparameters are documented in Appendix A and aggregated reference metrics are included in `PragSplit_Data.zip`. In Table 9, the peak training VRAM comparison in `scripts/benchmark_efficiency.py` standardizes `micro_batch_size=16` across base encoders (and `8` with gradient checkpointing for XLM-R-large), whereas `configs/backbones/{phobert_base_v2,visobert}.yaml` default to `micro_batch_size=32, grad_accum_steps=1` (same effective batch size 32).

### 2. Held-Out Checkpoint Evaluation (H6, ViISA, UIT-VSFC, v1/test)

```bash
python -m src.train.run_experiment   --backbone-config configs/backbones/phobert_base_v2.yaml   --condition-config configs/conditions/p6_v2_cue_det.yaml   --sandbox p1_v1_dev   --data-dir data_dev   --output-dir runs_heldout/phobert_base_v2/p6_v2   --seeds 17 29 43 59 71   --save-checkpoint

python scripts/eval_heldout_checkpoint.py   --run-dir runs_heldout/phobert_base_v2/p6_v2/seed_17   --data-heldout-dir data_heldout   --data-external-dir data_external   --output-dir results_heldout/eval_p1/phobert_base_v2/p6_v2/seed_17   --confirm-heldout-eval
```

### 3. Bidirectional Cross-Source Transfer

```bash
python -m src.train.run_experiment   --backbone-config configs/backbones/phobert_base_v2.yaml   --condition-config configs/conditions/p6_v2_cue_det.yaml   --sandbox tier1_h4_vigo_to_vsmec   --data-dir data_heldout   --output-dir results_heldout/tier1_h4/phobert_base_v2/tier1_h4_vigo_to_vsmec/p6_v2   --seeds 17 29 43 59 71   --allow-test-eval
```

### 4. Cross-Lingual English BESSTIE

```bash
python scripts/run_besstie.py   --condition PRAGSPLIT_BESSTIE   --backbone microsoft/mdeberta-v3-base   --data-dir data_external/besstie   --mode in_mixture   --output-dir results_heldout/besstie/in_mixture/pragsplit_besstie   --seeds 17 29 43 59 71   --confirm-heldout-eval
```

### 5. Local Open-Weight 7B LLM Evaluation

```bash
python -m src.eval.run_local_llm   --model Qwen/Qwen2.5-7B-Instruct   --prompt-config configs/llm_prompts/vi_pragmatic_prompts_v2.json   --exemplar-source-jsonl data_dev/p1_v1_dev/train.jsonl   --modes zero_shot eight_shot pmp   --task vi_pragmatic   --input-jsonl data_heldout/tier2_h6/h6_random_600.jsonl   --output-dir results_heldout/llm_h6/qwen25_7b/random_600   --quantization bf16   --batch-size 8   --prefill-brace   --allow-remote-download   --allow-test-eval
```

*(Note: `src.eval.run_local_llm` defaults to `local_files_only=True` for offline reproducibility; include `--allow-remote-download` on first run if `Qwen/Qwen2.5-7B-Instruct` is not yet cached locally.)*

### 6. Mechanistic Diagnostics, Causal Faithfulness, Efficiency, and Paper Assets

```bash
python analysis/exact_bpe_cue_faithfulness.py --help
python analysis/run_diagnostics_batch.py --help
python scripts/run_causal_faithfulness.py --help
python scripts/benchmark_efficiency.py --bench-llms --exemplar-source-jsonl data_dev/p1_v1_dev/train.jsonl
python scripts/run_heldout_bootstrap.py --help
python scripts/replay_frozen_contrasts.py --replay-dir path/to/PragSplit_Data/predictions_replay --summary-dir path/to/PragSplit_Data/results_summary
python paper_assets/generate_paper_assets.py --from-data-summary path/to/PragSplit_Data/results_summary --output-dir paper_assets_out
python paper_assets/draw_arch_figure.py --output-dir paper_assets_out/figures
```

### Scope: Numeric Replay vs. Full Upstream Retraining

- **Independent Numeric Replay (CPU-only, zero GPU, zero raw text):** `scripts/replay_frozen_contrasts.py` reads the license-safe, ID-only numeric arrays in `PragSplit_Data.zip/predictions_replay/` (`allow_pickle=False`) and recomputes every primary and control contrast from scratch on CPU (default `--n-resamples 10000`; pass `--n-resamples 2000` for a ~1 min smoke check, which emits an explicit resolution warning below 5,000 resamples). When `--summary-dir` is supplied, it cross-checks >=50 (145 on full release, including 36 transported `v1/dev`-frozen threshold checks and 35 `S=10` stability / `P6_V2_NO_GSCALE` / `Qwen2.5-7B` LoRA OOD checks) independently recomputed point estimates against `results_summary/` and fails fast (exit code 2) if fewer than 40 comparisons match or any contrast drifts by >0.05 pp.
- **Full Upstream Retraining (CUDA GPU + licensed corpora):** Training checkpoints from scratch requires reconstructing the Vietnamese JSONL splits from licensed upstream corpora using `PragSplit_Data.zip/reconstruct_splits.py` (see `PragSplit_Data.zip/README.md` and `ANNOTATION_RUBRIC.md`) and running Sections 1–5 above on GPU.

#### Table-to-Replay Mapping

| Paper Tables / Figures | Independently Replayed by `replay_frozen_contrasts.py` | Summary Artifact in `PragSplit_Data.zip/results_summary/` |
| --- | --- | --- |
| Tables 2–3, 10, 13, 15 (`Lex-2` 14/18, `Eval-4` 0/18, `CP` Brier 5/8) | Yes (`frozen_v1_test_s5.npz`, `frozen_cs_h4_s5.npz`, `frozen_cp_h6_s5.npz`) | `test_bootstrap_summary.json` |
| Tables 19–21, 27, Fig. 2 (`CP-Random` per-source, `Risk@Coverage`, transported `v1/dev` thresholds, ECE, AURC 3/4 & 1/4) | Yes (`frozen_v1_test_s5.npz`, `frozen_cp_h6_s5.npz`, `frozen_v1_dev_pol_s5.npz`) | `test_bootstrap_summary.json`, `calibration_parity_and_em.json` |
| Tables 14, 26, Fig. 4 (`BESSTIE` S=5 `in_mixture`, `G->R`, `R->G`) | Yes (`frozen_besstie_s5.npz`) | `test_bootstrap_summary.json`, `calibration_parity_and_em.json` |
| Table 22 (`w=2.0` vs exploratory `w=1.0` sensitivity) | Via `configs/conditions/p6_v2_w1.yaml` | `calibration_parity_and_em.json` |
| Tables 4, 13, 23–24 (`B1`, `B1+ASL+PoolMid` with `m=6` & `m=24` BH-FDR, `mDeBERTa` `P6_V2_NO_GSCALE` `S=3` & `S=10` stability, `Qwen2.5-7B` LoRA OOD) | Yes (`controls_b1_and_mdeberta.npz`, `controls_s10_and_qwen7b.npz`) | `mechanistic_controls_and_efficiency.json` |

To regenerate summary plots (`fig1`–`fig4`) and core LaTeX row fragments (`ablation_ladder.tex`, `tier1_h4.tex`, `tier2_h6.tex`, `tier4_continuity.tex`, using the matched dev-Platt comparator) directly from the companion Data package without running multi-seed GPU training, extract `PragSplit_Data.zip` and run `paper_assets/generate_paper_assets.py --from-data-summary path/to/PragSplit_Data/results_summary --output-dir paper_assets_out`. Full per-seed regeneration without `--from-data-summary` reads per-seed JSON outputs populated under `results_dev/` and `results_heldout/` after running the training and evaluation commands above.

## License

This codebase is released under the MIT License (see `LICENSE`). Upstream datasets remain governed by their respective licenses as documented in the companion Data package.
