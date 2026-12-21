# PragSplit — research artifact for review

**PragSplit: Lexical Interference and Cue Grounding in Vietnamese Pragmatic Sentiment**

This expanded artifact accompanies the 23-page anonymous review manuscript (8 main-text pages). It provides the reference implementation, dataset manifests, frozen prediction arrays, statistics, and additional saved per-run evidence for inspecting the results.

## Start here

| Item | Location |
|---|---|
| Manuscript | [PDF](submission-snapshot/PragSplit_Manuscript.pdf) |
| Editable LaTeX | [Overleaf source](overleaf/) and [exact ZIP](submission-snapshot/PragSplit_Overleaf.zip) |
| Method, configurations, and tests | [Software guide](software/README.md), [source](software/src/), [configurations](software/configs/), [tests](software/tests/) |
| Dataset design and annotation | [Dataset card](data/DATASET_CARD.md), [annotation rubric](data/ANNOTATION_RUBRIC.md), [source notices](data/SOURCE_NOTICES.md) |
| Results and predictions | [Paper summaries](data/results_summary/), [frozen prediction arrays](data/predictions_replay/) |
| Additional run records | [Metrics, calibration, and training history](additional-results/README.md) |
| Claim-to-evidence guide | [Review guide](REVIEW_GUIDE.md) |
| Verification | [Fresh CPU replay (145/145)](verification/frozen-contrast-replay.json), [verification records](verification/) |

## Quick CPU reproduction

From the repository root, run the integrity check. Then verify the dataset manifests and replay the frozen contrasts. The reference environment uses Python 3.13, NumPy 2.5.4, SciPy 1.18.1, and scikit-learn 1.9.1. The full replay uses 10,000 resamples. A fresh local replay with Python 3.14.5 and NumPy 2.4.5 passed 145/145 numerical comparisons, with maximum absolute difference 0.005 percentage points and all headline count assertions passing.

```bash
python verify_bundle.py
cd data
python -B scripts/verify_manifests.py
cd ../software
python -m pip install numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1
python -B scripts/replay_frozen_contrasts.py --replay-dir ../data/predictions_replay --summary-dir ../data/results_summary --min-comparisons 145 --out-json replay_10k.json
```

The complete training instructions, unit tests, and model dependencies are in the Software guide. Full training uses licensed upstream data reconstructed locally with the Data scripts. The accessible prediction archive enables numerical replay without raw text, model weights, or a GPU. Additional run metrics aid inspection of seed-level variability and calibration. The frozen paper summaries take precedence for the paper's primary comparisons.

The data package contains IDs, hashes, labels, numeric arrays, and offsets. Restricted Vietnamese source text and teacher rationales remain with their respective authorized holders. Source terms and license notices are included with the data and software.

# Package integrity

Run `python verify_bundle.py` from this repository to check the SHA-256 of every listed file.
The original review archives, PDF, and their own checksum manifest are under `submission-snapshot/`.
The expanded copies provide direct navigation on GitHub.

This repository is a supplementary supervisor-review artifact. The manuscript PDF and submission archives are the exact versions from the official submission directory. For the submitted paper's scientific claims, use the matching official data summaries and the prescribed replay commands.
