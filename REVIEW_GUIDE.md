# PragSplit review guide

Read the [manuscript](submission-snapshot/PragSplit_Manuscript.pdf) alongside the following evidence. The claims below identify the comparison and the relevant evidence files; confidence intervals, multiple-testing corrections, and complete denominators are in the linked sources.

| Review question | Manuscript evidence | Underlying artifact |
|---|---|---|
| Do lexical and evaluative labels benefit differently from task separation? | Tables 2–3, 10, 13, 15. Lexical gains survive Holm correction in 14/18 comparisons; evaluative gains in 0/18. | [Held-out summaries](data/results_summary/test_bootstrap_summary.json), [frozen arrays](data/predictions_replay/), [hierarchical bootstrap](software/src/eval/bootstrap.py) |
| Is abstention improved under matched calibration? | Tables 19–21, 27 and Figure 2. The evaluation uses development-frozen calibration and transported thresholds. | [Calibration summary](data/results_summary/calibration_parity_and_em.json), [held-out summaries](data/results_summary/test_bootstrap_summary.json), [replay](software/scripts/replay_frozen_contrasts.py) |
| Do human cue spans improve grounding? | Figure 3 and cue intervention results. Classification and grounding outcomes must be read together. | [Faithfulness and risk summary](data/results_summary/cue_faithfulness_and_aurc.json), [intervention implementation](software/scripts/run_causal_faithfulness.py), [additional run statistics](additional-results/results_rebuttal/) |
| Does the benefit depend on architecture, loss, or gradient scaling? | Tables 4, 13, 22–24. Inspect matched controls and the distinction between the five-seed primary design and additional controls. | [Mechanistic and efficiency results](data/results_summary/mechanistic_controls_and_efficiency.json), [condition configs](software/configs/conditions/), [post-freeze contrast inventory](data/results_summary/post_freeze_exploratory_contrasts_147x4.json) |
| Does transfer to English hold? | Tables 14 and 26, Figure 4. BESSTIE adaptation uses five seeds. | [Held-out summaries](data/results_summary/test_bootstrap_summary.json), [BESSTIE predictions](data/predictions_replay/frozen_besstie_s5.npz), [training script](software/scripts/run_besstie.py) |
| Can the splits and claims be independently checked? | Dataset and evaluation sections; appendix. | [Split manifests](data/manifests/), [dataset verification](data/scripts/verify_manifests.py), [prediction replay](software/scripts/replay_frozen_contrasts.py) |

## How to inspect the additional run evidence

Use the original directory hierarchy and the [index](additional-results/INDEX.json) to locate a backbone, condition, seed, and split. `metrics*.json` records aggregate performance, `history.json` records epochs and selection scores, `calibration.json` records fitted parameters, and eligible run manifests provide training metadata. The `results_phase3` tree includes stored phase-three evidence and the `results_rebuttal` tree contains post-freeze exploratory work. These files retain their original bytes. The manuscript and archived prediction replay define the frozen comparisons. No new model inference or training was performed to assemble this review edition.

The original submission archives include code and data provenance. The [software guide](software/README.md) describes the scope of replay, omitted secondary runners and requirements for obtaining licensed upstream data. Do not interpret stored numeric outputs as a new independent training reproduction.
