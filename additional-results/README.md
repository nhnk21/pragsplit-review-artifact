# Additional saved run evidence

This directory contains 2,817 original JSON files from the phase-three and rebuttal result trees. The records include saved per-run metrics, training histories, calibration parameters, eligible run manifests and selected statistical summaries. The index records the original repository-relative location and SHA-256 of every file. The two trees preserve the historical run names; the rebuttal results are post-freeze exploratory evidence.

A metadata filter excluded 59 candidate files with fields or values outside the allowed numeric and short ASCII metadata scope. The bundle contains neither the raw restricted corpora nor free-text teacher rationales. Use the official summaries in `../data/results_summary/` and the prediction replay for the primary paper claims. These additional numerical files provide inspection evidence and do not establish a new training run.

- [Phase-three records](results_phase3/)
- [Post-freeze records](results_rebuttal/)
- [Inventory and hashes](INDEX.json)
- [Browse selected per-run metrics as CSV](run-metrics.csv). The CSV projects scalar values directly from the retained metric JSON files. `source_file` and `json_group` identify the original record. Blank cells mean the metric was not recorded at that JSON group.
