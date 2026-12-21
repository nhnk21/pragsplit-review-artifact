# Upstream Source Attributions, License Matrix, and API Governance

No raw comment texts from restricted Vietnamese datasets are redistributed in this package.
Researchers must obtain upstream text corpora directly from their respective authors/maintainers
and join them locally using `scripts/reconstruct_splits.py`. Newly authored non-text annotations,
manifests, and summaries are released under `CC-BY-NC-4.0`, and scripts under `MIT` (see `LICENSE`),
strictly subject to upstream license terms below.

## 7-Source License and Governance Matrix

| # | Dataset | Version / Citation | Upstream License / Terms | Raw-Text Redistribution | Derived Artifact Status in This Package |
|---|---|---|---|---|---|
| 1 | **ViGoEmotions** | Hung et al. (2026), EACL 2026 | Academic research terms (upstream authors) | **Prohibited here** (0 raw texts) | ID-only `example_id`, `source_record_id`, `text_sha256`, new pragmatic/polarity/emotion labels & integer cue offsets |
| 2 | **UIT-VSMEC** | Ho et al. (2020), UIT NLP Group | Academic dataset license (UIT NLP Group request form) | **Prohibited here** (0 raw texts) | ID-only manifest, `text_sha256`, new annotations & optional `clean_test` manifest (`690` rows, unused in paper tables) |
| 3 | **UIT-VSFC** | Nguyen et al. (2018), UIT NLP Group (`ura-hcmut/UIT-VSFC`) | Academic dataset license (UIT NLP Group) | **Prohibited here** (0 raw texts) | ID-only `clean_test` manifest (`3,164` rows, 2 near-dups removed vs. `v1/train+dev`) + canonical polarity labels |
| 4 | **ViCTSD** | Nguyen et al. (2021), UIT NLP Group | Academic research license (UIT NLP Group) | **Prohibited here** (0 raw texts) | ID-only `CrossPlatform` (`H6`) manifest (`300` random + `57` challenge rows), `text_sha256`, new pragmatic/polarity labels |
| 5 | **VOZ-HSD** | Nguyen et al. (2024b), ACL 2024 Findings (ViHateT5 / VOZ-HSD) | Academic dataset license (upstream maintainers) | **Prohibited here** (0 raw texts) | ID-only `CrossPlatform` (`H6`) manifest (`300` random + `343` challenge rows), `text_sha256`, new pragmatic/polarity labels |
| 6 | **ViISA** | Luu and Thin (2025), INLG 2025 (`HuyGiaLuu/ViISA`) | Public academic repository terms | **Prohibited here** (0 raw texts; obtain upstream) | ID-only zero-shot `eval` manifest (`302` rows: `260` neg / `42` pos, `0` overlap vs. `v1/train+dev`) |
| 7 | **BESSTIE** | Srirag et al. (2025), ACL 2025 Findings (`unswnlporg/BESSTIE`) | **CC-BY-4.0** (publicly redistributable) | Indexed by ID & hash; fetch directly from HF | ID-only `train`/`dev`/`test` (`7,515`/`1,330`/`1,211`) manifests, `text_sha256`, sarcasm & sentiment labels |

## Commercial API and Teacher-Rationale Governance

- **Reference API Baselines (`gpt-4o-mini` 0-shot / 8-shot):** Evaluated solely as secondary
  in-domain reference baselines (Appendix Table 11) under commercial API terms that opt out of
  provider model training on API inputs. No prompts containing raw restricted texts are distributed
  in this package.
- **Withheld Teacher Rationales (`B3` / `Fork+Rat` auxiliary controls):** Free-text teacher
  rationales used in negative auxiliary-supervision controls (`B3`, `Fork+Rat`) are **strictly
  withheld** from redistribution both because they echo restricted upstream text spans and because
  they are not used by the proposed PragSplit method.
- **Zero-Text Compliance:** Every JSON/JSONL file in this archive contains zero raw comment strings
  and zero Vietnamese diacritic characters (verified automatically by `scripts/verify_manifests.py`).
