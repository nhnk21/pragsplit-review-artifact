"""Reconstruct local JSONL splits by joining upstream corpora onto ID-only PragSplit manifests.

Expected Upstream Formats:
    Place upstream dataset exports (JSONL, CSV, TSV, or Parquet) anywhere under `--upstream-dir`.
    Parquet ingestion uses `pyarrow` (preferred) or `pandas` if installed.
    The indexer scans text columns (`text`, `comment`, `sentence`, `Sentence`, `Comment`,
    `free_text`, `content`) and ID columns (`example_id`, `source_record_id`, `id`, `index`).

Privacy-Token Normalization Before SHA-256 Matching:
    Upstream social-media comments in the manifest were privacy-scrubbed before computing
    UTF-8 `text_sha256` digests: usernames/handles (`@handle`) map to `[USER]`, phone numbers
    map to `[PHONE]`, URLs map to `[URL]`, and Unicode NFKC whitespace normalization is applied.
    The indexer stores BOTH exact raw UTF-8 digests and privacy-normalized digests so matches
    succeed regardless of whether upstream files are pre-scrubbed or raw.

Optional PhoBERT Word Segmentation:
    Pass `--phobert-segment` (requires `pyvi`) to attach `text_phobert` word-segmented fields
    matching `PhoBERT-base-v2` training/evaluation in `PragSplit_Software.zip`.

Output Directory Layout (aligned with `PragSplit_Software.zip` defaults):
    <out-dir>/data_dev/p1_v1_dev/{train.jsonl, dev.jsonl, v1_train_full.jsonl}
    <out-dir>/data_heldout/tier1_h4_test/{vigo_to_vsmec, vsmec_to_vigo}/{train, val, test}.jsonl
    <out-dir>/data_heldout/tier2_h6/{h6_random_600.jsonl, h6_challenge_400.jsonl}
    <out-dir>/data_heldout/tier4_v1_test/{v1_test_full.jsonl, v1_test_clean.jsonl}
    (plus `<out-dir>/data_external/...` when `--include-external` is set)

Usage:
    python scripts/reconstruct_splits.py \
        --upstream-dir ./upstream \
        --manifests-dir ./manifests \
        --out-dir ./reconstructed_data \
        [--phobert-segment] [--include-external]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

TEXT_COLUMNS = ("text", "comment", "sentence", "Sentence", "Comment", "free_text", "content")
ID_COLUMNS = ("example_id", "source_record_id", "id", "index")

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_USER_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_\.]+")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)\d{8,10}(?!\d)")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_privacy_tokens(text: str) -> str:
    """Apply NFKC + standard [URL]/[USER]/[PHONE] privacy-token normalization."""
    s = unicodedata.normalize("NFKC", text)
    s = _URL_RE.sub("[URL]", s)
    s = _USER_RE.sub("[USER]", s)
    s = _PHONE_RE.sub("[PHONE]", s)
    return re.sub(r"\s+", " ", s).strip()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _get_phobert_segmenter(enabled: bool, backend: str = "pyvi", vncorenlp_dir: Path | None = None):
    if not enabled:
        return None
    if backend == "vncorenlp":
        try:
            import py_vncorenlp  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "--segmenter vncorenlp requires `py_vncorenlp` (and a local VnCoreNLP model directory)."
            ) from exc
        kwargs: dict[str, Any] = {"annotators": ["wseg"]}
        if vncorenlp_dir is not None:
            kwargs["save_dir"] = str(vncorenlp_dir)
        rdr = py_vncorenlp.VnCoreNLP(**kwargs)
        return lambda s: " ".join(rdr.word_segment(s))
    try:
        from pyvi import ViTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "--phobert-segment --segmenter pyvi requires `pyvi` (install via `pip install pyvi`)."
        ) from exc
    return ViTokenizer.tokenize


def _reproject_char_spans(raw_text: str, seg_text: str, spans: list[list[int]]) -> list[list[int]]:
    """Project raw character [start, end) offsets onto word-segmented `seg_text` (e.g., pyvi/vncorenlp).

    Aligns non-whitespace characters between `raw_text` and `seg_text` (skipping inserted `_`
    word-joiners in `seg_text`) so `cue_spans_phobert_char` always matches the active segmenter.
    """
    if not spans:
        return []
    raw_to_seg: list[int] = [-1] * len(raw_text)
    j = 0
    n_seg = len(seg_text)
    for i, ch in enumerate(raw_text):
        if ch.isspace():
            continue
        while j < n_seg and (seg_text[j].isspace() or (seg_text[j] == "_" and ch != "_")):
            j += 1
        if j < n_seg and seg_text[j] == ch:
            raw_to_seg[i] = j
            j += 1
        else:
            # Lookahead fallback if segmenter normalized punctuation spacing
            found = seg_text.find(ch, j, min(n_seg, j + 16))
            if found >= 0:
                raw_to_seg[i] = found
                j = found + 1
    out_spans: list[list[int]] = []
    for a, b in spans:
        a_i = max(0, int(a))
        b_i = min(len(raw_text), int(b))
        mapped = [raw_to_seg[idx] for idx in range(a_i, b_i) if raw_to_seg[idx] >= 0]
        if mapped:
            out_spans.append([int(min(mapped)), int(max(mapped)) + 1])
    return out_spans


def _iter_upstream_rows(upstream_dir: Path):
    for p in sorted(upstream_dir.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf == ".jsonl":
            for row in load_jsonl(p):
                yield row
        elif suf in (".csv", ".tsv"):
            delim = "\t" if suf == ".tsv" else ","
            with open(p, "r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f, delimiter=delim):
                    yield dict(row)
        elif suf == ".parquet":
            rows_pq = None
            try:
                import pyarrow.parquet as pq  # type: ignore
                rows_pq = pq.read_table(p).to_pylist()
            except ImportError:
                try:
                    import pandas as pd  # type: ignore
                    rows_pq = pd.read_parquet(p).to_dict(orient="records")
                except ImportError as exc:
                    raise RuntimeError(
                        f"Found Parquet file {p.name} but neither `pyarrow` nor `pandas` is installed. "
                        "Install `pyarrow` (or convert to JSONL/CSV)."
                    ) from exc
            for row in rows_pq or []:
                yield dict(row)


def index_upstream_texts(upstream_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Index upstream JSONL/CSV/TSV files by `(id -> text)` and `(text_sha256 -> text)`."""
    by_id: dict[str, str] = {}
    by_hash: dict[str, str] = {}
    for row in _iter_upstream_rows(upstream_dir):
        txt = None
        for tk in TEXT_COLUMNS:
            val = row.get(tk)
            if isinstance(val, str) and val.strip():
                txt = val
                break
        if txt is None:
            continue
        by_hash.setdefault(sha256_text(txt), txt)
        norm_txt = normalize_privacy_tokens(txt)
        by_hash.setdefault(sha256_text(norm_txt), norm_txt)
        for id_key in ID_COLUMNS:
            val = row.get(id_key)
            if val is not None and str(val).strip():
                by_id.setdefault(str(val).strip(), txt)
    return by_id, by_hash


def _lookup_text(
    rec: dict[str, Any],
    by_id: dict[str, str],
    by_hash: dict[str, str],
    strict_hash: bool,
) -> str | None:
    expected = rec.get("text_sha256")
    txt = (
        (by_hash.get(expected) if expected else None)
        or by_id.get(str(rec.get("example_id") or ""))
        or by_id.get(str(rec.get("source_record_id") or ""))
    )
    if txt is None:
        return None
    if strict_hash and expected:
        if sha256_text(txt) != expected:
            norm = normalize_privacy_tokens(txt)
            if sha256_text(norm) == expected:
                txt = norm
            else:
                raise ValueError(f"SHA-256 mismatch on {rec.get('example_id')}")
    return txt


def _attach_text_fields(rec: dict[str, Any], txt: str, segmenter) -> dict[str, Any]:
    out = dict(rec)
    out["text"] = txt
    if "train_supervision_offsets" in out and "train_only" not in out:
        out["train_only"] = dict(out["train_supervision_offsets"])
    if segmenter is not None:
        seg_txt = segmenter(txt)
        out["text_phobert"] = seg_txt
        to = out.get("train_only")
        if isinstance(to, dict) and isinstance(to.get("cue_spans_char"), list):
            to = dict(to)
            to["cue_spans_phobert_char"] = _reproject_char_spans(txt, seg_txt, to["cue_spans_char"])
            out["train_only"] = to
    return out


def reconstruct_v1_and_h4(
    manifests_dir: Path,
    by_id: dict[str, str],
    by_hash: dict[str, str],
    out_dir: Path,
    strict_hash: bool = True,
    segmenter=None,
) -> dict[str, Any]:
    rows = load_jsonl(manifests_dir / "v1_splits.jsonl")
    splits: dict[str, list[dict[str, Any]]] = {
        "data_dev/p1_v1_dev/v1_train_full.jsonl": [],
        "data_dev/p1_v1_dev/train.jsonl": [],
        "data_dev/p1_v1_dev/dev.jsonl": [],
        "data_heldout/tier4_v1_test/v1_test_full.jsonl": [],
        "data_heldout/tier4_v1_test/v1_test_clean.jsonl": [],
    }
    hydrated_by_id: dict[str, dict[str, Any]] = {}
    missing = 0
    for rec in rows:
        txt = _lookup_text(rec, by_id, by_hash, strict_hash=strict_hash)
        if txt is None:
            missing += 1
            continue
        out_rec = _attach_text_fields(rec, txt, segmenter)
        hydrated_by_id[str(rec["example_id"])] = out_rec
        sp = rec["split"]
        if sp == "train":
            splits["data_dev/p1_v1_dev/v1_train_full.jsonl"].append(out_rec)
            if rec.get("in_dev_deduped_train"):
                splits["data_dev/p1_v1_dev/train.jsonl"].append(out_rec)
        elif sp == "dev":
            splits["data_dev/p1_v1_dev/dev.jsonl"].append(out_rec)
        elif sp == "test":
            splits["data_heldout/tier4_v1_test/v1_test_full.jsonl"].append(out_rec)
            if rec.get("in_v1_test_clean"):
                splits["data_heldout/tier4_v1_test/v1_test_clean.jsonl"].append(out_rec)

    for rel, srows in splits.items():
        if srows:
            write_jsonl(out_dir / rel, srows)

    # Reconstruct bidirectional H4 cross-source splits using hydrated v1 records
    h4_stats: dict[str, dict[str, int]] = {}
    h4_path = manifests_dir / "h4_bidirectional_splits.json"
    if h4_path.is_file():
        h4 = json.loads(h4_path.read_text(encoding="utf-8"))
        for direction in ("vigo_to_vsmec", "vsmec_to_vigo"):
            d_stats: dict[str, int] = {}
            for sp_name, id_key in (("train", "train_ids"), ("val", "val_ids"), ("test", "test_ids")):
                ids = h4[direction][id_key]
                matched = [hydrated_by_id[eid] for eid in ids if eid in hydrated_by_id]
                if matched:
                    write_jsonl(
                        out_dir / "data_heldout/tier1_h4_test" / direction / f"{sp_name}.jsonl",
                        matched,
                    )
                d_stats[f"{sp_name}_matched"] = len(matched)
                d_stats[f"{sp_name}_expected"] = len(ids)
            h4_stats[direction] = d_stats

    # Also emit evaluation-only v1_test_human_cues.json if v1_test_eval_cue_offsets.json is present
    cue_off_path = manifests_dir / "v1_test_eval_cue_offsets.json"
    cued_matched = 0
    if cue_off_path.is_file():
        cue_doc = json.loads(cue_off_path.read_text(encoding="utf-8"))
        cues_out: dict[str, Any] = {}
        for eid, off in (cue_doc.get("items") or {}).items():
            if eid in hydrated_by_id:
                rec = hydrated_by_id[eid]
                spans_raw = off.get("cue_spans_char", [])
                if segmenter is not None and "text_phobert" in rec:
                    spans_pho = _reproject_char_spans(rec["text"], rec["text_phobert"], spans_raw)
                else:
                    spans_pho = off.get("cue_spans_phobert_char", [])
                cues_out[eid] = {
                    "text": rec["text"],
                    "text_phobert": rec.get("text_phobert", rec["text"]),
                    "cue_spans_char": spans_raw,
                    "cue_spans_phobert_char": spans_pho,
                    "cue_source": off.get("cue_source"),
                }
        if cues_out:
            cued_matched = len(cues_out)
            out_cue_file = out_dir / "data_heldout/tier4_v1_test/v1_test_human_cues.json"
            out_cue_file.parent.mkdir(parents=True, exist_ok=True)
            out_cue_file.write_text(json.dumps(cues_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "v1": {
            "matched": len(rows) - missing,
            "expected": len(rows),
            "missing": missing,
            "v1_test_human_cues_matched": cued_matched,
            "v1_test_human_cues_expected": len(json.loads(cue_off_path.read_text(encoding="utf-8")).get("items") or {}) if cue_off_path.is_file() else 0,
        },
        "h4": h4_stats,
    }


def reconstruct_h6(
    manifests_dir: Path,
    by_id: dict[str, str],
    by_hash: dict[str, str],
    out_dir: Path,
    strict_hash: bool = True,
    segmenter=None,
) -> dict[str, int]:
    rows = load_jsonl(manifests_dir / "h6_splits.jsonl")
    splits: dict[str, list[dict[str, Any]]] = {
        "data_heldout/tier2_h6/h6_random_600.jsonl": [],
        "data_heldout/tier2_h6/h6_challenge_400.jsonl": [],
    }
    missing = 0
    for rec in rows:
        txt = _lookup_text(rec, by_id, by_hash, strict_hash=strict_hash)
        if txt is None:
            missing += 1
            continue
        out_rec = _attach_text_fields(rec, txt, segmenter)
        splits[f"data_heldout/tier2_h6/{rec['subset']}.jsonl"].append(out_rec)

    for rel, srows in splits.items():
        if srows:
            write_jsonl(out_dir / rel, srows)
    return {"matched": len(rows) - missing, "expected": len(rows), "missing": missing}


def reconstruct_external(
    manifests_dir: Path,
    by_id: dict[str, str],
    by_hash: dict[str, str],
    out_dir: Path,
    strict_hash: bool = True,
    segmenter=None,
) -> dict[str, dict[str, int]]:
    ext = json.loads((manifests_dir / "external_splits.json").read_text(encoding="utf-8"))
    summary: dict[str, dict[str, int]] = {}

    def _emit_records(records: list[dict[str, Any]], out_rel: str, seg) -> dict[str, int]:
        matched = []
        for rec in records:
            txt = _lookup_text(rec, by_id, by_hash, strict_hash=strict_hash)
            if txt is not None:
                matched.append(_attach_text_fields(rec, txt, seg))
        if matched:
            write_jsonl(out_dir / out_rel, matched)
        return {"matched": len(matched), "expected": len(records)}

    summary["besstie_train"] = _emit_records(ext["besstie"]["train_records"], "data_external/besstie/train.jsonl", None)
    summary["besstie_dev"] = _emit_records(ext["besstie"]["dev_records"], "data_external/besstie/dev.jsonl", None)
    summary["besstie_test"] = _emit_records(ext["besstie"]["test_records"], "data_external/besstie/sealed_test.jsonl", None)
    summary["viisa_eval"] = _emit_records(ext["viisa"]["eval_records"], "data_external/viisa/sealed_eval.jsonl", segmenter)
    summary["uit_vsfc"] = _emit_records(ext["uit_vsfc"]["clean_test_records"], "data_external/uit_vsfc/sealed_test_clean_vs_v1.jsonl", segmenter)
    summary["uit_vsmec"] = _emit_records(ext["uit_vsmec"]["clean_test_records"], "data_external/uit_vsmec/sealed_test_clean_vs_v1.jsonl", segmenter)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Reconstruct PragSplit datasets from ID-only manifests.")
    ap.add_argument("--upstream-dir", type=Path, required=True)
    ap.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phobert-segment", action="store_true", default=False, help="Add text_phobert field and re-project cue_spans_phobert_char.")
    ap.add_argument("--segmenter", choices=["pyvi", "vncorenlp"], default="pyvi", help="Word segmenter for --phobert-segment.")
    ap.add_argument("--vncorenlp-dir", type=Path, default=None, help="Optional local VnCoreNLP model directory passed as save_dir when --segmenter vncorenlp.")
    ap.add_argument("--include-external", action="store_true", default=False, help="Also reconstruct external splits.")
    ap.add_argument("--no-strict-hash", action="store_true", default=False)
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        default=False,
        help="Allow incomplete/partial matches (exit 0 with missing rows; use only for subsets or smoke tests).",
    )
    args = ap.parse_args()

    segmenter = _get_phobert_segmenter(args.phobert_segment, backend=args.segmenter, vncorenlp_dir=args.vncorenlp_dir)
    by_id, by_hash = index_upstream_texts(args.upstream_dir)
    stats = reconstruct_v1_and_h4(
        args.manifests_dir, by_id, by_hash, args.out_dir, strict_hash=not args.no_strict_hash, segmenter=segmenter
    )
    stats["h6"] = reconstruct_h6(
        args.manifests_dir, by_id, by_hash, args.out_dir, strict_hash=not args.no_strict_hash, segmenter=segmenter
    )
    if args.include_external:
        stats["external"] = reconstruct_external(
            args.manifests_dir, by_id, by_hash, args.out_dir, strict_hash=not args.no_strict_hash, segmenter=segmenter
        )
    print(json.dumps(stats, indent=2))

    if not args.allow_partial:
        shortfalls: list[str] = []
        v1_s = stats["v1"]
        if v1_s["matched"] < v1_s["expected"]:
            shortfalls.append(f"v1: {v1_s['matched']}/{v1_s['expected']}")
        if v1_s["v1_test_human_cues_matched"] < v1_s["v1_test_human_cues_expected"]:
            shortfalls.append(f"v1_test_human_cues: {v1_s['v1_test_human_cues_matched']}/{v1_s['v1_test_human_cues_expected']}")
        for dname, dstats in stats.get("h4", {}).items():
            for sp_n in ("train", "val", "test"):
                m_c, e_c = dstats.get(f"{sp_n}_matched", 0), dstats.get(f"{sp_n}_expected", 0)
                if m_c < e_c:
                    shortfalls.append(f"h4.{dname}.{sp_n}: {m_c}/{e_c}")
        h6_s = stats["h6"]
        if h6_s["matched"] < h6_s["expected"]:
            shortfalls.append(f"h6: {h6_s['matched']}/{h6_s['expected']}")
        for ename, estats in stats.get("external", {}).items():
            if estats["matched"] < estats["expected"]:
                shortfalls.append(f"external.{ename}: {estats['matched']}/{estats['expected']}")
        if shortfalls:
            import sys as _sys
            print(
                "ERROR: Incomplete upstream reconstruction (matched/expected): "
                + ", ".join(shortfalls)
                + ". Provide all upstream corpora or pass --allow-partial for partial subsets.",
                file=_sys.stderr,
            )
            _sys.exit(1)


if __name__ == "__main__":
    main()
