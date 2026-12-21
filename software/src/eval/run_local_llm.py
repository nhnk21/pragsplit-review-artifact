#!/usr/bin/env python3
"""Zero-API local open-weight LLM evaluator for ViPragSent, ViISA, and BESSTIE.

Strictly enforces the development anti-leakage firewall (`allow_test_eval=False` by default),
uses deterministic greedy decoding (`temperature=0.0, do_sample=False`), parses outputs
with transparent tiered JSON validation (`strict_json` / `extracted_json` / `regex_fallback`),
and scores Vietnamese ViPragSent predictions via `src.eval.metrics.compute_full_eval_report`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from ..constants import (
    EVAL_INDICES,
    POLARITY_LABELS,
    POLARITY_TO_IDX,
    PRAG_HEADS,
    assert_dev_safe_path,
)
from .metrics import compute_full_eval_report


def compute_file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_src_code_hash(src_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(src_dir.rglob("*.py")):
        rel = p.relative_to(src_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:12]

_VI_POLARITY_MAP: dict[str, str] = {
    "negative": "negative",
    "neg": "negative",
    "tiêu cực": "negative",
    "tieu cuc": "negative",
    "neutral": "neutral",
    "neu": "neutral",
    "trung tính": "neutral",
    "trung tinh": "neutral",
    "positive": "positive",
    "pos": "positive",
    "tích cực": "positive",
    "tich cuc": "positive",
}


def assert_llm_safe_input_path(path: str | Path, allow_test_eval: bool = False) -> Path:
    """Enforce development anti-leakage guard including sealed external benchmark files."""
    p = assert_dev_safe_path(path, allow_test_eval=allow_test_eval)
    if not allow_test_eval:
        name = p.name.lower()
        if name.startswith("sealed_") or "sealed_test" in name or "sealed_eval" in name:
            raise PermissionError(
                f"HELD-OUT GUARD VIOLATION: Refusing to access sealed benchmark path '{p}' "
                f"while allow_test_eval=False."
            )
    return p


def load_jsonl_safe(path: str | Path, allow_test_eval: bool = False) -> list[dict[str, Any]]:
    p = assert_llm_safe_input_path(path, allow_test_eval=allow_test_eval)
    rows: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def hydrate_exemplar_texts(
    prompt_cfg: dict[str, Any],
    source_jsonl: str | Path,
) -> dict[str, str]:
    """Hydrate ID-only few-shot exemplar texts from a locally reconstructed training JSONL."""
    needed = {
        str(ex["example_id"])
        for ex in prompt_cfg.get("eight_shot", {}).get("exemplars", [])
        if "example_id" in ex
    }
    found: dict[str, str] = {}
    with open(Path(source_jsonl), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            eid = str(row.get("example_id", ""))
            if eid in needed and row.get("text") is not None:
                found[eid] = str(row["text"])
                if len(found) == len(needed):
                    break
    missing = sorted(needed - set(found.keys()))
    if missing:
        raise KeyError(f"Missing few-shot exemplar IDs in {source_jsonl}: {missing}")
    return found


def build_chat_messages(
    prompt_cfg: dict[str, Any],
    mode: str,
    text: str,
    exemplar_texts: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages (system + optional few-shot turns + final user turn)."""
    if mode not in prompt_cfg:
        raise KeyError(f"Prompt mode '{mode}' not found in prompt config (available: {list(prompt_cfg.keys())})")
    spec = prompt_cfg[mode]
    messages: list[dict[str, str]] = [{"role": "system", "content": str(spec["system"])}]

    if mode == "eight_shot" and "exemplars" in spec:
        rubric = str(spec.get("rubric_prefix", "")).strip()
        user_tmpl = str(spec.get("user_template", "Bình luận: {text}"))
        for i, ex in enumerate(spec["exemplars"]):
            if "text" in ex and ex["text"] is not None:
                ex_text = str(ex["text"])
            elif exemplar_texts is not None and str(ex.get("example_id", "")) in exemplar_texts:
                ex_text = str(exemplar_texts[str(ex["example_id"])])
            else:
                raise ValueError(
                    f"Few-shot exemplar '{ex.get('example_id')}' has no inline text. "
                    "Pass --exemplar-source-jsonl pointing to your locally reconstructed v1/train.jsonl."
                )
            ex_user = user_tmpl.replace("{text}", ex_text)
            if i == 0 and rubric:
                ex_user = f"{rubric}\n\n{ex_user}"
            messages.append({"role": "user", "content": ex_user})
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(ex["output"], ensure_ascii=False),
                }
            )
        messages.append({"role": "user", "content": user_tmpl.replace("{text}", str(text))})
    else:
        user_tmpl = str(spec["user_template"])
        messages.append({"role": "user", "content": user_tmpl.replace("{text}", str(text))})
    return messages


def _parse_binary(val: Any, allow_relaxed: bool = False) -> int | None:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int) and val in (0, 1):
        return val
    if isinstance(val, float) and val in (0.0, 1.0):
        return int(val)
    if allow_relaxed and isinstance(val, str):
        s = val.strip().lower()
        if s in ("0", "false", "no", "không"):
            return 0
        if s in ("1", "true", "yes", "có"):
            return 1
    return None


def _parse_polarity(val: Any, allowed: Sequence[str], allow_relaxed: bool = False) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip().lower()
    if s in allowed:
        return s
    if allow_relaxed:
        mapped = _VI_POLARITY_MAP.get(s)
        if mapped in allowed:
            return mapped
    return None


def _validate_dict(
    obj: Any,
    task: str,
    allow_relaxed: bool = False,
) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    norm = {str(k).strip().lower(): v for k, v in obj.items()}
    out: dict[str, Any] = {}

    if task == "vi_pragmatic":
        for h in PRAG_HEADS:
            if h not in norm:
                return None
            bv = _parse_binary(norm[h], allow_relaxed=allow_relaxed)
            if bv is None:
                return None
            out[h] = bv
        pol_key = "polarity_intended" if "polarity_intended" in norm else ("polarity" if allow_relaxed and "polarity" in norm else None)
        if pol_key is None:
            return None
        pv = _parse_polarity(norm[pol_key], POLARITY_LABELS, allow_relaxed=allow_relaxed)
        if pv is None:
            return None
        out["polarity_intended"] = pv
        for extra in ("surface_polarity", "cue_evidence", "incongruity_check"):
            if extra in norm:
                out[extra] = norm[extra]
        return out

    if task == "viisa":
        pol_key = "polarity" if "polarity" in norm else ("polarity_intended" if allow_relaxed and "polarity_intended" in norm else None)
        if pol_key is None:
            return None
        pv = _parse_polarity(norm[pol_key], ("negative", "positive"), allow_relaxed=allow_relaxed)
        if pv is None:
            return None
        out["polarity"] = pv
        for extra in ("surface_reading", "intended_reasoning"):
            if extra in norm:
                out[extra] = norm[extra]
        return out

    if task == "besstie":
        if "sentiment" not in norm or "sarcasm" not in norm:
            return None
        sv = _parse_polarity(norm["sentiment"], ("negative", "positive"), allow_relaxed=allow_relaxed)
        bv = _parse_binary(norm["sarcasm"], allow_relaxed=allow_relaxed)
        if sv is None or bv is None:
            return None
        out["sentiment"] = sv
        out["sarcasm"] = bv
        for extra in ("surface_tone", "dialect_or_cue", "incongruity_check"):
            if extra in norm:
                out[extra] = norm[extra]
        return out

    raise ValueError(f"Unsupported task: {task}")


def _extract_balanced_json_candidates(text: str) -> list[str]:
    """Extract all balanced {...} substrings from text (outermost first, then reversed for last-object priority)."""
    cands: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "{":
            depth = 0
            in_str = False
            esc = False
            j = i
            while j < n:
                ch = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            cands.append(text[i : j + 1])
                            i = j
                            break
                j += 1
        i += 1
    return cands


def _regex_fallback_extract(raw: str, task: str) -> dict[str, Any] | None:
    """Recover fields via regex when model emitted valid key-value pairs with minor JSON syntax errors/truncation."""
    extracted: dict[str, Any] = {}

    def _find_bin(key: str) -> int | None:
        m = re.search(rf'["\']?{re.escape(key)}["\']?\s*[:=]\s*["\']?(0|1|true|false)["\']?', raw, flags=re.IGNORECASE)
        if not m:
            return None
        return _parse_binary(m.group(1), allow_relaxed=True)

    def _find_str(keys: Sequence[str], allowed: Sequence[str]) -> str | None:
        for key in keys:
            m = re.search(
                rf'["\']?{re.escape(key)}["\']?\s*[:=]\s*["\']([a-zA-ZÀ-ỹà-ỹ\s_-]+)["\']',
                raw,
                flags=re.IGNORECASE,
            )
            if m:
                pv = _parse_polarity(m.group(1), allowed, allow_relaxed=True)
                if pv is not None:
                    return pv
        return None

    if task == "vi_pragmatic":
        for h in PRAG_HEADS:
            bv = _find_bin(h)
            if bv is None:
                return None
            extracted[h] = bv
        pv = _find_str(("polarity_intended", "polarity"), POLARITY_LABELS)
        if pv is None:
            return None
        extracted["polarity_intended"] = pv
        return extracted

    if task == "viisa":
        pv = _find_str(("polarity", "polarity_intended"), ("negative", "positive"))
        if pv is None:
            return None
        extracted["polarity"] = pv
        return extracted

    if task == "besstie":
        sv = _find_str(("sentiment", "polarity"), ("negative", "positive"))
        bv = _find_bin("sarcasm")
        if sv is None or bv is None:
            return None
        extracted["sentiment"] = sv
        extracted["sarcasm"] = bv
        return extracted

    return None


def parse_llm_json_output(raw_text: str, task: str) -> tuple[dict[str, Any] | None, str]:
    """Parse LLM completion into validated prediction dict and parse tier.

    Returns:
        (parsed_dict_or_None, tier) where tier in:
        - "strict_json": raw output itself is valid JSON with exact required keys/types.
        - "extracted_json": valid JSON object extracted after stripping fences/preamble.
        - "regex_fallback": fields recovered via regex from slightly malformed/truncated JSON.
        - "failed": could not recover required fields.
    """
    stripped = raw_text.strip()

    # Tier 1: strict raw JSON
    try:
        obj = json.loads(stripped)
        valid = _validate_dict(obj, task=task, allow_relaxed=False)
        if valid is not None:
            return valid, "strict_json"
    except Exception:
        pass

    # Tier 2: fenced or embedded balanced JSON (prefer last complete object first)
    cleaned = re.sub(r"```(?:json)?\s*", "", stripped, flags=re.IGNORECASE).replace("```", "").strip()
    candidates = [cleaned] + list(reversed(_extract_balanced_json_candidates(cleaned)))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            # Handle trailing comma before closing brace
            try:
                fixed = re.sub(r",\s*}", "}", cand)
                obj = json.loads(fixed)
            except Exception:
                continue
        valid = _validate_dict(obj, task=task, allow_relaxed=True)
        if valid is not None:
            return valid, "extracted_json"

    # Tier 3: regex field fallback (handles truncated closing brace or minor unescaped quote in reasoning field)
    rec = _regex_fallback_extract(stripped, task=task)
    if rec is not None:
        return rec, "regex_fallback"

    return None, "failed"


def select_stratified_subset(
    records: Sequence[dict[str, Any]],
    max_samples: int,
    task: str,
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Deterministically select a stratified subset preserving rare pragmatic classes & non-neg evaluative rows."""
    if max_samples <= 0 or max_samples >= len(records):
        return list(records)

    rng = random.Random(seed)
    indexed = list(enumerate(records))

    def _stratum(rec: dict[str, Any]) -> str:
        if task == "vi_pragmatic":
            lbls = rec.get("labels", {})
            prag_sum = sum(int(lbls.get(h, 0)) for h in PRAG_HEADS)
            if prag_sum == 0:
                return f"lit_{lbls.get('polarity_intended', 'unk')}"
            if int(lbls.get("sarcasm", 0)) == 1:
                return "prag_sarcasm"
            if int(lbls.get("irony", 0)) == 1:
                return "prag_irony"
            eval_any = any(int(lbls.get(PRAG_HEADS[j], 0)) == 1 for j in EVAL_INDICES)
            if eval_any and lbls.get("polarity_intended") != "negative":
                return "prag_eval_nonneg"
            if int(lbls.get("idiom", 0)) == 1:
                return "prag_idiom"
            if int(lbls.get("code_switch", 0)) == 1:
                return "prag_code_switch"
            if int(lbls.get("mocking", 0)) == 1:
                return "prag_mocking"
            return "prag_implicit"
        if task == "besstie":
            lbls = rec.get("labels") or rec
            src = rec.get("source") or rec.get("domain", "unk")
            return f"{rec.get('variety', 'unk')}_{src}_{lbls.get('sarcasm', 0)}_{lbls.get('sentiment', 'unk')}"
        lbls = rec.get("labels") or rec
        return str(lbls.get("polarity_binary", lbls.get("label", lbls.get("polarity", "unk"))))

    buckets: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for item in indexed:
        buckets.setdefault(_stratum(item[1]), []).append(item)

    for b in buckets.values():
        rng.shuffle(b)

    total = len(records)
    chosen: list[tuple[int, dict[str, Any]]] = []
    # Proportional allocation with at least 1 per non-empty bucket
    remainders: list[tuple[float, str]] = []
    used_per_bucket: dict[str, int] = {}
    for k, items in sorted(buckets.items()):
        exact = max_samples * (len(items) / total)
        take = min(len(items), max(1, int(exact)))
        used_per_bucket[k] = take
        remainders.append((exact - int(exact), k))

    # Adjust to exact max_samples
    while sum(used_per_bucket.values()) > max_samples:
        largest = max((k for k, v in used_per_bucket.items() if v > 1), key=lambda k: used_per_bucket[k])
        used_per_bucket[largest] -= 1
    for _, k in sorted(remainders, reverse=True):
        if sum(used_per_bucket.values()) >= max_samples:
            break
        if used_per_bucket[k] < len(buckets[k]):
            used_per_bucket[k] += 1

    for k, take in used_per_bucket.items():
        chosen.extend(buckets[k][:take])
    chosen.sort(key=lambda x: x[0])
    return [r for _, r in chosen]


def score_predictions(
    records: Sequence[dict[str, Any]],
    parsed_outputs: Sequence[dict[str, Any] | None],
    parse_tiers: Sequence[str],
    task: str,
) -> dict[str, Any]:
    """Compute parseability diagnostics + task-appropriate metrics via canonical evaluators."""
    n = len(records)
    tier_counts = Counter(parse_tiers)
    n_strict = int(tier_counts["strict_json"])
    n_extracted = int(tier_counts["extracted_json"])
    n_regex = int(tier_counts["regex_fallback"])
    n_failed = int(tier_counts["failed"])
    parse_stats = {
        "n_items": n,
        "strict_json_count": n_strict,
        "extracted_json_count": n_extracted,
        "regex_fallback_count": n_regex,
        "failed_count": n_failed,
        "strict_json_rate": n_strict / n if n else 0.0,
        "valid_json_rate": (n_strict + n_extracted) / n if n else 0.0,
        "total_parse_rate": (n - n_failed) / n if n else 0.0,
    }

    if task == "vi_pragmatic":
        prag_probs = np.zeros((n, len(PRAG_HEADS)), dtype=np.float64)
        pol_probs = np.zeros((n, len(POLARITY_LABELS)), dtype=np.float64)
        for i, po in enumerate(parsed_outputs):
            if po is None:
                pol_probs[i, POLARITY_TO_IDX["neutral"]] = 1.0
                continue
            for j, h in enumerate(PRAG_HEADS):
                prag_probs[i, j] = float(po[h])
            pol_probs[i, POLARITY_TO_IDX[po["polarity_intended"]]] = 1.0
        eval_report = compute_full_eval_report(
            records=records,
            prag_probs=prag_probs,
            thresholds_dev=[0.5] * len(PRAG_HEADS),
            pol_probs=pol_probs,
        )
        return {"parse_stats": parse_stats, "eval_report": eval_report}

    if task == "viisa":
        def _gold_viisa(r: dict[str, Any]) -> int:
            lbls = r.get("labels") or r
            val = lbls.get("polarity_binary", lbls.get("polarity", lbls.get("label", "")))
            return 1 if str(val).strip().lower() in ("positive", "1") else 0

        y_true = np.asarray([_gold_viisa(r) for r in records], dtype=np.int64)
        y_pred = np.asarray([1 if (po and po["polarity"] == "positive") else 0 for po in parsed_outputs], dtype=np.int64)
        return {
            "parse_stats": parse_stats,
            "eval_report": {
                "n_rows": n,
                "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "positive_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "negative_f1": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
            },
        }

    if task == "besstie":
        def _gold_bes_sent(r: dict[str, Any]) -> int:
            lbls = r.get("labels") or r
            val = lbls.get("sentiment", lbls.get("polarity_intended", 0))
            if isinstance(val, (int, float)):
                return int(val)
            return 1 if str(val).strip().lower() in ("positive", "1") else 0

        def _gold_bes_sarc(r: dict[str, Any]) -> int:
            lbls = r.get("labels") or r
            return int(lbls.get("sarcasm", 0))

        y_sent = np.asarray([_gold_bes_sent(r) for r in records], dtype=np.int64)
        p_sent = np.asarray([1 if (po and po["sentiment"] == "positive") else 0 for po in parsed_outputs], dtype=np.int64)
        y_sarc = np.asarray([_gold_bes_sarc(r) for r in records], dtype=np.int64)
        p_sarc = np.asarray([int(po["sarcasm"]) if po else 0 for po in parsed_outputs], dtype=np.int64)
        sp, sr, sf, _ = precision_recall_fscore_support(y_sarc, p_sarc, labels=[0, 1], zero_division=0)
        return {
            "parse_stats": parse_stats,
            "eval_report": {
                "n_rows": n,
                "sentiment_macro_f1": float(f1_score(y_sent, p_sent, labels=[0, 1], average="macro", zero_division=0)),
                "sentiment_accuracy": float(accuracy_score(y_sent, p_sent)),
                "sarcasm_positive_f1": float(sf[1]),
                "sarcasm_precision": float(sp[1]),
                "sarcasm_recall": float(sr[1]),
                "sarcasm_macro_f1": float(f1_score(y_sarc, p_sarc, labels=[0, 1], average="macro", zero_division=0)),
            },
        }

    raise ValueError(f"Unsupported task: {task}")


def run_hf_local_generation(
    model_name_or_path: str,
    messages_list: Sequence[list[dict[str, str]]],
    *,
    max_new_tokens: int,
    quantization: str = "4bit",
    batch_size: int = 4,
    prefill_brace: bool = False,
    local_files_only: bool = True,
) -> list[str]:
    """Run deterministic greedy (`temperature=0.0, do_sample=False`) local HF LLM inference."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(
        model_name_or_path,
        local_files_only=local_files_only,
        use_fast=True,
    )
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "device_map": "auto",
    }
    if quantization == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif quantization == "8bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "bf16":
        load_kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unsupported quantization: {quantization}")

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    model.eval()

    rendered: list[str] = []
    for msgs in messages_list:
        prompt_str = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        if prefill_brace:
            prompt_str = prompt_str + "{"
        rendered.append(prompt_str)

    outputs: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(rendered), batch_size):
            batch_prompts = rendered[start : start + batch_size]
            enc = tok(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=3584,
            ).to(model.device)
            in_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for row_idx in range(gen.shape[0]):
                new_ids = gen[row_idx, in_len:]
                text = tok.decode(new_ids, skip_special_tokens=True)
                if prefill_brace:
                    text = "{" + text
                outputs.append(text)
    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Zero-API local open-weight LLM evaluator.")
    ap.add_argument("--model", type=str, required=True, help="Local path or cached HF model ID")
    ap.add_argument("--prompt-config", type=Path, required=True, help="JSON prompt spec under configs/llm_prompts/")
    ap.add_argument("--exemplar-source-jsonl", type=Path, default=None, help="Local reconstructed v1/train.jsonl to hydrate ID-only eight_shot exemplars")
    ap.add_argument("--modes", nargs="+", default=["zero_shot", "eight_shot", "pmp"])
    ap.add_argument("--task", type=str, default="vi_pragmatic", choices=["vi_pragmatic", "viisa", "besstie"])
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-samples", type=int, default=0, help="0 = full file; >0 = stratified subset")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--quantization", type=str, default="4bit", choices=["4bit", "8bit", "bf16"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--prefill-brace", action="store_true", default=False, help="Prefill assistant response with '{' for strict JSON")
    ap.add_argument("--allow-remote-download", action="store_true", default=False)
    ap.add_argument("--allow-test-eval", action="store_true", default=False, help="held-out ONLY: allow sealed test/H6 paths")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    all_records = load_jsonl_safe(args.input_jsonl, allow_test_eval=args.allow_test_eval)
    records = select_stratified_subset(all_records, args.max_samples, task=args.task, seed=args.seed)
    prompt_cfg = json.loads(args.prompt_config.read_text(encoding="utf-8"))
    exemplar_texts = (
        hydrate_exemplar_texts(prompt_cfg, args.exemplar_source_jsonl)
        if args.exemplar_source_jsonl is not None
        else None
    )

    repo_root = Path(__file__).resolve().parents[2]
    protocol_v1_sha = compute_file_sha256(repo_root / "README.md")
    protocol_v2_sha = compute_file_sha256(repo_root / "README.md")
    prompt_sha = compute_file_sha256(args.prompt_config)
    code_hash = compute_src_code_hash(repo_root / "src")

    # Load model once across all requested modes for speed!
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    local_only = not args.allow_remote_download
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs: dict[str, Any] = {"local_files_only": local_only, "device_map": "auto"}
    if args.quantization == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif args.quantization == "8bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()
    load_sec = time.time() - t_load
    print(f"[LLM] Loaded {args.model} ({args.quantization}) in {load_sec:.1f}s on {model.device}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_all: dict[str, Any] = {}

    for mode in args.modes:
        t0 = time.time()
        max_new = int(prompt_cfg.get("decoding", {}).get("max_new_tokens", {}).get(mode, 160))
        messages_list = [build_chat_messages(prompt_cfg, mode, str(r["text"])) for r in records]
        rendered: list[str] = []
        for msgs in messages_list:
            ps = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if args.prefill_brace:
                ps = ps + "{"
            rendered.append(ps)

        raw_outputs: list[str] = []
        with torch.inference_mode():
            for start in range(0, len(rendered), args.batch_size):
                batch_prompts = rendered[start : start + args.batch_size]
                enc = tok(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=3584,
                ).to(model.device)
                in_len = int(enc["input_ids"].shape[1])
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                for row_idx in range(gen.shape[0]):
                    text = tok.decode(gen[row_idx, in_len:], skip_special_tokens=True)
                    if args.prefill_brace:
                        text = "{" + text
                    raw_outputs.append(text)
                if (start + args.batch_size) % 20 == 0 or (start + args.batch_size) >= len(rendered):
                    print(
                        f"  [{mode}] {min(start + args.batch_size, len(rendered))}/{len(rendered)} "
                        f"({time.time()-t0:.1f}s)",
                        flush=True,
                    )

        elapsed = time.time() - t0
        parsed_outputs: list[dict[str, Any] | None] = []
        parse_tiers: list[str] = []
        pred_rows: list[dict[str, Any]] = []
        for rec, raw in zip(records, raw_outputs):
            po, tier = parse_llm_json_output(raw, task=args.task)
            parsed_outputs.append(po)
            parse_tiers.append(tier)
            pred_rows.append(
                {
                    "example_id": str(rec.get("example_id", "")),
                    "parse_tier": tier,
                    "parsed": po,
                    "raw_output": raw,
                }
            )

        scored = score_predictions(records, parsed_outputs, parse_tiers, task=args.task)
        mode_dir = args.output_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        (mode_dir / "metrics.json").write_text(json.dumps(scored, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with open(mode_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
            for row in pred_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        manifest = {
            "model": args.model,
            "task": args.task,
            "mode": mode,
            "quantization": args.quantization,
            "prefill_brace": bool(args.prefill_brace),
            "decoding": {"temperature": 0.0, "do_sample": False, "max_new_tokens": max_new},
            "input_jsonl": str(args.input_jsonl),
            "n_items": len(records),
            "max_samples": int(args.max_samples),
            "seed": int(args.seed),
            "allow_test_eval": bool(args.allow_test_eval),
            "test_read": bool(args.allow_test_eval),
            "h6_read": bool(args.allow_test_eval and "h6" in str(args.input_jsonl).lower()),
            "code_hash": code_hash,
            "prompt_config_sha256": prompt_sha,
            "manifest_sha256": protocol_v1_sha,
            "manifest_v1_sha256": protocol_v1_sha,
            "manifest_v2_sha256": protocol_v2_sha,
            "parse_stats": scored["parse_stats"],
            "elapsed_seconds": round(elapsed, 2),
            "sec_per_item": round(elapsed / max(1, len(records)), 3),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        }
        (mode_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ps_stat = scored["parse_stats"]
        print(
            f"[DONE {mode}] strict={ps_stat['strict_json_rate']*100:.1f}% "
            f"valid_json={ps_stat['valid_json_rate']*100:.1f}% "
            f"total_parse={ps_stat['total_parse_rate']*100:.1f}% "
            f"({elapsed:.1f}s)",
            flush=True,
        )
        summary_all[mode] = {"parse_stats": ps_stat, "elapsed_seconds": round(elapsed, 2)}

    (args.output_dir / "summary.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
