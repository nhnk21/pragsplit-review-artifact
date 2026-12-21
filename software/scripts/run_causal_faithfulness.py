#!/usr/bin/env python3
"""Causal Faithfulness Intervention, Erasure (Comp/Suff), B2/P5 Attention Baselines, and Efficiency Benchmark.

Evaluates trained PhoBERT-base-v2 checkpoints (B2, P5_V2, P6_V2 across S=3 seeds [17,29,43])
on v1/test (n=2,106; cued subset n~482 interior-cued rows):
  1. Exact parameter counts (B2, P4_CAP, P5_V2, P6_V2) and bf16 inference throughput (rows/sec).
  2. c_eval representation intervention on P6_V2 (intact vs zeroed vs cross-example permuted).
  3. Token erasure Comprehensiveness (higher=better) & Sufficiency (lower=better) at top-20% and top-3
     content tokens: M2 cue_attn vs Random vs B2 CLS-Attention vs B2 Input-Gradient.
  4. Exact PhoBERT BPE human-span plausibility baseline: B2 CLS-Attention & P5_V2 eval_attn_pool
     vs P6_V2 M2 cue_attn vs Uniform baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import EVAL_INDICES, POLARITY_TO_IDX, PRAG_HEADS

LEX_INDICES = tuple(i for i in range(len(PRAG_HEADS)) if i not in EVAL_INDICES)
FAITHFULNESS_STRATA = ("all_cued", "eval4_positive", "lex2_only", "literal", "union_AB_consensus")
from src.models.baselines import build_condition_config
from src.models.calibration import apply_binary_platt, apply_multiclass_temperature, sigmoid_np, softmax_np
from src.models.pragsplit import PragSplitConfig, PragSplitModel
from src.train.dataset import tokenize_with_cue_mask


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_trained_model(run_dir: Path, device: torch.device) -> tuple[PragSplitModel, dict[str, Any], dict[str, Any]]:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    cal = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))
    cfg = PragSplitConfig(**manifest["model_config"])
    model = PragSplitModel(cfg)
    state = torch.load(run_dir / "best_model.pt", map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    _ensure_eager_attention(model)
    return model, manifest, cal


def _prepare_tokenized(
    records: list[dict[str, Any]],
    tokenizer: Any,
    cue_cache: dict[str, dict[str, Any]] | None = None,
    max_length: int = 192,
    use_phobert_segmented: bool = True,
) -> list[dict[str, Any]]:
    items = []
    cue_cache = cue_cache or {}
    for rec in records:
        eid = str(rec["example_id"])
        ci = cue_cache.get(eid)
        if ci is not None:
            if use_phobert_segmented:
                text = ci.get("text_phobert") or rec.get("text_phobert") or rec["text"]
                raw_spans = ci.get("cue_spans_phobert_char") or ci.get("cue_spans_char") or []
            else:
                text = ci.get("text") or rec["text"]
                raw_spans = ci.get("cue_spans_char") or []
        else:
            text = (rec.get("text_phobert") or rec["text"]) if use_phobert_segmented else rec["text"]
            sup = rec.get("train_only") or rec
            raw_spans = (
                (sup.get("cue_spans_phobert") or sup.get("cue_spans") or rec.get("cue_spans") or [])
                if use_phobert_segmented
                else (sup.get("cue_spans") or rec.get("cue_spans") or [])
            )
        has_flag = len(raw_spans) > 0
        ids, mask, cue_tok, valid_tok, has_span = tokenize_with_cue_mask(
            tokenizer, text, raw_spans, has_flag, max_length=max_length
        )
        y_prag = [int(rec["labels"][h]) for h in PRAG_HEADS]
        y_pol = POLARITY_TO_IDX.get(str(rec["labels"].get("polarity_intended", "")).lower(), -1)
        has_int = bool(has_span and 0 < sum(cue_tok) < sum(valid_tok))
        cue_source = str((ci or {}).get("cue_source") or "")
        has_eval = sum(y_prag[j] for j in EVAL_INDICES) >= 1
        has_lex = sum(y_prag[j] for j in LEX_INDICES) >= 1
        items.append(
            {
                "example_id": eid,
                "input_ids": ids,
                "attention_mask": mask,
                "cue_tok": cue_tok,
                "valid_tok": valid_tok,
                "has_interior_cue": has_int,
                "cue_source": cue_source,
                "stratum_flags": {
                    "all_cued": has_int,
                    "eval4_positive": bool(has_int and has_eval),
                    "lex2_only": bool(has_int and (not has_eval) and has_lex),
                    "literal": bool(has_int and (not has_eval) and (not has_lex)),
                    "union_AB_consensus": bool(has_int and cue_source == "union_AB"),
                },
                "y_prag": y_prag,
                "y_pol": y_pol,
            }
        )
    return items


def _collate(batch_items: list[dict[str, Any]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch_items)
    ids = torch.full((len(batch_items), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch_items), max_len), dtype=torch.long)
    for i, x in enumerate(batch_items):
        L = len(x["input_ids"])
        ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
        mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
    return ids.to(device), mask.to(device)


@torch.no_grad()
def _run_c_eval_intervention(
    model: PragSplitModel,
    cal: dict[str, Any],
    items: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    y_prag = np.asarray([x["y_prag"] for x in items], dtype=np.int64)
    y_pol = np.asarray([x["y_pol"] for x in items], dtype=np.int64)
    cued_mask = np.asarray([x["has_interior_cue"] for x in items], dtype=bool)
    prag_any = y_prag.sum(axis=1) >= 1
    eval_nonneg = (y_prag[:, EVAL_INDICES].sum(axis=1) >= 1) & (y_pol != 0)

    thr_raw = cal["dev_thresholds_fine_0_01"]
    thrs = np.asarray([float(thr_raw[h]) for h in PRAG_HEADS] if isinstance(thr_raw, dict) else [float(t) for t in thr_raw])
    platt = cal.get("prag_platt_params") if cal.get("use_platt_calibration", False) else None
    pol_temp = float(cal.get("polarity_temperature", 1.0)) if cal.get("use_platt_calibration", False) else 1.0

    results: dict[str, dict[str, Any]] = {}
    base_preds = None
    for mode in ("normal", "zero", "permute"):
        prag_logits_all, pol_logits_all = [], []
        for s in range(0, len(items), batch_size):
            b_items = items[s : s + batch_size]
            ids, mask = _collate(b_items, pad_id, device)
            perm = torch.roll(torch.arange(len(b_items), device=device), shifts=1) if mode == "permute" else None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(input_ids=ids, attention_mask=mask, c_eval_mode=mode, c_eval_perm=perm)
            prag_logits_all.append(out["prag_logits"].float().cpu().numpy())
            pol_logits_all.append(out["polarity_logits"].float().cpu().numpy())

        zl = np.concatenate(prag_logits_all, axis=0)
        zp = np.concatenate(pol_logits_all, axis=0)
        p_raw = sigmoid_np(zl)
        p_cal = apply_binary_platt(zl, platt) if platt else p_raw
        pol_p = apply_multiclass_temperature(zp, pol_temp)
        pol_hat = np.argmax(pol_p, axis=-1)
        prag_hat = (p_cal >= thrs[None, :]).astype(np.int64)

        eval4_pr = float(np.mean([average_precision_score(y_prag[:, j], p_raw[:, j]) for j in EVAL_INDICES])) * 100.0
        mean_pr = float(np.mean([average_precision_score(y_prag[:, j], p_raw[:, j]) for j in range(6)])) * 100.0
        pol_all = float(f1_score(y_pol, pol_hat, labels=[0, 1, 2], average="macro", zero_division=0)) * 100.0
        pol_p1 = float(f1_score(y_pol[prag_any], pol_hat[prag_any], labels=[0, 1, 2], average="macro", zero_division=0)) * 100.0
        pol_en2 = float(f1_score(y_pol[eval_nonneg], pol_hat[eval_nonneg], labels=[1, 2], average="macro", zero_division=0)) * 100.0

        # Cued subset metrics
        eval4_pr_cued = float(np.mean([average_precision_score(y_prag[cued_mask, j], p_raw[cued_mask, j]) for j in EVAL_INDICES])) * 100.0
        pol_cued = float(f1_score(y_pol[cued_mask], pol_hat[cued_mask], labels=[0, 1, 2], average="macro", zero_division=0)) * 100.0

        rec = {
            "mean_pr_auc": round(mean_pr, 3),
            "eval4_pr_auc": round(eval4_pr, 3),
            "pol_all_f1": round(pol_all, 3),
            "pol_prag_ge1_f1": round(pol_p1, 3),
            "pol_eval_nonneg_2cls_f1": round(pol_en2, 3),
            "cued_eval4_pr_auc": round(eval4_pr_cued, 3),
            "cued_pol_f1": round(pol_cued, 3),
        }
        if base_preds is None:
            base_preds = (prag_hat, pol_hat)
            rec["eval4_flip_rate_all"] = 0.0
            rec["pol_flip_rate_all"] = 0.0
            rec["eval4_flip_rate_cued"] = 0.0
            rec["pol_flip_rate_cued"] = 0.0
        else:
            b_prag, b_pol = base_preds
            ev_flip = np.any(prag_hat[:, EVAL_INDICES] != b_prag[:, EVAL_INDICES], axis=1)
            pl_flip = pol_hat != b_pol
            rec["eval4_flip_rate_all"] = round(float(np.mean(ev_flip)) * 100.0, 2)
            rec["pol_flip_rate_all"] = round(float(np.mean(pl_flip)) * 100.0, 2)
            rec["eval4_flip_rate_cued"] = round(float(np.mean(ev_flip[cued_mask])) * 100.0, 2)
            rec["pol_flip_rate_cued"] = round(float(np.mean(pl_flip[cued_mask])) * 100.0, 2)
        results[mode] = rec
    return results


def _score_span_plausibility(
    items: list[dict[str, Any]],
    scores_per_item: list[np.ndarray],
    stratum_key: str | None = None,
) -> dict[str, Any]:
    masses, unifs, enrich, hit1, hit3, aurocs = [], [], [], [], [], []
    for item, raw_sc in zip(items, scores_per_item):
        if stratum_key is not None:
            if not bool((item.get("stratum_flags") or {}).get(stratum_key, False)):
                continue
        elif not item["has_interior_cue"]:
            continue
        valid = np.asarray(item["valid_tok"], dtype=bool)
        cue = np.asarray(item["cue_tok"], dtype=bool)
        L = min(len(valid), len(raw_sc))
        valid = valid[:L]
        cue = cue[:L]
        sc = np.asarray(raw_sc[:L], dtype=np.float64)
        sc_v = sc[valid]
        cue_v = cue[valid].astype(np.int64)
        if cue_v.sum() == 0 or cue_v.sum() == len(cue_v):
            continue
        sc_v = np.maximum(sc_v, 0.0)
        tot = float(sc_v.sum())
        w = sc_v / tot if tot > 1e-12 else np.full_like(sc_v, 1.0 / len(sc_v))
        m = float(w[cue_v == 1].sum())
        u = float(cue_v.mean())
        masses.append(m)
        unifs.append(u)
        enrich.append(m / max(u, 1e-9))
        order = np.argsort(-w)
        hit1.append(float(cue_v[order[0]] == 1))
        hit3.append(float(np.any(cue_v[order[: min(3, len(order))]] == 1)))
        aurocs.append(float(roc_auc_score(cue_v, w)))

    if not masses:
        return {
            "n_cued": 0,
            "mass_in_cue_pct": 0.0,
            "uniform_pct": 0.0,
            "enrichment_ratio": 0.0,
            "hit_at_1_pct": 0.0,
            "hit_at_3_pct": 0.0,
            "token_auroc_pct": 0.0,
            "wilcoxon_p": 1.0,
        }
    diffs = np.asarray(masses) - np.asarray(unifs)
    if np.all(diffs == 0):
        p_val = 1.0
    else:
        _, p_val = wilcoxon(diffs, alternative="greater")
    return {
        "n_cued": len(masses),
        "mass_in_cue_pct": round(float(np.mean(masses)) * 100.0, 2),
        "uniform_pct": round(float(np.mean(unifs)) * 100.0, 2),
        "enrichment_ratio": round(float(np.mean(enrich)), 3),
        "hit_at_1_pct": round(float(np.mean(hit1)) * 100.0, 2),
        "hit_at_3_pct": round(float(np.mean(hit3)) * 100.0, 2),
        "token_auroc_pct": round(float(np.mean(aurocs)) * 100.0, 2),
        "wilcoxon_p": float(p_val),
    }


def _ensure_eager_attention(model: PragSplitModel) -> None:
    """Switch RoBERTa/XLM-R backbone and forked eval layers to eager attention when supported."""
    if getattr(model, "is_deberta_v2", False):
        return
    if hasattr(model.backbone, "set_attn_implementation"):
        try:
            model.backbone.set_attn_implementation("eager")
        except Exception:
            pass
    if getattr(model.backbone, "config", None) is not None:
        try:
            model.backbone.config._attn_implementation = "eager"
        except Exception:
            pass
    layer_lists = []
    enc = getattr(model.backbone, "encoder", None)
    if enc is not None and hasattr(enc, "layer"):
        layer_lists.append(enc.layer)
    if getattr(model, "eval_layers", None) is not None:
        layer_lists.append(model.eval_layers)
    for layers in layer_lists:
        for layer in layers:
            sa = getattr(getattr(layer, "attention", None), "self", None)
            if sa is not None and getattr(sa, "config", None) is not None:
                try:
                    sa.config._attn_implementation = "eager"
                except Exception:
                    pass


def _extract_roberta_layer_cls_attn(
    layer: torch.nn.Module,
    hidden: torch.Tensor,
    ext_mask: torch.Tensor,
) -> torch.Tensor:
    """Return mean-head CLS self-attention [B, T] for a RoBERTa/XLM-R layer under eager or SDPA backends."""
    last_out = layer(hidden, attention_mask=ext_mask, output_attentions=True)
    if isinstance(last_out, tuple) and len(last_out) > 1 and last_out[1] is not None:
        return last_out[1].float().mean(dim=1)[:, 0, :]

    # Fallback for Transformers 4.46+/5.x SDPA layers that omit attention weights (1-tuple or None)
    sa = layer.attention.self
    bsz, seq_len, _ = hidden.shape
    n_heads = int(sa.num_attention_heads)
    head_dim = int(sa.attention_head_size)
    q_cls = sa.query(hidden[:, :1, :]).view(bsz, 1, n_heads, head_dim).transpose(1, 2)
    k_all = sa.key(hidden).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    scores = torch.matmul(q_cls.float(), k_all.float().transpose(-1, -2)) / math.sqrt(head_dim)
    if ext_mask is not None:
        m = ext_mask.float()
        if m.dim() == 4 and m.size(2) > 1:
            m = m[:, :, :1, :]
        scores = scores + m
    probs = torch.softmax(scores, dim=-1)
    return probs.mean(dim=1)[:, 0, :]


@torch.no_grad()
def _extract_b2_cls_attn(
    model: PragSplitModel,
    items: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> list[np.ndarray]:
    _ensure_eager_attention(model)
    scores: list[np.ndarray] = []
    for s in range(0, len(items), batch_size):
        b_items = items[s : s + batch_size]
        ids, mask = _collate(b_items, pad_id, device)
        try:
            out = model.backbone(input_ids=ids, attention_mask=mask, output_attentions=True, return_dict=True)
            attns = getattr(out, "attentions", None)
        except Exception:
            attns = None
        # Last layer attention [B, H, T, T] -> mean across heads from CLS (index 0) to all tokens
        if attns is not None and len(attns) > 0 and attns[-1] is not None:
            cls_attn = attns[-1].float().mean(dim=1)[:, 0, :].cpu().numpy()
        else:
            enc = model.backbone.encoder
            hidden = model.backbone.embeddings(input_ids=ids)
            ext_mask = model.backbone.get_extended_attention_mask(mask, ids.size()).to(dtype=hidden.dtype)
            for layer in enc.layer[:-1]:
                hidden = model._run_roberta_layer(layer, hidden, ext_mask)
            cls_attn = _extract_roberta_layer_cls_attn(enc.layer[-1], hidden, ext_mask).cpu().numpy()
        for i, item in enumerate(b_items):
            scores.append(cls_attn[i, : len(item["input_ids"])])
    return scores


def _extract_input_grad(
    model: PragSplitModel,
    items: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    target_mode: str = "eval4",
    batch_size: int = 16,
) -> list[np.ndarray]:
    """Input-embedding L2 gradient norm saliency on ANY PragSplitModel (B2, P5, P6).

    target_mode:
      - "eval4": differentiates sum of Eval-4 sigmoid probabilities w.r.t. input embeddings.
      - "polarity": differentiates sum of predicted-class log-probabilities
        log p(y_hat_pol | x) w.r.t. input embeddings (exact same token ranking as
        grad p(y_hat_pol | x) without softmax saturation).
    """
    if target_mode not in ("eval4", "polarity"):
        raise ValueError(f"Unsupported target_mode={target_mode!r}; expected 'eval4' or 'polarity'.")
    emb_layer = model.backbone.get_input_embeddings()
    scores: list[np.ndarray] = []
    for s in range(0, len(items), batch_size):
        b_items = items[s : s + batch_size]
        ids, mask = _collate(b_items, pad_id, device)
        saved: dict[str, torch.Tensor] = {}

        def _hook(_mod: torch.nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            out.retain_grad()
            saved["emb"] = out
            return out

        handle = emb_layer.register_forward_hook(_hook)
        try:
            with torch.enable_grad():
                out = model(input_ids=ids, attention_mask=mask)
                if target_mode == "eval4":
                    probs = torch.sigmoid(out["prag_logits"][:, list(EVAL_INDICES)])
                    target = probs.sum()
                else:
                    pol_logp = torch.log_softmax(out["polarity_logits"].float(), dim=-1)
                    y_hat = pol_logp.argmax(dim=-1)
                    target = pol_logp[torch.arange(pol_logp.size(0), device=device), y_hat].sum()
                grads = torch.autograd.grad(target, saved["emb"], retain_graph=False, create_graph=False)[0]
        finally:
            handle.remove()
        norms = grads.float().norm(dim=-1).detach().cpu().numpy()
        for i, item in enumerate(b_items):
            scores.append(norms[i, : len(item["input_ids"])])
    return scores


@torch.no_grad()
def _extract_p6_cls_attn(
    model: PragSplitModel,
    items: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> list[np.ndarray]:
    """Extract final evaluative-branch layer CLS self-attention (supports forked + branch-adapter models)."""
    _ensure_eager_attention(model)
    enc = model.backbone.encoder
    is_adapter = bool(model.config.use_branch_adapters)
    if not is_adapter:
        assert model.eval_layers is not None
    else:
        assert model.eval_adapters is not None
    scores: list[np.ndarray] = []
    for s in range(0, len(items), batch_size):
        b_items = items[s : s + batch_size]
        ids, mask = _collate(b_items, pad_id, device)
        if model.is_deberta_v2:
            embedding_output = model.backbone.embeddings(input_ids=ids, mask=mask)
            ext_mask = enc.get_attention_mask(mask)
            rel_embeddings = enc.get_rel_embedding()
            relative_pos = enc.get_rel_pos(embedding_output, None, None)
            hidden = embedding_output
            n_shared = model.shared_num_layers if is_adapter else len(enc.layer)
            for i in range(n_shared):
                out_s = model._run_deberta_layer(enc.layer[i], hidden, ext_mask, relative_pos, rel_embeddings)
                if i == 0 and getattr(enc, "conv", None) is not None:
                    out_s = enc.conv(embedding_output, out_s, mask)
                hidden = out_s
            h_eval = hidden
            if is_adapter:
                top_layers = enc.layer[n_shared:]
                for idx, layer in enumerate(top_layers[:-1]):
                    h_eval = model._run_deberta_layer(layer, h_eval, ext_mask, relative_pos, rel_embeddings)
                    h_eval = h_eval + model.eval_adapters[idx](h_eval)
                last_out = top_layers[-1](
                    h_eval,
                    attention_mask=ext_mask,
                    relative_pos=relative_pos,
                    rel_embeddings=rel_embeddings,
                    output_attentions=True,
                )
            else:
                for layer in model.eval_layers[:-1]:
                    h_eval = model._run_deberta_layer(layer, h_eval, ext_mask, relative_pos, rel_embeddings)
                last_out = model.eval_layers[-1](
                    h_eval,
                    attention_mask=ext_mask,
                    relative_pos=relative_pos,
                    rel_embeddings=rel_embeddings,
                    output_attentions=True,
                )
            cls_attn = last_out[1].float().mean(dim=1)[:, 0, :].cpu().numpy()
        else:
            hidden = model.backbone.embeddings(input_ids=ids)
            ext_mask = model.backbone.get_extended_attention_mask(mask, ids.size()).to(dtype=hidden.dtype)
            n_shared = model.shared_num_layers if is_adapter else len(enc.layer)
            for i in range(n_shared):
                hidden = model._run_roberta_layer(enc.layer[i], hidden, ext_mask)
            h_eval = hidden
            if is_adapter:
                top_layers = enc.layer[n_shared:]
                for idx, layer in enumerate(top_layers[:-1]):
                    h_eval = model._run_roberta_layer(layer, h_eval, ext_mask)
                    h_eval = h_eval + model.eval_adapters[idx](h_eval)
                cls_attn = _extract_roberta_layer_cls_attn(top_layers[-1], h_eval, ext_mask).cpu().numpy()
            else:
                for layer in model.eval_layers[:-1]:
                    h_eval = model._run_roberta_layer(layer, h_eval, ext_mask)
                cls_attn = _extract_roberta_layer_cls_attn(model.eval_layers[-1], h_eval, ext_mask).cpu().numpy()
        for i, item in enumerate(b_items):
            scores.append(cls_attn[i, : len(item["input_ids"])])
    return scores


@torch.no_grad()
def _extract_forked_attns(
    model: PragSplitModel,
    items: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    key: str,
    batch_size: int = 64,
) -> list[np.ndarray]:
    scores: list[np.ndarray] = []
    for s in range(0, len(items), batch_size):
        b_items = items[s : s + batch_size]
        ids, mask = _collate(b_items, pad_id, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(input_ids=ids, attention_mask=mask)
        arr = out[key].float().cpu().numpy()
        for i, item in enumerate(b_items):
            scores.append(arr[i, : len(item["input_ids"])])
    return scores


@torch.no_grad()
def _eval_erasure_comp_suff(
    model: PragSplitModel,
    items: list[dict[str, Any]],
    salience_per_item: list[np.ndarray],
    *,
    mask_token_id: int,
    pad_id: int,
    device: torch.device,
    cal: dict[str, Any] | None = None,
    mode_k: str = "top20pct",
    delete_tokens: bool = False,
    batch_size: int = 64,
    return_per_item: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, Any]]:
    """Compute calibrated DeYoung et al. (2020) Comprehensiveness (up) & Sufficiency (down) on cued items.

    When `cal` is provided, applies each model's dev-fitted Platt scaling (`prag_platt_params`) to Eval-4
    logits and dev-fitted temperature (`polarity_temperature`) to Polarity logits so probability drops
    are directly comparable on a matched, well-calibrated probability scale across models.
    """
    cued_idx = [i for i, x in enumerate(items) if x["has_interior_cue"]]
    cued_items = [items[i] for i in cued_idx]
    cued_sal = [salience_per_item[i] for i in cued_idx]

    orig_items, comp_items, suff_items = [], [], []
    for item, sal in zip(cued_items, cued_sal):
        ids = list(item["input_ids"])
        valid_pos = [t for t, v in enumerate(item["valid_tok"]) if v == 1]
        if not valid_pos:
            continue
        k = max(1, math.ceil(0.20 * len(valid_pos))) if mode_k == "top20pct" else min(3, len(valid_pos))
        order = sorted(valid_pos, key=lambda t: float(sal[t]), reverse=True)
        top_set = set(order[:k])

        if delete_tokens:
            ids_comp = [tok for t, tok in enumerate(ids) if t not in top_set]
            ids_suff = [tok for t, tok in enumerate(ids) if (t not in valid_pos or t in top_set)]
            if len(ids_comp) < 2:
                ids_comp = [ids[0], ids[-1]]
            if len(ids_suff) < 2:
                ids_suff = [ids[0], ids[-1]]
        else:
            ids_comp = [mask_token_id if t in top_set else tok for t, tok in enumerate(ids)]
            ids_suff = [mask_token_id if (t in valid_pos and t not in top_set) else tok for t, tok in enumerate(ids)]

        orig_items.append(item)
        comp_items.append({**item, "input_ids": ids_comp, "attention_mask": [1] * len(ids_comp)})
        suff_items.append({**item, "input_ids": ids_suff, "attention_mask": [1] * len(ids_suff)})

    platt = cal.get("prag_platt_params") if cal else None
    pol_temp = float(cal.get("polarity_temperature", 1.0)) if cal else 1.0

    def _predict_probs(sub_items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        pr_list, po_list = [], []
        for s in range(0, len(sub_items), batch_size):
            b = sub_items[s : s + batch_size]
            ids_t, mask_t = _collate(b, pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(input_ids=ids_t, attention_mask=mask_t)
            zl = out["prag_logits"].float().cpu().numpy()
            zp = out["polarity_logits"].float().cpu().numpy()
            pr = apply_binary_platt(zl, platt) if platt is not None else sigmoid_np(zl)
            po = apply_multiclass_temperature(zp, pol_temp) if cal is not None else softmax_np(zp, axis=-1)
            pr_list.append(pr)
            po_list.append(po)
        return np.concatenate(pr_list, axis=0), np.concatenate(po_list, axis=0)

    p_orig, pol_orig = _predict_probs(orig_items)
    p_comp, pol_comp = _predict_probs(comp_items)
    p_suff, pol_suff = _predict_probs(suff_items)

    # Evaluate on active Eval-4 heads (or top-predicted Eval-4 head if none active) + predicted polarity class
    ev_comp_drops, ev_suff_drops = [], []
    pol_comp_drops, pol_suff_drops = [], []
    for i, item in enumerate(orig_items):
        active_ev = [j for j in EVAL_INDICES if item["y_prag"][j] == 1]
        if not active_ev:
            active_ev = [EVAL_INDICES[int(np.argmax(p_orig[i, list(EVAL_INDICES)]))]]
        ev_comp_drops.append(float(np.mean(p_orig[i, active_ev] - p_comp[i, active_ev])))
        ev_suff_drops.append(float(np.mean(p_orig[i, active_ev] - p_suff[i, active_ev])))

        c_hat = int(np.argmax(pol_orig[i]))
        pol_comp_drops.append(float(pol_orig[i, c_hat] - pol_comp[i, c_hat]))
        pol_suff_drops.append(float(pol_orig[i, c_hat] - pol_suff[i, c_hat]))

    summary_rec = {
        "n_cued": len(orig_items),
        "eval_comp_pct": round(float(np.mean(ev_comp_drops)) * 100.0, 2),
        "eval_suff_pct": round(float(np.mean(ev_suff_drops)) * 100.0, 2),
        "pol_comp_pct": round(float(np.mean(pol_comp_drops)) * 100.0, 2),
        "pol_suff_pct": round(float(np.mean(pol_suff_drops)) * 100.0, 2),
    }
    if not return_per_item:
        return summary_rec
    per_item = {
        "eval_comp_pct": np.asarray(ev_comp_drops, dtype=np.float64) * 100.0,
        "eval_suff_pct": np.asarray(ev_suff_drops, dtype=np.float64) * 100.0,
        "pol_comp_pct": np.asarray(pol_comp_drops, dtype=np.float64) * 100.0,
        "pol_suff_pct": np.asarray(pol_suff_drops, dtype=np.float64) * 100.0,
        "stratum_masks": {
            st: np.asarray([bool((it.get("stratum_flags") or {}).get(st, False)) for it in orig_items], dtype=bool)
            for st in FAITHFULNESS_STRATA
        },
    }
    return summary_rec, per_item


def _summarize_erasure_by_stratum(per_item: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for st in FAITHFULNESS_STRATA:
        m = per_item["stratum_masks"][st]
        n = int(m.sum())
        if n == 0:
            out[st] = {
                "n_cued": 0,
                "eval_comp_pct": 0.0,
                "eval_suff_pct": 0.0,
                "pol_comp_pct": 0.0,
                "pol_suff_pct": 0.0,
            }
        else:
            out[st] = {
                "n_cued": n,
                "eval_comp_pct": round(float(per_item["eval_comp_pct"][m].mean()), 2),
                "eval_suff_pct": round(float(per_item["eval_suff_pct"][m].mean()), 2),
                "pol_comp_pct": round(float(per_item["pol_comp_pct"][m].mean()), 2),
                "pol_suff_pct": round(float(per_item["pol_suff_pct"][m].mean()), 2),
            }
    return out


def _hierarchical_paired_bootstrap_ci(
    seed_arrs_a: list[np.ndarray],
    seed_arrs_b: list[np.ndarray],
    mask: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 202604,
) -> dict[str, Any]:
    """Hierarchical (item + seed) paired bootstrap 95% CI and two-sided p-value for A - B."""
    S = len(seed_arrs_a)
    n_items = int(mask.sum())
    if S == 0 or n_items == 0:
        return {"n_items": 0, "n_seeds": S, "point_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_raw_two_sided": 1.0, "per_seed_deltas": []}
    # diff_mat: [S, N_s]
    diff_mat = np.stack([a[mask] - b[mask] for a, b in zip(seed_arrs_a, seed_arrs_b)], axis=0)
    per_seed_deltas = [round(float(diff_mat[s].mean()), 4) for s in range(S)]
    point_delta = float(diff_mat.mean())

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    # Chunked vectorization to keep memory tiny
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        B = end - start
        s_idx = rng.integers(0, S, size=(B, S))
        i_idx = rng.integers(0, n_items, size=(B, n_items))
        # Gather: [B, S, n_items] -> mean over (S, n_items)
        # First average over items per seed, then average over resampled seeds (exact same expectation, O(B*S*n_items) -> O(B*n_items*S))
        # Equivalent exact hierarchical draw: sample i_idx once per replicate, compute seed means on those items, then resample S seeds
        item_means_per_seed = diff_mat[:, i_idx].mean(axis=2)  # [S, B]
        sampled = item_means_per_seed[s_idx, np.arange(B)[:, None]]  # [B, S]
        boot_vals[start:end] = sampled.mean(axis=1)

    ci_low, ci_high = np.percentile(boot_vals, [2.5, 97.5])
    p_le = (int(np.sum(boot_vals <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(boot_vals >= 0.0)) + 1) / (n_boot + 1)
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_items": n_items,
        "n_seeds": S,
        "point_delta": round(point_delta, 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "p_raw_two_sided": round(float(p_two), 6),
        "per_seed_deltas": per_seed_deltas,
    }


@torch.no_grad()
def _benchmark_efficiency(
    backbone_name: str,
    items: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    batches = [_collate(items[s : s + batch_size], pad_id, device) for s in range(0, len(items), batch_size)]
    for cond in ("B2", "P4_CAP", "P4_PAR", "P4_ADAPTER", "P4_ADAPTER_CUE", "P5_V2", "P6_V2"):
        cfg, _ = build_condition_config(cond, backbone_name)
        model = PragSplitModel(cfg).to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        # Warmup
        for ids, mask in batches[:3]:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(input_ids=ids, attention_mask=mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            for ids, mask in batches:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _ = model(input_ids=ids, attention_mask=mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        mean_sec = float(np.mean(times))
        out[cond] = {
            "params_total": int(n_params),
            "params_millions": round(n_params / 1e6, 2),
            "v1_test_infer_sec": round(mean_sec, 3),
            "rows_per_sec": round(len(items) / max(mean_sec, 1e-6), 1),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    base_p = out["B2"]["params_total"]
    for cond in out:
        out[cond]["delta_params_millions"] = round((out[cond]["params_total"] - base_p) / 1e6, 2)
    return out


def _agg_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    if not dicts:
        return {}
    out: dict[str, Any] = {}
    for k in dicts[0]:
        vals = [d[k] for d in dicts]
        if isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            out[k] = round(float(np.mean(vals)), 4)
            if len(vals) > 1 and not k.startswith("n_") and "p" != k and not k.endswith("_p"):
                out[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4)
            if k.endswith("_p"):
                out[f"{k}_max"] = float(np.max(vals))
        elif isinstance(vals[0], dict):
            out[k] = _agg_dicts(vals)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, default="vinai/phobert-base-v2")
    ap.add_argument("--ckpt-root", type=Path, default=Path("runs_controls/faithfulness_ckpts/phobert_base_v2"))
    ap.add_argument("--primary-subdir", type=str, default="p6_v2")
    ap.add_argument("--v1-test", type=Path, default=Path("data_heldout/tier4_v1_test/v1_test_full.jsonl"))
    ap.add_argument("--cue-cache", type=Path, default=Path("data_heldout/tier4_v1_test/v1_test_human_cues.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    ap.add_argument("--out-json", type=Path, default=Path("runs_controls/causal_faithfulness_summary.json"))
    ap.add_argument("--skip-efficiency", action="store_true", default=False)
    ap.add_argument("--primary-only", action="store_true", default=False, help="Skip optional B2/P5/P6_SHUF checkpoints if present.")
    args = ap.parse_args()

    # Preserve hardlinks of all checkpoints before caller cleanup so held-out eval can reuse them
    keep_root = args.ckpt_root.parent.parent / "faithfulness_ckpts_keep" / args.ckpt_root.name
    for pt_file in args.ckpt_root.rglob("best_model.pt"):
        rel = pt_file.relative_to(args.ckpt_root)
        dst = keep_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(pt_file, dst)
        for jf in pt_file.parent.glob("*.json"):
            jdst = dst.parent / jf.name
            if not jdst.exists():
                os.link(jf, jdst)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_name = args.backbone
    use_phobert_seg = "phobert" in backbone_name.lower()
    tok = AutoTokenizer.from_pretrained(backbone_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1
    mask_tok_id = tok.mask_token_id if tok.mask_token_id is not None else pad_id

    records = _read_jsonl(args.v1_test)
    cue_cache = json.loads(args.cue_cache.read_text(encoding="utf-8")) if args.cue_cache.is_file() else {}
    items = _prepare_tokenized(
        records, tok, cue_cache=cue_cache, max_length=192, use_phobert_segmented=use_phobert_seg
    )
    n_cued = sum(1 for x in items if x["has_interior_cue"])
    print(f"Prepared v1/test ({backbone_name}): n={len(items)}, interior_cued={n_cued}", flush=True)
    if n_cued == 0:
        raise RuntimeError(f"Zero interior-cued rows found! Check --cue-cache ({args.cue_cache}).")

    if args.skip_efficiency:
        eff = {}
    else:
        print("Benchmarking parameter counts & bf16 throughput...", flush=True)
        eff = _benchmark_efficiency(backbone_name, items, pad_id, device)
        print("Efficiency:", json.dumps(eff, indent=2), flush=True)

    per_seed: dict[str, Any] = {}
    c_eval_list = []
    plaus_lists: dict[str, list[dict[str, Any]]] = {
        "b2_cls_attn": [],
        "b2_input_grad": [],
        "b2_pol_input_grad": [],
        "p5_eval_pool_attn": [],
        "p6_shuf_cue_attn": [],
        "p6_cls_attn": [],
        "p6_input_grad": [],
        "p6_pol_input_grad": [],
        "p6_m2_cue_attn": [],
    }
    erasure_keys = [
        "p6_cue", "p6_cls", "p6_grad", "p6_pol_grad", "p6_rand",
        "p5_pool", "p5_rand",
        "p6_shuf_cue", "p6_shuf_rand",
        "b2_cls", "b2_grad", "b2_pol_grad", "b2_rand",
    ]
    erasure_all: dict[str, list[dict[str, Any]]] = {
        f"{ek}_{tk}": []
        for tk in ("top20", "top3", "del_top20")
        for ek in erasure_keys
    }
    strat_plaus_lists: dict[str, dict[str, list[dict[str, Any]]]] = {
        st: {k: [] for k in ("p6_m2_cue_attn", "p6_pol_input_grad", "p6_input_grad", "p6_cls_attn")}
        for st in FAITHFULNESS_STRATA
    }
    strat_erasure_lists: dict[str, dict[str, list[dict[str, Any]]]] = {
        st: {
            f"{ek}_{tk}": []
            for tk in ("top20", "del_top20")
            for ek in ("p6_cue", "p6_pol_grad", "p6_grad", "p6_cls", "p6_rand")
        }
        for st in FAITHFULNESS_STRATA
    }
    per_item_store: dict[str, list[dict[str, Any]]] = {
        f"{ek}_{tk}": []
        for tk in ("top20", "del_top20")
        for ek in ("p6_cue", "p6_pol_grad", "p6_grad", "p6_cls", "p6_rand")
    }

    for s in args.seeds:
        print(f"\n=== Seed {s} ===", flush=True)
        m_p6, _, cal_p6 = _load_trained_model(args.ckpt_root / args.primary_subdir / f"seed_{s}", device)
        p5_dir = args.ckpt_root / "p5_v2" / f"seed_{s}"
        if (not args.primary_only) and (p5_dir / "best_model.pt").is_file():
            m_p5, _, cal_p5 = _load_trained_model(p5_dir, device)
        else:
            m_p5, cal_p5 = None, None
        shuf_dir = args.ckpt_root / "p6_shuf" / f"seed_{s}"
        if (not args.primary_only) and (shuf_dir / "best_model.pt").is_file():
            m_shuf, _, cal_shuf = _load_trained_model(shuf_dir, device)
        else:
            m_shuf, cal_shuf = None, None
        b2_dir = args.ckpt_root / "b2" / f"seed_{s}"
        if (not args.primary_only) and (b2_dir / "best_model.pt").is_file():
            m_b2, _, cal_b2 = _load_trained_model(b2_dir, device)
        else:
            m_b2, cal_b2 = None, None

        # (a) c_eval intervention on P6_V2
        c_int = _run_c_eval_intervention(m_p6, cal_p6, items, pad_id, device)
        c_eval_list.append(c_int)
        print("  c_eval intervention:", json.dumps(c_int), flush=True)

        # (c) Plausibility baselines (includes within-P6 CLS-Attn, Eval-4 Input-Grad, & Polarity Input-Grad!)
        sc_p6_cue = _extract_forked_attns(m_p6, items, pad_id, device, key="cue_attn")
        sc_p6_cls = _extract_p6_cls_attn(m_p6, items, pad_id, device)
        sc_p6_grad = _extract_input_grad(m_p6, items, pad_id, device, target_mode="eval4")
        sc_p6_pol_grad = _extract_input_grad(m_p6, items, pad_id, device, target_mode="polarity")
        sc_p5_pool = _extract_forked_attns(m_p5, items, pad_id, device, key="eval_pool_attn") if m_p5 is not None else None
        sc_shuf_cue = _extract_forked_attns(m_shuf, items, pad_id, device, key="cue_attn") if m_shuf is not None else None
        sc_b2_cls = _extract_b2_cls_attn(m_b2, items, pad_id, device) if m_b2 is not None else None
        sc_b2_grad = _extract_input_grad(m_b2, items, pad_id, device, target_mode="eval4") if m_b2 is not None else None
        sc_b2_pol_grad = _extract_input_grad(m_b2, items, pad_id, device, target_mode="polarity") if m_b2 is not None else None

        pl_map = {
            "b2_cls_attn": _score_span_plausibility(items, sc_b2_cls) if sc_b2_cls is not None else None,
            "b2_input_grad": _score_span_plausibility(items, sc_b2_grad) if sc_b2_grad is not None else None,
            "b2_pol_input_grad": _score_span_plausibility(items, sc_b2_pol_grad) if sc_b2_pol_grad is not None else None,
            "p5_eval_pool_attn": _score_span_plausibility(items, sc_p5_pool) if sc_p5_pool is not None else None,
            "p6_shuf_cue_attn": _score_span_plausibility(items, sc_shuf_cue) if sc_shuf_cue is not None else None,
            "p6_cls_attn": _score_span_plausibility(items, sc_p6_cls),
            "p6_input_grad": _score_span_plausibility(items, sc_p6_grad),
            "p6_pol_input_grad": _score_span_plausibility(items, sc_p6_pol_grad),
            "p6_m2_cue_attn": _score_span_plausibility(items, sc_p6_cue),
        }
        for k, val in pl_map.items():
            if val is not None:
                plaus_lists[k].append(val)
        for st in FAITHFULNESS_STRATA:
            strat_plaus_lists[st]["p6_m2_cue_attn"].append(_score_span_plausibility(items, sc_p6_cue, stratum_key=st))
            strat_plaus_lists[st]["p6_pol_input_grad"].append(_score_span_plausibility(items, sc_p6_pol_grad, stratum_key=st))
            strat_plaus_lists[st]["p6_input_grad"].append(_score_span_plausibility(items, sc_p6_grad, stratum_key=st))
            strat_plaus_lists[st]["p6_cls_attn"].append(_score_span_plausibility(items, sc_p6_cls, stratum_key=st))
        b2_str = f"{pl_map['b2_cls_attn']['mass_in_cue_pct']}%" if pl_map["b2_cls_attn"] is not None else "skip"
        print(
            f"  Plausibility mass: B2_CLS={b2_str} | "
            f"P6_CLS={pl_map['p6_cls_attn']['mass_in_cue_pct']}% | "
            f"P6_EvalGrad={pl_map['p6_input_grad']['mass_in_cue_pct']}% | "
            f"P6_PolGrad={pl_map['p6_pol_input_grad']['mass_in_cue_pct']}% | "
            f"P6_Cue={pl_map['p6_m2_cue_attn']['mass_in_cue_pct']}% (unif={pl_map['p6_m2_cue_attn']['uniform_pct']}%)",
            flush=True,
        )

        # (b) Calibrated Comprehensiveness & Sufficiency token erasure (within-P6 + P5 + P6_SHUF + B2)
        rng = np.random.default_rng(2026 + s)
        rand_draws = [[rng.random(len(x["input_ids"])) for x in items] for _ in range(5)]

        for tag_k, mode_k, del_tok in (("top20", "top20pct", False), ("top3", "top3", False), ("del_top20", "top20pct", True)):
            want_pi = tag_k in ("top20", "del_top20")
            for ek, sal_sc in (
                ("p6_cue", sc_p6_cue),
                ("p6_cls", sc_p6_cls),
                ("p6_grad", sc_p6_grad),
                ("p6_pol_grad", sc_p6_pol_grad),
            ):
                if want_pi:
                    rec_e, pi_e = _eval_erasure_comp_suff(
                        m_p6, items, sal_sc, cal=cal_p6, mask_token_id=mask_tok_id, pad_id=pad_id,
                        device=device, mode_k=mode_k, delete_tokens=del_tok, return_per_item=True,
                    )
                    erasure_all[f"{ek}_{tag_k}"].append(rec_e)
                    per_item_store[f"{ek}_{tag_k}"].append(pi_e)
                    by_st = _summarize_erasure_by_stratum(pi_e)
                    for st in FAITHFULNESS_STRATA:
                        strat_erasure_lists[st][f"{ek}_{tag_k}"].append(by_st[st])
                else:
                    erasure_all[f"{ek}_{tag_k}"].append(
                        _eval_erasure_comp_suff(
                            m_p6, items, sal_sc, cal=cal_p6, mask_token_id=mask_tok_id, pad_id=pad_id,
                            device=device, mode_k=mode_k, delete_tokens=del_tok,
                        )
                    )
            if want_pi:
                rand_recs, rand_pis = [], []
                for rd in rand_draws:
                    rr, rpi = _eval_erasure_comp_suff(
                        m_p6, items, rd, cal=cal_p6, mask_token_id=mask_tok_id, pad_id=pad_id,
                        device=device, mode_k=mode_k, delete_tokens=del_tok, return_per_item=True,
                    )
                    rand_recs.append(rr)
                    rand_pis.append(rpi)
                erasure_all[f"p6_rand_{tag_k}"].append(_agg_dicts(rand_recs))
                avg_pi = {
                    "stratum_masks": rand_pis[0]["stratum_masks"],
                    "eval_comp_pct": np.mean([r["eval_comp_pct"] for r in rand_pis], axis=0),
                    "eval_suff_pct": np.mean([r["eval_suff_pct"] for r in rand_pis], axis=0),
                    "pol_comp_pct": np.mean([r["pol_comp_pct"] for r in rand_pis], axis=0),
                    "pol_suff_pct": np.mean([r["pol_suff_pct"] for r in rand_pis], axis=0),
                }
                per_item_store[f"p6_rand_{tag_k}"].append(avg_pi)
                by_st_r = _summarize_erasure_by_stratum(avg_pi)
                for st in FAITHFULNESS_STRATA:
                    strat_erasure_lists[st][f"p6_rand_{tag_k}"].append(by_st_r[st])
            else:
                erasure_all[f"p6_rand_{tag_k}"].append(
                    _agg_dicts([
                        _eval_erasure_comp_suff(m_p6, items, rd, cal=cal_p6, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                        for rd in rand_draws
                    ])
                )
            if m_p5 is not None and sc_p5_pool is not None:
                erasure_all[f"p5_pool_{tag_k}"].append(
                    _eval_erasure_comp_suff(m_p5, items, sc_p5_pool, cal=cal_p5, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                )
                erasure_all[f"p5_rand_{tag_k}"].append(
                    _agg_dicts([
                        _eval_erasure_comp_suff(m_p5, items, rd, cal=cal_p5, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                        for rd in rand_draws
                    ])
                )
            if m_shuf is not None and sc_shuf_cue is not None:
                erasure_all[f"p6_shuf_cue_{tag_k}"].append(
                    _eval_erasure_comp_suff(m_shuf, items, sc_shuf_cue, cal=cal_shuf, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                )
                erasure_all[f"p6_shuf_rand_{tag_k}"].append(
                    _agg_dicts([
                        _eval_erasure_comp_suff(m_shuf, items, rd, cal=cal_shuf, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                        for rd in rand_draws
                    ])
                )
            if m_b2 is not None and sc_b2_cls is not None and sc_b2_grad is not None and sc_b2_pol_grad is not None:
                erasure_all[f"b2_cls_{tag_k}"].append(
                    _eval_erasure_comp_suff(m_b2, items, sc_b2_cls, cal=cal_b2, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                )
                erasure_all[f"b2_grad_{tag_k}"].append(
                    _eval_erasure_comp_suff(m_b2, items, sc_b2_grad, cal=cal_b2, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                )
                erasure_all[f"b2_pol_grad_{tag_k}"].append(
                    _eval_erasure_comp_suff(m_b2, items, sc_b2_pol_grad, cal=cal_b2, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                )
                erasure_all[f"b2_rand_{tag_k}"].append(
                    _agg_dicts([
                        _eval_erasure_comp_suff(m_b2, items, rd, cal=cal_b2, mask_token_id=mask_tok_id, pad_id=pad_id, device=device, mode_k=mode_k, delete_tokens=del_tok)
                        for rd in rand_draws
                    ])
                )

        per_seed[f"seed_{s}"] = {
            "c_eval_intervention": c_int,
            "plausibility": pl_map,
        }
        del m_p6, m_p5, m_shuf, m_b2
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute 10k hierarchical (item + seed) paired bootstrap 95% CIs across strata
    paired_bootstrap_ci: dict[str, Any] = {}
    if per_item_store["p6_cue_del_top20"]:
        stratum_masks = per_item_store["p6_cue_del_top20"][0]["stratum_masks"]
        for tag_k in ("del_top20", "top20"):
            paired_bootstrap_ci[tag_k] = {}
            for st in FAITHFULNESS_STRATA:
                m_st = stratum_masks[st]
                paired_bootstrap_ci[tag_k][st] = {}
                for cmp_name, b_key in (
                    ("cue_minus_pol_grad", "p6_pol_grad"),
                    ("cue_minus_eval4_grad", "p6_grad"),
                    ("cue_minus_cls_attn", "p6_cls"),
                    ("cue_minus_random", "p6_rand"),
                ):
                    paired_bootstrap_ci[tag_k][st][cmp_name] = {}
                    for met in ("pol_comp_pct", "pol_suff_pct", "eval_comp_pct", "eval_suff_pct"):
                        arr_a = [pi[met] for pi in per_item_store[f"p6_cue_{tag_k}"]]
                        arr_b = [pi[met] for pi in per_item_store[f"{b_key}_{tag_k}"]]
                        paired_bootstrap_ci[tag_k][st][cmp_name][met] = _hierarchical_paired_bootstrap_ci(
                            arr_a, arr_b, m_st, n_boot=10000, seed=202604
                        )

    summary = {
        "backbone": backbone_name,
        "primary_subdir": args.primary_subdir,
        "seeds": args.seeds,
        "n_test": len(items),
        "n_interior_cued": n_cued,
        "stratum_counts": {st: int(sum(1 for x in items if x["stratum_flags"][st])) for st in FAITHFULNESS_STRATA},
        "erasure_calibrated": True,
        "efficiency": eff,
        "c_eval_intervention_mean": _agg_dicts(c_eval_list),
        "plausibility_mean": {k: _agg_dicts(v) for k, v in plaus_lists.items() if v},
        "erasure_comp_suff_mean": {k: _agg_dicts(v) for k, v in erasure_all.items() if v},
        "stratified_plausibility_mean": {
            st: {k: _agg_dicts(v) for k, v in strat_plaus_lists[st].items() if v}
            for st in FAITHFULNESS_STRATA
        },
        "stratified_erasure_mean": {
            st: {k: _agg_dicts(v) for k, v in strat_erasure_lists[st].items() if v}
            for st in FAITHFULNESS_STRATA
        },
        "paired_bootstrap_ci": paired_bootstrap_ci,
        "per_seed": per_seed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== CAUSAL FAITHFULNESS SUMMARY SAVED ===", args.out_json, flush=True)


if __name__ == "__main__":
    main()
