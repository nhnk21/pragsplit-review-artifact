#!/usr/bin/env python3
"""Tier 3A BESSTIE Trainer & Evaluator (`B2_BESSTIE` vs `PragSplit-BESSTIE`).

Strictly enforces held-out firewall: `sealed_test.jsonl` CANNOT be loaded unless
`--confirm-heldout-eval` is explicitly passed for held-out test evaluation!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.models.calibration import (
    apply_binary_platt,
    em_prior_shift_binary,
    fit_binary_platt,
    oof_binary_platt_probs,
    sigmoid_np,
)
from src.models.pragsplit_besstie import BesstieModelConfig, PragSplitBesstieLoss, PragSplitBesstieModel


REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_jsonl(path: Path, allow_sealed_test: bool = False) -> list[dict[str, Any]]:
    norm = str(path).replace("\\", "/").lower()
    if not allow_sealed_test and ("sealed_test" in norm or "v1/test" in norm or "h6_" in norm):
        raise PermissionError(
            f"HELD-OUT EVALUATION GUARD reading '{path}'. Pass --confirm-heldout-eval ONLY after held-out unlock!"
        )
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class BesstieDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_length: int = 256) -> None:
        self.records = records
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        enc = self.tok(r["text"], truncation=True, max_length=self.max_length, padding=False)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "sarcasm": int(r["labels"]["sarcasm"]),
            "sentiment": int(r["labels"]["sentiment"]),
        }


def _make_collate(pad_id: int):
    def _fn(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in items)
        ids = torch.full((len(items), max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((len(items), max_l), dtype=torch.long)
        sarc = torch.tensor([x["sarcasm"] for x in items], dtype=torch.float32)
        sent = torch.tensor([x["sentiment"] for x in items], dtype=torch.long)
        for i, x in enumerate(items):
            L = len(x["input_ids"])
            ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask, "sarcasm": sarc, "sentiment": sent}
    return _fn


def _tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = float(f1_score(y, (p >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 4)


def _score_split(
    records: list[dict[str, Any]],
    sarc_logits: np.ndarray,
    sarc_probs: np.ndarray,
    sent_logits: np.ndarray,
    thr: float,
    sarc_probs_em: np.ndarray | None = None,
) -> dict[str, Any]:
    y_sarc = np.asarray([int(r["labels"]["sarcasm"]) for r in records], dtype=np.int64)
    y_sent = np.asarray([int(r["labels"]["sentiment"]) for r in records], dtype=np.int64)
    p_raw = sigmoid_np(sarc_logits)
    pred_sarc = (sarc_probs >= thr).astype(int)
    pred_sarc_05 = (sarc_probs >= 0.5).astype(int)
    pred_sent = sent_logits.argmax(axis=-1)

    p_clip = np.clip(sarc_probs, 1e-6, 1.0 - 1e-6)
    res: dict[str, Any] = {
        "n": len(records),
        "sarcasm_pr_auc": float(average_precision_score(y_sarc, p_raw)),
        "sarcasm_pos_f1_dev_thr": float(f1_score(y_sarc, pred_sarc, zero_division=0)),
        "sarcasm_pos_f1_fixed_0_5": float(f1_score(y_sarc, pred_sarc_05, zero_division=0)),
        "sarcasm_brier": float(brier_score_loss(y_sarc, p_clip)),
        "sarcasm_nll": float(log_loss(y_sarc, p_clip, labels=[0, 1])),
        "sentiment_macro_f1_overall": float(f1_score(y_sent, pred_sent, average="macro", zero_division=0)),
        "threshold": thr,
    }
    # Pragmatic Sentiment Tax & Negativity-Shortcut slice
    m_lit = y_sarc == 0
    m_sarc = y_sarc == 1
    m_sarc_pos = (y_sarc == 1) & (y_sent == 1)
    res["sentiment_macro_f1_literal"] = float(f1_score(y_sent[m_lit], pred_sent[m_lit], average="macro", zero_division=0)) if m_lit.any() else None
    res["sentiment_macro_f1_sarcastic"] = float(f1_score(y_sent[m_sarc], pred_sent[m_sarc], average="macro", zero_division=0)) if m_sarc.any() else None
    if res["sentiment_macro_f1_literal"] is not None and res["sentiment_macro_f1_sarcastic"] is not None:
        res["pragmatic_sentiment_tax_pp"] = round((res["sentiment_macro_f1_literal"] - res["sentiment_macro_f1_sarcastic"]) * 100.0, 3)
    res["sarc_pos_n"] = int(m_sarc_pos.sum())
    res["sarc_pos_hits"] = int((pred_sent[m_sarc_pos] == 1).sum()) if m_sarc_pos.any() else 0
    res["sarc_pos_recall"] = float((pred_sent[m_sarc_pos] == 1).mean()) if m_sarc_pos.any() else None
    res["sarc_pos_neg_shortcut_rate"] = float((pred_sent[m_sarc_pos] == 0).mean()) if m_sarc_pos.any() else None

    if sarc_probs_em is not None:
        pe_clip = np.clip(sarc_probs_em, 1e-6, 1.0 - 1e-6)
        res["sarcasm_em_pos_f1"] = float(f1_score(y_sarc, (sarc_probs_em >= thr).astype(int), zero_division=0))
        res["sarcasm_em_brier"] = float(brier_score_loss(y_sarc, pe_clip))
        res["sarcasm_em_fpr"] = float(((sarc_probs_em >= thr) & (y_sarc == 0)).sum() / max(1, (y_sarc == 0).sum()))

    # Breakdown by variety & source
    by_var: dict[str, Any] = {}
    for v in sorted({str(r.get("variety", "unk")) for r in records}):
        idx = np.asarray([i for i, r in enumerate(records) if str(r.get("variety", "unk")) == v], dtype=int)
        if len(idx) > 0 and y_sarc[idx].sum() > 0:
            by_var[v] = {
                "n": int(len(idx)),
                "sarcasm_pr_auc": float(average_precision_score(y_sarc[idx], p_raw[idx])),
                "sentiment_macro_f1": float(f1_score(y_sent[idx], pred_sent[idx], average="macro", zero_division=0)),
            }
    res["by_variety"] = by_var
    return res


@torch.no_grad()
def _predict(model: PragSplitBesstieModel, ds: BesstieDataset, collate, device: torch.device, bs: int = 32):
    model.eval()
    loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    z_sarc, z_sent = [], []
    for batch in loader:
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        z_sarc.append(out["sarcasm_logits"].float().cpu().numpy())
        z_sent.append(out["sentiment_logits"].float().cpu().numpy())
    return np.concatenate(z_sarc, axis=0), np.concatenate(z_sent, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier 3A BESSTIE runner (B2_BESSTIE vs PragSplit-BESSTIE).")
    ap.add_argument(
        "--condition",
        required=True,
        choices=["B2_BESSTIE", "PRAGSPLIT_BESSTIE", "BESSTIE_ASL_ONLY", "BESSTIE_FORK_NO_COUP"],
    )
    ap.add_argument("--backbone", default="microsoft/mdeberta-v3-base")
    ap.add_argument("--data-dir", type=Path, default=Path("data_external/besstie"))
    ap.add_argument("--mode", default="in_mixture", choices=["in_mixture", "google_to_reddit", "reddit_to_google"])
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43, 59, 71])
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--grad-accum-steps", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--w-sarc-pos", type=float, default=2.0)
    ap.add_argument("--fork-layers", type=int, default=3)
    ap.add_argument("--gradient-checkpointing", action="store_true", default=False)
    ap.add_argument("--confirm-heldout-eval", action="store_true", default=False)
    args = ap.parse_args()

    train_all = _load_jsonl(args.data_dir / "train.jsonl", allow_sealed_test=False)
    dev_all = _load_jsonl(args.data_dir / "dev.jsonl", allow_sealed_test=False)
    test_all = (
        _load_jsonl(args.data_dir / "sealed_test.jsonl", allow_sealed_test=True)
        if args.confirm_heldout_eval
        else None
    )

    if args.mode == "in_mixture":
        tr_recs, dv_recs, te_recs = train_all, dev_all, test_all
    else:
        src_dom, tgt_dom = ("google", "reddit") if args.mode == "google_to_reddit" else ("reddit", "google")
        tr_recs = [r for r in train_all if r["source"] == src_dom]
        dv_recs = [r for r in dev_all if r["source"] == src_dom]
        te_recs = [r for r in (test_all or []) if r["source"] == tgt_dom] if test_all is not None else None

    tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    collate = _make_collate(pad_id)
    tr_ds = BesstieDataset(tr_recs, tok, max_length=args.max_length)
    dv_ds = BesstieDataset(dv_recs, tok, max_length=args.max_length)
    te_ds = BesstieDataset(te_recs, tok, max_length=args.max_length) if te_recs else None

    y_tr_sarc = np.asarray([int(r["labels"]["sarcasm"]) for r in tr_recs])
    pos_rate = float(y_tr_sarc.mean())
    sarc_pw = math.sqrt((1.0 - pos_rate) / max(pos_rate, 1e-4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_ps = args.condition == "PRAGSPLIT_BESSTIE"
    use_asl = args.condition in ("PRAGSPLIT_BESSTIE", "BESSTIE_ASL_ONLY", "BESSTIE_FORK_NO_COUP")
    use_fork = args.condition in ("PRAGSPLIT_BESSTIE", "BESSTIE_FORK_NO_COUP")
    use_coup = args.condition == "PRAGSPLIT_BESSTIE"
    for seed in args.seeds:
        out_seed = args.output_dir / f"seed_{seed}"
        if (out_seed / "run_manifest.json").is_file() and (not args.confirm_heldout_eval or (out_seed / "metrics_sealed_test.json").is_file()):
            print(f"[SKIP-DONE] {out_seed}", flush=True)
            continue

        _seed_everything(seed)
        mcfg = BesstieModelConfig(
            backbone_name=args.backbone,
            condition=args.condition,
            use_task_fork=use_fork,
            fork_layers=args.fork_layers,
            sarc_shared_grad_scale=0.5,
            use_residual_coupling=use_coup,
            gradient_checkpointing=args.gradient_checkpointing,
        )
        model = PragSplitBesstieModel(mcfg).to(device)
        loss_fn = PragSplitBesstieLoss(
            sarc_loss_type="asl" if use_asl else "sqrt_bce",
            asl_gamma_neg=3.0,
            asl_clip=0.05,
            sarc_pos_weight=sarc_pw,
            w_sarc_pos=args.w_sarc_pos if use_asl else 1.0,
        ).to(device)

        opt = torch.optim.AdamW(model.get_parameter_groups(args.lr, args.lr * 5.0, 0.01))
        steps_ep = max(1, math.ceil(math.ceil(len(tr_ds) / args.micro_batch_size) / args.grad_accum_steps))
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_ep * args.max_epochs), steps_ep * args.max_epochs)
        use_amp = device.type == "cuda"

        best_pr, best_ep, no_imp = -1.0, 0, 0
        best_state = None
        t0_all = time.perf_counter()

        for ep in range(1, args.max_epochs + 1):
            t0 = time.perf_counter()
            model.train()
            gen = torch.Generator().manual_seed(seed + ep * 1009)
            loader = DataLoader(tr_ds, batch_size=args.micro_batch_size, shuffle=True, generator=gen, collate_fn=collate)
            opt.zero_grad(set_to_none=True)
            acc = 0
            for si, batch in enumerate(loader, 1):
                bdev = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    out = model(bdev["input_ids"], bdev["attention_mask"])
                    loss, _ = loss_fn(out, bdev)
                    (loss / float(args.grad_accum_steps)).backward()
                acc += 1
                if acc >= args.grad_accum_steps or si == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    acc = 0

            zs_dv, zp_dv = _predict(model, dv_ds, collate, device)
            y_dv = np.asarray([int(r["labels"]["sarcasm"]) for r in dv_recs])
            pr = float(average_precision_score(y_dv, sigmoid_np(zs_dv)))
            print(f"[BESSTIE {args.condition} s={seed} ep {ep:02d}/{args.max_epochs}] {time.perf_counter()-t0:.1f}s dev_sarc_pr={pr:.4f}", flush=True)
            if pr > best_pr + 1e-7:
                best_pr, best_ep, no_imp = pr, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= args.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        zs_dv, zp_dv = _predict(model, dv_ds, collate, device)
        y_dv = np.asarray([int(r["labels"]["sarcasm"]) for r in dv_recs], dtype=np.int64)
        # Apples-to-apples calibration parity: compute BOTH raw and OOF-Platt/EM for BOTH B2 & PragSplit-BESSTIE!
        p_dv_raw = sigmoid_np(zs_dv)
        thr_raw = _tune_threshold(y_dv, p_dv_raw)
        dev_report_raw = _score_split(dv_recs, zs_dv, p_dv_raw, zp_dv, thr_raw)

        oof_p = oof_binary_platt_probs(zs_dv[:, None], y_dv[:, None], seed=seed)[:, 0]
        platt_params = fit_binary_platt(zs_dv[:, None], y_dv[:, None])
        thr_platt = _tune_threshold(y_dv, oof_p)
        dev_report_platt = _score_split(dv_recs, zs_dv, oof_p, zp_dv, thr_platt)
        pi_src_platt = float(oof_p.mean())
        pi_src_raw = float(p_dv_raw.mean())

        dev_report = {
            **(dev_report_platt if is_ps else dev_report_raw),
            "raw": dev_report_raw,
            "oof_platt": dev_report_platt,
        }

        out_seed.mkdir(parents=True, exist_ok=True)
        (out_seed / "metrics_dev.json").write_text(json.dumps(dev_report, indent=2), encoding="utf-8")

        test_report = None
        if te_ds is not None and te_recs is not None:
            zs_te, zp_te = _predict(model, te_ds, collate, device)
            p_te_raw = sigmoid_np(zs_te)
            p_te_raw_em = em_prior_shift_binary(p_te_raw, pi_src_raw)[0]
            test_raw = _score_split(te_recs, zs_te, p_te_raw, zp_te, thr_raw, sarc_probs_em=p_te_raw_em)

            p_te_platt = apply_binary_platt(zs_te[:, None], platt_params)[:, 0]
            p_te_platt_em = em_prior_shift_binary(p_te_platt, pi_src_platt)[0]
            test_platt = _score_split(te_recs, zs_te, p_te_platt, zp_te, thr_platt, sarc_probs_em=p_te_platt_em)

            test_report = {
                **(test_platt if is_ps else test_raw),
                "raw": test_raw,
                "platt": test_platt,
            }
            (out_seed / "metrics_sealed_test.json").write_text(json.dumps(test_report, indent=2), encoding="utf-8")
            with open(out_seed / "predictions_sealed_test.jsonl", "w", encoding="utf-8") as f:
                for i, r in enumerate(te_recs):
                    f.write(json.dumps({
                        "example_id": r["example_id"],
                        "variety": r["variety"],
                        "source": r["source"],
                        "sarcasm_logit": float(zs_te[i]),
                        "sarcasm_prob_raw": float(p_te_raw[i]),
                        "sarcasm_prob_platt": float(p_te_platt[i]),
                        "sarcasm_prob_platt_em": float(p_te_platt_em[i]),
                        "sentiment_logits": [float(x) for x in zp_te[i]],
                    }) + "\n")

        manifest = {
            "condition": args.condition,
            "mode": args.mode,
            "backbone": args.backbone,
            "seed": seed,
            "best_epoch": best_ep,
            "train_seconds": round(time.perf_counter() - t0_all, 2),
            "sealed_test_read": bool(te_recs is not None),
            "manifest_v1_sha256": _sha256(REPO_ROOT / "README.md"),
            "manifest_v2_sha256": _sha256(REPO_ROOT / "README.md"),
            "dev_sarcasm_pr_auc": dev_report["sarcasm_pr_auc"],
            "test_sarcasm_pr_auc": test_report["sarcasm_pr_auc"] if test_report else None,
        }
        (out_seed / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
