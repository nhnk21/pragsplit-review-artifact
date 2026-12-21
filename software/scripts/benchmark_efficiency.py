#!/usr/bin/env python3
"""Exact Post-Fork Parameter, Scale-Ratio, Peak Training VRAM, bs=64 Throughput, and
Clean batch=1 Latency (p50/p95 ms, separating tokenize vs encoder forward vs 7B LLM generation)
Across All 4 Encoder Backbones and Open-Weight 7B LLMs on Identical Hardware and Inputs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, XLMRobertaConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import PRAG_HEADS
from src.eval.run_local_llm import build_chat_messages
from src.models.baselines import build_condition_config
from src.models.losses import PragSplitLoss
from src.models.pragsplit import PragSplitModel

BACKBONES = [
    ("phobert_base_v2", "vinai/phobert-base-v2", True, 16, False),
    ("visobert", "uitnlp/visobert", False, 16, False),
    ("mdeberta_v3_base", "microsoft/mdeberta-v3-base", False, 16, False),
    ("xlm_roberta_large", "FacebookAI/xlm-roberta-large", False, 8, True),
]

QWEN_7B_PARAMS = 7_615_616_512
VISTRAL_7B_PARAMS = 7_241_732_096


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _collate_eval(tok_seqs: list[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_l = max(len(s) for s in tok_seqs)
    bs = len(tok_seqs)
    ids = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bs, max_l), dtype=torch.long, device=device)
    for i, s in enumerate(tok_seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, : len(s)] = 1
    return ids, mask


def _pct_stats(vals_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(vals_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _benchmark_encoder_bs1(
    model: PragSplitModel,
    tok: Any,
    sample_texts: list[str],
    device: torch.device,
    n_warmup: int = 10,
) -> dict[str, Any]:
    model.eval()
    tok_times: list[float] = []
    fwd_times: list[float] = []
    e2e_times: list[float] = []

    with torch.inference_mode():
        # Warmup
        for t in sample_texts[:n_warmup]:
            enc = tok(t, truncation=True, max_length=192, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(input_ids=ids, attention_mask=mask)
        if device.type == "cuda":
            torch.cuda.synchronize()

        for t in sample_texts:
            t_e2e0 = time.perf_counter()
            enc = tok(t, truncation=True, max_length=192, return_tensors="pt")
            t_tok1 = time.perf_counter()
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_fwd0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(input_ids=ids, attention_mask=mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_end = time.perf_counter()

            tok_times.append((t_tok1 - t_e2e0) * 1000.0)
            fwd_times.append((t_end - t_fwd0) * 1000.0)
            e2e_times.append((t_end - t_e2e0) * 1000.0)

    return {
        "n_samples": len(sample_texts),
        "tokenize": _pct_stats(tok_times),
        "forward": _pct_stats(fwd_times),
        "end_to_end": _pct_stats(e2e_times),
    }


def _resolve_exemplar_texts(
    prompt_cfg: dict[str, Any],
    modes: list[str],
    exemplar_source_jsonl: Path | None,
) -> dict[str, str] | None:
    """Hydrate ID-only eight-shot exemplars from local reconstructed train.jsonl when needed."""
    if "eight_shot" not in modes:
        return None
    spec = prompt_cfg.get("eight_shot") or {}
    exemplars = spec.get("exemplars") or []
    needs_hydration = any("text" not in ex for ex in exemplars)
    if not needs_hydration:
        return None
    if exemplar_source_jsonl is None:
        raise ValueError(
            "eight_shot prompt config stores ID-only exemplars; pass --exemplar-source-jsonl "
            "pointing to reconstructed v1/train.jsonl to hydrate exemplar texts locally."
        )
    try:
        from src.eval.run_local_llm import hydrate_exemplar_texts
        return hydrate_exemplar_texts(prompt_cfg, exemplar_source_jsonl)
    except ImportError:
        needed = {str(ex["example_id"]) for ex in exemplars if "example_id" in ex}
        out: dict[str, str] = {}
        with open(exemplar_source_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                eid = str(row.get("example_id", ""))
                if eid in needed:
                    out[eid] = str(row["text"])
        missing = sorted(needed - set(out.keys()))
        if missing:
            raise ValueError(f"Missing exemplar IDs in {exemplar_source_jsonl}: {missing}")
        return out


def _benchmark_llm_bs1(
    model_key: str,
    model_path: str,
    prompt_cfg: dict[str, Any],
    sample_texts: list[str],
    modes: list[str],
    device: torch.device,
    max_new_tokens: int = 96,
    n_warmup: int = 3,
    exemplar_texts: dict[str, str] | None = None,
) -> dict[str, Any]:
    print(f"=== Benchmarking 7B LLM {model_key} ({model_path}) batch=1 ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters()))

    mode_res: dict[str, Any] = {}
    for mode in modes:
        rendered: list[str] = []
        for text in sample_texts:
            if exemplar_texts is not None:
                msgs = build_chat_messages(prompt_cfg, mode=mode, text=text, exemplar_texts=exemplar_texts)
            else:
                msgs = build_chat_messages(prompt_cfg, mode=mode, text=text)
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "{"
            rendered.append(p_str)

        tok_times: list[float] = []
        gen_times: list[float] = []
        e2e_times: list[float] = []
        new_tok_counts: list[int] = []

        with torch.inference_mode():
            for p_str in rendered[:n_warmup]:
                enc = tok(p_str, return_tensors="pt", truncation=True, max_length=3584).to(model.device)
                _ = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()

            for p_str in rendered:
                t0 = time.perf_counter()
                enc_cpu = tok(p_str, return_tensors="pt", truncation=True, max_length=3584)
                t_tok1 = time.perf_counter()
                enc = {k: v.to(model.device) for k, v in enc_cpu.items()}
                in_len = int(enc["input_ids"].shape[1])
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_gen0 = time.perf_counter()
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_end = time.perf_counter()

                n_new = int(gen.shape[1] - in_len)
                tok_times.append((t_tok1 - t0) * 1000.0)
                gen_times.append((t_end - t_gen0) * 1000.0)
                e2e_times.append((t_end - t0) * 1000.0)
                new_tok_counts.append(n_new)

        mean_gen_s = float(np.mean(gen_times)) / 1000.0
        mean_new = float(np.mean(new_tok_counts))
        mode_res[mode] = {
            "n_samples": len(sample_texts),
            "tokenize": _pct_stats(tok_times),
            "generate": _pct_stats(gen_times),
            "end_to_end": _pct_stats(e2e_times),
            "mean_new_tokens": round(mean_new, 1),
            "gen_tokens_per_sec": round(mean_new / max(mean_gen_s, 1e-6), 1),
        }
        print(
            f"  {model_key} [{mode}] bs=1: tok p50={mode_res[mode]['tokenize']['p50_ms']}ms | "
            f"gen p50={mode_res[mode]['generate']['p50_ms']}ms (p95={mode_res[mode]['generate']['p95_ms']}ms) | "
            f"e2e p50={mode_res[mode]['end_to_end']['p50_ms']}ms ({mode_res[mode]['mean_new_tokens']} tok)",
            flush=True,
        )

    peak_vram_gib = round(float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "params_total": n_params,
        "params_millions": round(n_params / 1e6, 2),
        "peak_infer_vram_gib": peak_vram_gib,
        "modes": mode_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Efficiency & batch=1 latency benchmark across encoders and 7B LLMs.")
    ap.add_argument("--v1-test", type=Path, default=REPO_ROOT / "data_heldout/tier4_v1_test/v1_test_full.jsonl")
    ap.add_argument("--prompt-config", type=Path, default=REPO_ROOT / "configs/llm_prompts/vi_pragmatic_prompts_v2.json")
    ap.add_argument(
        "--exemplar-source-jsonl",
        type=Path,
        default=None,
        help="Path to locally reconstructed v1/train.jsonl to hydrate ID-only eight-shot exemplars.",
    )
    ap.add_argument("--bs1-encoder-samples", type=int, default=100)
    ap.add_argument("--bs1-llm-samples", type=int, default=30)
    ap.add_argument("--bench-llms", action="store_true", default=False)
    ap.add_argument("--qwen-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--vistral-model", type=str, default="")
    ap.add_argument("--llm-modes", nargs="+", default=["zero_shot", "eight_shot"])
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "runs_controls/all_4backbones_efficiency.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = _read_jsonl(args.v1_test)
    sample_idx = np.linspace(0, len(recs) - 1, min(args.bs1_encoder_samples, len(recs)), dtype=int).tolist()
    llm_sample_idx = sample_idx[: min(args.bs1_llm_samples, len(sample_idx))]

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "n_v1_test": len(recs),
        "bs1_encoder_samples": len(sample_idx),
        "bs1_llm_samples": len(llm_sample_idx),
        "llm_refs": {
            "qwen25_7b_params": QWEN_7B_PARAMS,
            "vistral_7b_params": VISTRAL_7B_PARAMS,
        },
        "backbones": {},
        "llms_bs1": {},
    }

    for bb_key, bb_name, use_phobert, train_bs, grad_ckpt in BACKBONES:
        if bb_key == "visobert" and not Path(bb_name).exists():
            bb_name = "uitnlp/visobert"
        print(f"=== Benchmarking {bb_key} ({bb_name}) ===", flush=True)
        bb_cfg_override = None
        if bb_key == "xlm_roberta_large":
            try:
                tok = AutoTokenizer.from_pretrained(bb_name)
            except Exception:
                tok = AutoTokenizer.from_pretrained("microsoft/mdeberta-v3-base")
                bb_cfg_override = XLMRobertaConfig(
                    vocab_size=250002,
                    hidden_size=1024,
                    num_hidden_layers=24,
                    num_attention_heads=16,
                    intermediate_size=4096,
                    max_position_embeddings=514,
                    type_vocab_size=1,
                    layer_norm_eps=1e-5,
                )
        else:
            tok = AutoTokenizer.from_pretrained(bb_name)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1
        texts = [
            (r.get("text_phobert") or r.get("text") or "") if use_phobert else (r.get("text") or "")
            for r in recs
        ]
        sample_texts = [texts[i] for i in sample_idx]
        tok_seqs = [tok(t, truncation=True, max_length=192)["input_ids"] for t in texts]
        eval_batches = [_collate_eval(tok_seqs[i : i + 64], pad_id, device) for i in range(0, len(tok_seqs), 64)]

        bb_res: dict[str, Any] = {}
        if bb_key == "phobert_base_v2":
            candidate_conds = ("B2", "P4_CAP", "P4_PAR", "P4_ADAPTER", "P5_V2", "P6_V2")
        elif bb_key == "mdeberta_v3_base":
            candidate_conds = ("B2", "P4_PAR", "P4_ADAPTER", "P5_V2", "P6_V2")
        else:
            candidate_conds = ("B2", "P6_V2")
        for cond in candidate_conds:
            try:
                mcfg, lcfg = build_condition_config(cond, bb_name, gradient_checkpointing=grad_ckpt)
            except ValueError:
                continue
            model = PragSplitModel(mcfg, backbone_config=bb_cfg_override).to(device)
            n_params = int(sum(p.numel() for p in model.parameters()))
            n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

            # 1. Inference throughput benchmark (bf16, bs=64)
            model.eval()
            with torch.inference_mode():
                for ids, mask in eval_batches[:3]:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        _ = model(input_ids=ids, attention_mask=mask)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    for ids, mask in eval_batches:
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            _ = model(input_ids=ids, attention_mask=mask)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
            mean_infer_s = float(np.mean(times))

            # 2. Clean batch=1 latency benchmark (p50/p95 ms, tokenize vs forward vs e2e)
            bs1_stats = _benchmark_encoder_bs1(model, tok, sample_texts, device)

            # 3. Peak training VRAM benchmark (bf16, real forward+backward+AdamW)
            model.train()
            loss_fn = PragSplitLoss(
                prag_loss_type=lcfg["prag_loss_type"],
                lex_loss_type=lcfg.get("lex_loss_type"),
                eval_loss_type=lcfg.get("eval_loss_type"),
                lambda_cue=lcfg["lambda_cue"],
                lambda_pol=lcfg["lambda_pol"],
                pol_eval_nonneg_weight=float(lcfg.get("pol_eval_nonneg_weight", 1.0)),
            )
            opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
            train_ids, train_mask = _collate_eval(tok_seqs[:train_bs], pad_id, device)
            bs_t, seq_t = train_ids.shape
            dummy_batch = {
                "input_ids": train_ids,
                "attention_mask": train_mask,
                "prag_labels": torch.zeros((bs_t, len(PRAG_HEADS)), device=device),
                "prag_mask": torch.ones((bs_t, len(PRAG_HEADS)), device=device),
                "polarity_intended": torch.zeros((bs_t,), dtype=torch.long, device=device),
                "cue_token_mask": torch.zeros((bs_t, seq_t), device=device),
                "cue_has_span": torch.ones((bs_t,), device=device),
                "cue_valid_token_mask": train_mask.float(),
            }
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(input_ids=train_ids, attention_mask=train_mask)
                    loss, _ = loss_fn(out, dummy_batch, model=model)
                loss.backward()
                opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak_vram_gib = round(float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3), 2)
            else:
                peak_vram_gib = 0.0

            bb_res[cond] = {
                "params_total": n_params,
                "params_millions": round(n_params / 1e6, 2),
                "params_trainable": n_trainable,
                "ratio_vs_qwen7b": round(QWEN_7B_PARAMS / n_params, 1),
                "ratio_vs_vistral7b": round(VISTRAL_7B_PARAMS / n_params, 1),
                "v1_test_infer_sec": round(mean_infer_s, 3),
                "rows_per_sec": round(len(recs) / max(mean_infer_s, 1e-6), 1),
                "ms_per_row": round((mean_infer_s * 1000.0) / len(recs), 3),
                "bs1_latency": bs1_stats,
                "train_micro_bs": train_bs,
                "grad_checkpointing": grad_ckpt,
                "peak_train_vram_gib": peak_vram_gib,
            }
            print(
                f"  {bb_key} {cond}: {bb_res[cond]['params_millions']}M | "
                f"bs64={bb_res[cond]['rows_per_sec']} rows/s | "
                f"bs1 tok={bs1_stats['tokenize']['p50_ms']}ms fwd={bs1_stats['forward']['p50_ms']}/{bs1_stats['forward']['p95_ms']}ms "
                f"e2e={bs1_stats['end_to_end']['p50_ms']}/{bs1_stats['end_to_end']['p95_ms']}ms | "
                f"{peak_vram_gib} GiB",
                flush=True,
            )
            del opt, model, loss_fn
            if device.type == "cuda":
                torch.cuda.empty_cache()

        base_p = bb_res["B2"]["params_total"]
        for cond in bb_res:
            bb_res[cond]["delta_params_millions"] = round((bb_res[cond]["params_total"] - base_p) / 1e6, 2)
            bb_res[cond]["overhead_pct_vs_b2"] = round(((bb_res[cond]["params_total"] - base_p) / base_p) * 100.0, 2)
        results["backbones"][bb_key] = bb_res

    if args.bench_llms:
        prompt_cfg = json.loads(args.prompt_config.read_text(encoding="utf-8"))
        exemplar_texts = _resolve_exemplar_texts(prompt_cfg, args.llm_modes, args.exemplar_source_jsonl)
        llm_texts = [(recs[i].get("text") or "") for i in llm_sample_idx]
        if args.qwen_model:
            results["llms_bs1"]["qwen25_7b_instruct"] = _benchmark_llm_bs1(
                "qwen25_7b_instruct",
                args.qwen_model,
                prompt_cfg,
                llm_texts,
                args.llm_modes,
                device,
                exemplar_texts=exemplar_texts,
            )
        if args.vistral_model:
            results["llms_bs1"]["vistral_7b_chat"] = _benchmark_llm_bs1(
                "vistral_7b_chat",
                args.vistral_model,
                prompt_cfg,
                llm_texts,
                args.llm_modes,
                device,
                exemplar_texts=exemplar_texts,
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
