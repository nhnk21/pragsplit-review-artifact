"""Zero-leakage PyTorch Dataset & Collator plugged cleanly into `src/data/`."""
from __future__ import annotations

import hashlib
import random
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from ..constants import (
    EMOTION_TO_IDX,
    IGNORE_INDEX,
    POLARITY_TO_IDX,
    PRAG_HEADS,
)
from ..data.dataset import (
    align_char_spans_to_offsets,
    align_char_spans_to_tokens_fallback,
    select_input_text_and_spans,
)


def tokenize_with_cue_mask(
    tokenizer: Any,
    text: str,
    char_spans: Sequence[Sequence[int]],
    cue_mask_flag: bool,
    max_length: int = 192,
) -> tuple[list[int], list[int], list[int], list[int], int]:
    """Tokenize `text` and align training-only `char_spans` for BOTH fast & slow (PhoBERT) tokenizers.

    Returns:
        input_ids: list[int]
        attention_mask: list[int]
        cue_token_mask: list[int] (binary 0/1 aligned to input_ids)
        cue_valid_token_mask: list[int] (1 for non-special content tokens, 0 for CLS/SEP/PAD)
        cue_has_span: int (1 iff cue_mask_flag is True AND >=1 token matched inside max_length)
    """
    is_fast = bool(getattr(tokenizer, "is_fast", False))
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    special_toks = set(getattr(tokenizer, "all_special_tokens", []) or [])

    if is_fast:
        try:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
                return_attention_mask=True,
            )
            input_ids = [int(x) for x in enc["input_ids"]]
            attention_mask = [int(x) for x in enc["attention_mask"]]
            offsets = enc["offset_mapping"]
            valid_tok_mask = [
                0 if (ts == 0 and te == 0) or (tid in special_ids) else 1
                for tid, (ts, te) in zip(input_ids, offsets)
            ]
            if cue_mask_flag and char_spans:
                cue_tok_mask = align_char_spans_to_offsets(offsets, char_spans)
                cue_tok_mask = [m * v for m, v in zip(cue_tok_mask, valid_tok_mask)]
                has_span = 1 if sum(cue_tok_mask) > 0 else 0
            else:
                cue_tok_mask = [0] * len(input_ids)
                has_span = 0
            return input_ids, attention_mask, cue_tok_mask, valid_tok_mask, has_span
        except (NotImplementedError, ValueError):
            # Fall through cleanly to slow-tokenizer aligner
            pass

    # Slow tokenizer path (e.g., vinai/phobert-base-v2 PhobertTokenizer using @@ BPE subwords)
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
    )
    input_ids = [int(x) for x in enc["input_ids"]]
    attention_mask = [int(x) for x in enc["attention_mask"]]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    valid_tok_mask = [
        0 if (tid in special_ids or tok in special_toks) else 1
        for tid, tok in zip(input_ids, tokens)
    ]

    if cue_mask_flag and char_spans:
        cue_tok_mask = align_char_spans_to_tokens_fallback(
            text=text,
            tokens=tokens,
            char_spans=char_spans,
            special_tokens=special_toks if special_toks else None,
        )
        cue_tok_mask = [m * v for m, v in zip(cue_tok_mask, valid_tok_mask)]
        has_span = 1 if sum(cue_tok_mask) > 0 else 0
    else:
        cue_tok_mask = [0] * len(input_ids)
        has_span = 0

    return input_ids, attention_mask, cue_tok_mask, valid_tok_mask, has_span


class ViPragSentDataset(Dataset):
    """PyTorch Dataset enforcing ZERO eval-time supervision leakage and ZERO y=0 surface imputation."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: Any,
        *,
        max_length: int = 192,
        use_phobert_segmented: bool = False,
        is_train: bool = False,
        include_rationale: bool = False,
        rationale_max_len: int = 96,
        literal_anchor: bool = False,
        shuffle_cue_spans: bool = False,
        shuffle_cue_seed: int = 17,
    ) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.use_phobert_segmented = bool(use_phobert_segmented)
        self.is_train = bool(is_train)
        self.include_rationale = bool(include_rationale and is_train and not literal_anchor)
        self.rationale_max_len = int(rationale_max_len)
        self.literal_anchor = bool(literal_anchor)
        self.shuffle_cue_spans = bool(shuffle_cue_spans and is_train and not literal_anchor)
        self.shuffle_cue_seed = int(shuffle_cue_seed)

        # Pre-tokenize deterministically once per dataset for fast remote GPU epochs
        self._items: list[dict[str, Any]] = [self._encode_one(rec) for rec in self.records]

    def _encode_one(self, rec: dict[str, Any]) -> dict[str, Any]:
        # Hard anti-leakage: select_input_text_and_spans strips spans whenever is_train=False
        text, char_spans, cue_flag = select_input_text_and_spans(
            rec,
            use_phobert_segmented=self.use_phobert_segmented,
            is_train=self.is_train and not self.literal_anchor,
        )
        input_ids, attention_mask, cue_tok_mask, cue_valid_mask, cue_has_span = tokenize_with_cue_mask(
            self.tokenizer,
            text,
            char_spans=char_spans if (self.is_train and not self.literal_anchor) else [],
            cue_mask_flag=cue_flag if (self.is_train and not self.literal_anchor) else False,
            max_length=self.max_length,
        )

        if self.shuffle_cue_spans and cue_has_span == 1:
            valid_pos = [idx for idx, v in enumerate(cue_valid_mask) if v == 1]
            orig_pos = [idx for idx, c in enumerate(cue_tok_mask) if c == 1]
            k = len(orig_pos)
            if 0 < k < len(valid_pos):
                orig_start = orig_pos[0]
                max_start_idx = len(valid_pos) - k
                cand = [s for s in range(max_start_idx + 1) if valid_pos[s] != orig_start]
                if not cand:
                    cand = list(range(max_start_idx + 1))
                digest = hashlib.md5(f"{self.shuffle_cue_seed}:{rec['example_id']}".encode("utf-8")).hexdigest()
                rng = random.Random(int(digest[:16], 16))
                chosen_start = rng.choice(cand)
                cue_tok_mask = [0] * len(input_ids)
                for pos in valid_pos[chosen_start : chosen_start + k]:
                    cue_tok_mask[pos] = 1

        item: dict[str, Any] = {
            "example_id": str(rec["example_id"]),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if self.literal_anchor:
            # Independent literal-sentiment anchor (UIT-VSFC / AIVIVN): supervises ONLY surface_polarity
            to = rec.get("train_only") or {}
            surf_str = to.get("surface_polarity")
            surf_id = (
                POLARITY_TO_IDX[surf_str]
                if (to.get("surface_polarity_mask", False) and surf_str in POLARITY_TO_IDX)
                else IGNORE_INDEX
            )
            item["surface_polarity"] = int(surf_id)
            return item

        # Main labels (for loss computation in train or metrics in eval — NEVER passed to model.forward!)
        lbls = rec.get("labels") or {}
        lmask = rec.get("label_mask") or {}

        prag_active = bool(lmask.get("pragmatic", True))
        prag_vals = [float(int(lbls[h])) if (prag_active and h in lbls) else -1.0 for h in PRAG_HEADS]
        prag_mask = [1.0 if v >= 0.0 else 0.0 for v in prag_vals]
        item["prag_labels"] = [max(0.0, v) for v in prag_vals]
        item["prag_mask"] = prag_mask

        pol_str = lbls.get("polarity_intended")
        pol_active = bool(lmask.get("polarity_intended", True))
        item["polarity_intended"] = (
            int(POLARITY_TO_IDX[pol_str]) if (pol_active and pol_str in POLARITY_TO_IDX) else IGNORE_INDEX
        )

        emo_str = lbls.get("emotion")
        emo_active = bool(lmask.get("emotion", True))
        item["emotion"] = (
            int(EMOTION_TO_IDX[emo_str]) if (emo_active and emo_str in EMOTION_TO_IDX) else IGNORE_INDEX
        )

        # Training-only supervision fields — NEVER attached when is_train=False!
        if self.is_train:
            item["cue_token_mask"] = cue_tok_mask
            item["cue_valid_token_mask"] = cue_valid_mask
            item["cue_has_span"] = int(cue_has_span)

            # STRICT ANTI-TAUTOLOGY: NEVER impute surface_polarity = polarity_intended on y=0!
            to = rec.get("train_only") or {}
            surf_str = to.get("surface_polarity")
            surf_ok = bool(to.get("surface_polarity_mask", False)) and (surf_str in POLARITY_TO_IDX)
            item["surface_polarity"] = int(POLARITY_TO_IDX[surf_str]) if surf_ok else IGNORE_INDEX

            if self.include_rationale:
                rat_text = str(to.get("teacher_rationale") or "")
                rat_ok = bool(to.get("teacher_rationale_mask", False)) and bool(rat_text.strip())
                if rat_ok:
                    rat_enc = self.tokenizer(
                        rat_text,
                        truncation=True,
                        max_length=self.rationale_max_len,
                        add_special_tokens=True,
                    )
                    rat_ids = [int(x) for x in rat_enc["input_ids"]]
                    if len(rat_ids) >= 2:
                        item["rationale_input_ids"] = rat_ids[:-1]
                        item["rationale_labels"] = rat_ids[1:]
                        item["rationale_mask"] = 1.0
                    else:
                        bos_id = int(getattr(self.tokenizer, "bos_token_id", None) or getattr(self.tokenizer, "cls_token_id", None) or 0)
                        item["rationale_input_ids"] = [bos_id]
                        item["rationale_labels"] = [IGNORE_INDEX]
                        item["rationale_mask"] = 0.0
                else:
                    bos_id = int(getattr(self.tokenizer, "bos_token_id", None) or getattr(self.tokenizer, "cls_token_id", None) or 0)
                    item["rationale_input_ids"] = [bos_id]
                    item["rationale_labels"] = [IGNORE_INDEX]
                    item["rationale_mask"] = 0.0

        return item

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


class ViPragSentCollator:
    """Dynamic padding collator preserving strict separation of eval vs train_only tensors."""

    def __init__(self, pad_token_id: int = 1) -> None:
        self.pad_token_id = int(pad_token_id if pad_token_id is not None else 0)

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)

        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(item["attention_mask"], dtype=torch.long)

        out: dict[str, Any] = {
            "example_ids": [x["example_id"] for x in batch],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if "prag_labels" in batch[0]:
            out["prag_labels"] = torch.tensor([x["prag_labels"] for x in batch], dtype=torch.float32)
            out["prag_mask"] = torch.tensor([x["prag_mask"] for x in batch], dtype=torch.float32)
        if "polarity_intended" in batch[0]:
            out["polarity_intended"] = torch.tensor([x["polarity_intended"] for x in batch], dtype=torch.long)
        if "emotion" in batch[0]:
            out["emotion"] = torch.tensor([x["emotion"] for x in batch], dtype=torch.long)
        if "surface_polarity" in batch[0]:
            out["surface_polarity"] = torch.tensor([x["surface_polarity"] for x in batch], dtype=torch.long)

        if "cue_token_mask" in batch[0]:
            cue_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
            cue_valid = torch.zeros((bsz, max_len), dtype=torch.float32)
            for i, item in enumerate(batch):
                seq_len = len(item["cue_token_mask"])
                cue_mask[i, :seq_len] = torch.tensor(item["cue_token_mask"], dtype=torch.float32)
                cue_valid[i, :seq_len] = torch.tensor(item["cue_valid_token_mask"], dtype=torch.float32)
            out["cue_token_mask"] = cue_mask
            out["cue_valid_token_mask"] = cue_valid
            out["cue_has_span"] = torch.tensor([x["cue_has_span"] for x in batch], dtype=torch.float32)

        if "rationale_input_ids" in batch[0]:
            max_r = max(len(x["rationale_input_ids"]) for x in batch)
            rat_in = torch.full((bsz, max_r), self.pad_token_id, dtype=torch.long)
            rat_attn = torch.zeros((bsz, max_r), dtype=torch.long)
            rat_lbl = torch.full((bsz, max_r), IGNORE_INDEX, dtype=torch.long)
            for i, item in enumerate(batch):
                rlen = len(item["rationale_input_ids"])
                rat_in[i, :rlen] = torch.tensor(item["rationale_input_ids"], dtype=torch.long)
                rat_attn[i, :rlen] = 1
                rat_lbl[i, :rlen] = torch.tensor(item["rationale_labels"], dtype=torch.long)
            out["rationale_input_ids"] = rat_in
            out["rationale_attention_mask"] = rat_attn
            out["rationale_labels"] = rat_lbl
            out["rationale_mask"] = torch.tensor([x["rationale_mask"] for x in batch], dtype=torch.float32)

        return out
