"""Baselines (B0 TF-IDF + LR) and 1-factor ablation condition factories (B1..P7)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..constants import POLARITY_LABELS, POLARITY_TO_IDX, PRAG_HEADS
from .pragsplit import PragSplitConfig


@dataclass
class TfidfBaselineConfig:
    word_ngram_range: tuple[int, int] = (1, 2)
    char_ngram_range: tuple[int, int] = (3, 5)
    max_word_features: int = 30000
    max_char_features: int = 50000
    min_df: int = 2
    C: float = 1.0
    max_iter: int = 1000
    seed: int = 17


class TfidfLogisticBaseline:
    """B0: Shallow Word (1-2) + Char (3-5) TF-IDF + Class-Balanced Logistic Regression.

    Mandatory anti-shortcut lexical baseline outputting probabilities in the exact
    same schema as neural PragSplit models.
    """

    def __init__(self, config: TfidfBaselineConfig | None = None) -> None:
        self.config = config or TfidfBaselineConfig()
        self.word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=self.config.word_ngram_range,
            max_features=self.config.max_word_features,
            min_df=self.config.min_df,
            sublinear_tf=True,
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.config.char_ngram_range,
            max_features=self.config.max_char_features,
            min_df=self.config.min_df,
            sublinear_tf=True,
        )
        self.prag_clfs: dict[str, LogisticRegression | None] = {}
        self.pol_clf: LogisticRegression | None = None
        self._fitted = False

    def _transform(self, texts: Sequence[str], fit: bool = False):
        if fit:
            xw = self.word_vec.fit_transform(texts)
            xc = self.char_vec.fit_transform(texts)
        else:
            xw = self.word_vec.transform(texts)
            xc = self.char_vec.transform(texts)
        return hstack([xw, xc]).tocsr()

    def fit(self, records: Sequence[dict[str, Any]], text_field: str = "text") -> "TfidfLogisticBaseline":
        texts = [str(r.get(text_field) or r["text"]) for r in records]
        X = self._transform(texts, fit=True)

        for head in PRAG_HEADS:
            y = np.asarray([int(r["labels"][head]) for r in records], dtype=np.int64)
            if len(np.unique(y)) < 2:
                self.prag_clfs[head] = None
                continue
            clf = LogisticRegression(
                C=self.config.C,
                class_weight="balanced",
                max_iter=self.config.max_iter,
                random_state=self.config.seed,
                solver="lbfgs",
            )
            clf.fit(X, y)
            self.prag_clfs[head] = clf

        y_pol = np.asarray(
            [POLARITY_TO_IDX[r["labels"]["polarity_intended"]] for r in records],
            dtype=np.int64,
        )
        if len(np.unique(y_pol)) >= 2:
            self.pol_clf = LogisticRegression(
                C=self.config.C,
                class_weight="balanced",
                max_iter=self.config.max_iter,
                random_state=self.config.seed,
                solver="lbfgs",
            )
            self.pol_clf.fit(X, y_pol)
        else:
            self.pol_clf = None

        self._fitted = True
        return self

    def predict_logits_and_probs(
        self,
        records: Sequence[dict[str, Any]],
        text_field: str = "text",
    ) -> dict[str, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("TfidfLogisticBaseline must be fitted before prediction.")
        texts = [str(r.get(text_field) or r["text"]) for r in records]
        X = self._transform(texts, fit=False)
        n = len(records)

        prag_probs = np.zeros((n, len(PRAG_HEADS)), dtype=np.float64)
        prag_logits = np.zeros((n, len(PRAG_HEADS)), dtype=np.float64)
        for j, head in enumerate(PRAG_HEADS):
            clf = self.prag_clfs.get(head)
            if clf is None:
                prag_probs[:, j] = 0.0
                prag_logits[:, j] = -10.0
            else:
                prag_probs[:, j] = clf.predict_proba(X)[:, 1]
                prag_logits[:, j] = clf.decision_function(X)

        pol_probs = np.full((n, len(POLARITY_LABELS)), 1.0 / len(POLARITY_LABELS), dtype=np.float64)
        pol_logits = np.zeros((n, len(POLARITY_LABELS)), dtype=np.float64)
        if self.pol_clf is not None:
            raw_p = self.pol_clf.predict_proba(X)
            raw_z = self.pol_clf.decision_function(X)
            for idx_col, cls_id in enumerate(self.pol_clf.classes_):
                pol_probs[:, int(cls_id)] = raw_p[:, idx_col]
                if raw_z.ndim == 2:
                    pol_logits[:, int(cls_id)] = raw_z[:, idx_col]
                else:
                    pol_logits[:, int(cls_id)] = raw_z if idx_col == 1 else -raw_z

        return {
            "prag_logits": prag_logits,
            "prag_probs": prag_probs,
            "polarity_logits": pol_logits,
            "polarity_probs": pol_probs,
        }


def build_condition_config(
    condition: str,
    backbone_name: str,
    *,
    single_task_head: str | None = None,
    gradient_checkpointing: bool = False,
    overrides: dict[str, Any] | None = None,
) -> tuple[PragSplitConfig, dict[str, Any]]:
    """Build exact PragSplitConfig + loss/training defaults for conditions B1..P7.

    Strict 1-factor ablation ladder:
    - B1: Single-task specialist encoder (one head at a time)
    - B2: Clean Equal-HPO Flat MTL (sqrt-BCE, clean tokenization, 0.01-grid dev thresholds)
    - B3: B2 + baseline 2-layer 128-d pooled GPT-4o-mini rationale decoder
    - P4: B2 + M4 (ASL + temperature scaling + EM prior-shift adjustment)
    - P5: P4 + M1 (Top-3-layer Functional Fork: Lexical vs Evaluative)
    - P6: P5 + M2 (Masked human cue_texts token-span supervision + evidence pooling)
    - P7: Full PragSplit (P6 + M3 Non-Circular Surface-vs-Intended Contrast + residual coupling)
    """
    cond = condition.upper()
    loss_cfg: dict[str, Any] = {
        "prag_loss_type": "asl",
        "lex_loss_type": None,
        "eval_loss_type": None,
        "asl_gamma_pos": 0.0,
        "asl_gamma_neg": 3.0,
        "asl_clip": 0.05,
        "lambda_lex": 1.0,
        "lambda_eval": 1.0,
        "lambda_pol": 1.0,
        "lambda_pol0": 0.25,
        "lambda_surf": 0.5,
        "lambda_cue": 0.5,
        "lambda_cooc_l2": 1e-2,
        "lambda_rat": 0.0,
        "pol_eval_nonneg_weight": 1.0,
        "use_aux_literal": False,
        "aux_ratio": 0.25,
        "use_temperature_scaling": True,
        "use_em_prior_shift": True,
    }

    if cond == "B1":
        if single_task_head is None:
            raise ValueError("Condition B1 requires `single_task_head` (one of PRAG_HEADS or 'polarity_intended').")
        is_pol = single_task_head == "polarity_intended"
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="B1",
            use_functional_fork=False,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=is_pol,
            use_emotion_head=False,
            single_task_head=single_task_head,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "sqrt_bce",
                "lambda_pol": 1.0 if is_pol else 0.0,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "use_temperature_scaling": False,
                "use_em_prior_shift": False,
            }
        )
    elif cond == "B1_ASL_POOLMID":
        # Matched single-task specialist: exact ASL + TokenAttentionPool + H_mid skip + dev-Platt
        # as PragSplit's lexical branch, trained strictly on one single head at a time.
        if single_task_head is None:
            raise ValueError("Condition B1_ASL_POOLMID requires `single_task_head` (one of PRAG_HEADS).")
        if single_task_head == "polarity_intended":
            raise ValueError("Condition B1_ASL_POOLMID is defined for pragmatic heads in PRAG_HEADS.")
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="B1_ASL_POOLMID",
            use_functional_fork=False,
            use_flat_per_head_attn=True,
            use_flat_mid_mix=True,
            fork_layers=3,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=False,
            use_emotion_head=False,
            single_task_head=single_task_head,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol": 0.0,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
                "use_temperature_scaling": True,
                "use_em_prior_shift": True,
            }
        )
    elif cond == "B2":
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="B2",
            use_functional_fork=False,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "sqrt_bce",
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "use_temperature_scaling": False,
                "use_em_prior_shift": False,
            }
        )
    elif cond == "B2_AUX_MATCHED":
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="B2_AUX_MATCHED",
            use_functional_fork=False,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_aux_surface_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "sqrt_bce",
                "lambda_pol0": 0.0,
                "lambda_surf": 0.5,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "use_aux_literal": True,
                "aux_ratio": 0.25,
                "use_temperature_scaling": False,
                "use_em_prior_shift": False,
            }
        )
    elif cond == "B3":
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="B3",
            use_functional_fork=False,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=True,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "sqrt_bce",
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "lambda_rat": 0.1,
                "use_temperature_scaling": False,
                "use_em_prior_shift": False,
            }
        )
    elif cond == "P4":
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4",
            use_functional_fork=False,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
            }
        )
    elif cond == "P5":
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P5",
            use_functional_fork=True,
            fork_layers=2,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
            }
        )
    elif cond == "P6":
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P6",
            use_functional_fork=True,
            fork_layers=2,
            use_cue_grounding=True,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 0.0,
            }
        )
    elif cond == "P7_MASKED_ONLY":
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P7_MASKED_ONLY",
            use_functional_fork=True,
            fork_layers=2,
            use_cue_grounding=True,
            use_surface_contrast=True,
            use_residual_coupling=True,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lambda_pol0": 0.25,
                "lambda_surf": 0.5,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 1e-2,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P7":
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P7",
            use_functional_fork=True,
            fork_layers=2,
            use_cue_grounding=True,
            use_surface_contrast=True,
            use_residual_coupling=True,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lambda_pol0": 0.25,
                "lambda_surf": 0.5,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 1e-2,
                "use_aux_literal": True,
                "aux_ratio": 0.25,
            }
        )
    elif cond == "P4_V2":
        # M4_v2 (protocol specification_v2): Per-branch loss matching (sqrt_bce Lex-2 + ASL Eval-4)
        # + anti-shortcut polarity weighting (w_eval_nonneg=2.0) — zero aux_literal!
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4_V2",
            use_functional_fork=False,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P5_V2":
        # P4_V2 + M1_v2: Deeper Functional Fork (fork_layers=3) + eval_shared_grad_scale=0.5
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P5_V2",
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=0.5,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P6_V2":
        # P5_V2 + M2_v2: Masked human cue_texts span grounding detached below eval_layers (cue_dropout=0.2)
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P6_V2",
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=0.5,
            use_cue_grounding=True,
            cue_dropout=0.2,
            detach_aux_below_eval_fork=True,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P6_V2_NO_GSCALE":
        # Exact 1-factor ablation of P6_V2: identical top-3 fork, ASL, PoolMid, and +Cue,
        # changing ONLY eval_shared_grad_scale from 0.5 -> 1.0 (no trunk gradient damping).
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P6_V2_NO_GSCALE",
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=1.0,
            use_cue_grounding=True,
            cue_dropout=0.2,
            detach_aux_below_eval_fork=True,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P7_V2":
        # P6_V2 + M3_v2: Zero-init residual-gated masked surface-vs-intended contrast (full 2D heads, zero aux_literal!)
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P7_V2",
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=0.5,
            use_cue_grounding=True,
            cue_dropout=0.2,
            detach_aux_below_eval_fork=True,
            use_surface_contrast=True,
            use_residual_coupling=True,
            use_gated_residual_m3=True,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.25,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 1e-2,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P4_CAP":
        # Capacity-matched flat control: P4_V2 + 3 extra stacked transformer layers (+21.3M) + per-head attn, NO fork
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4_CAP",
            use_functional_fork=False,
            extra_flat_layers=3,
            use_flat_per_head_attn=True,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P4_PAR":
        # Parallel-branch unforked capacity control: exact same 3-layer parallel branches & depth-12
        # as P5_V2, averaged into one shared representation feeding all 6 pragmatic heads + polarity.
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4_PAR",
            use_functional_fork=False,
            use_parallel_unforked=True,
            fork_layers=3,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=1.0,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P4_FLAT_POOL_MID":
        # Depth-12 flat control WITH per-head TokenAttentionPool + H_mid skip mixing (no fork, no eta=0.5).
        # Isolates whether pooling + mid-layer skip alone recovers Lex-2 without branch decoupling.
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4_FLAT_POOL_MID",
            use_functional_fork=False,
            use_flat_per_head_attn=True,
            use_flat_mid_mix=True,
            fork_layers=3,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P4_PAR_ASYM":
        # Broken-symmetry parallel unforked capacity control WITH matched per-head TokenAttentionPool
        # + H_mid skip mixing + distinct randomly initialized residual projections + learned input gate.
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4_PAR_ASYM",
            use_functional_fork=False,
            use_parallel_unforked=True,
            use_parallel_asym=True,
            use_flat_mid_mix=True,
            fork_layers=3,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=1.0,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P4_ADAPTER":
        # Lightweight branch adapter control (PALs/Houlsby style): shared 12-layer trunk + parallel
        # bottleneck adapters (r=64, zero-init residual, ~2.4M extra params) for Lex-2 vs Eval-4+Pol.
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4_ADAPTER",
            use_functional_fork=False,
            use_branch_adapters=True,
            fork_layers=3,
            adapter_bottleneck_dim=64,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=0.5,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P4_ADAPTER_CUE":
        # Lightweight Branch-Adapter + Cue: P4_ADAPTER (shared 12-layer trunk + r=64 parallel
        # bottleneck adapters) + detached training-only human cue-span grounding (lambda_cue=0.5).
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4_ADAPTER_CUE",
            use_functional_fork=False,
            use_branch_adapters=True,
            fork_layers=3,
            adapter_bottleneck_dim=64,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=0.5,
            use_cue_grounding=True,
            cue_dropout=0.2,
            detach_aux_below_eval_fork=True,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P6_V2_NO_GSCALE":
        # Exact 1-factor ablation of P6_V2: identical top-3 fork, ASL, PoolMid, and +Cue,
        # changing ONLY eval_shared_grad_scale from 0.5 -> 1.0 (no trunk gradient damping).
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P6_V2_NO_GSCALE",
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=1.0,
            use_cue_grounding=True,
            cue_dropout=0.2,
            detach_aux_below_eval_fork=True,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond in ("P5_RAND", "P5_RAND_R1", "P5_RAND_R2", "P5_RAND_R3"):
        # Random 4-vs-2 fork controls (3 distinct random partitions, exact P5_V2 3-layer fork)
        # PRAG_HEADS index map: 0=implicit, 1=sarcasm, 2=irony, 3=idiom, 4=code_switch, 5=mocking
        if cond in ("P5_RAND", "P5_RAND_R1"):
            ba, bb = (2, 5), (0, 1, 4, 3)  # {irony, mocking} vs {implicit, sarcasm, code_switch, idiom}
        elif cond == "P5_RAND_R2":
            ba, bb = (0, 4), (1, 2, 5, 3)  # {implicit, code_switch} vs {sarcasm, irony, mocking, idiom}
        else:
            ba, bb = (1, 3), (0, 2, 4, 5)  # {sarcasm, idiom} vs {implicit, irony, code_switch, mocking}
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition=cond,
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=0.5,
            branch_a_indices=ba,
            branch_b_indices=bb,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond in ("SYM_FORK_SEMANTIC", "SYM_FORK_RAND1"):
        # Fully symmetric fork controls: BOTH branches have identical top-3 cloned layers,
        # identical H_mid skip mixing, identical per-head TokenAttentionPool + Linear(D, 1),
        # and identical eta=1.0 shared-trunk gradient scaling. They differ ONLY in head partition!
        if cond == "SYM_FORK_SEMANTIC":
            ba, bb = (3, 4), (0, 1, 2, 5)  # {idiom, code_switch} vs {implicit, sarcasm, irony, mocking}
        else:
            ba, bb = (2, 5), (0, 1, 4, 3)  # {irony, mocking} vs {implicit, sarcasm, code_switch, idiom}
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition=cond,
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            use_symmetric_branches=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=1.0,
            branch_a_indices=ba,
            branch_b_indices=bb,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P5_RAT":
        # Unconfounded M2 vs Pooled-Rationale control: P5_V2 + 128-d pooled GPT-4o-mini rationale decoder
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P5_RAT",
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=0.5,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=True,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "lambda_rat": 0.1,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P5_NO_GSCALE":
        # M1 gradient-scaling isolation: exact P5_V2 3-layer functional fork with eta=1.0 (no 0.5 scaling)
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P5_NO_GSCALE",
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=1.0,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
            }
        )
    elif cond == "P6_SHUF":
        # Shuffled-cue supervision control: exact P6_V2 trained with deterministic length-matched shifted spans
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P6_SHUF",
            use_functional_fork=True,
            fork_layers=3,
            use_lexical_mid_mix=True,
            lex_shared_grad_scale=1.0,
            eval_shared_grad_scale=0.5,
            use_cue_grounding=True,
            cue_dropout=0.2,
            detach_aux_below_eval_fork=True,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.5,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
                "shuffle_cue_spans": True,
            }
        )
    elif cond == "B2_PCGRAD":
        # Gradient-surgery MTL baseline (Yu et al., 2020): 3-group PCGrad on flat B2 (sqrt_bce)
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="B2_PCGRAD",
            use_functional_fork=False,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "sqrt_bce",
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "use_temperature_scaling": False,
                "use_em_prior_shift": False,
                "use_pcgrad": True,
            }
        )
    elif cond == "P4_PCGRAD":
        # Gradient-surgery MTL baseline (Yu et al., 2020): 3-group PCGrad on flat P4_V2 (+M4)
        model_cfg = PragSplitConfig(
            backbone_name=backbone_name,
            condition="P4_PCGRAD",
            use_functional_fork=False,
            use_cue_grounding=False,
            use_surface_contrast=False,
            use_residual_coupling=False,
            use_polarity_head=True,
            use_emotion_head=False,
            use_rationale_decoder=False,
            gradient_checkpointing=gradient_checkpointing,
        )
        loss_cfg.update(
            {
                "prag_loss_type": "asl",
                "lex_loss_type": "asl",
                "eval_loss_type": "asl",
                "asl_gamma_neg": 3.0,
                "asl_clip": 0.05,
                "lambda_pol0": 0.0,
                "lambda_surf": 0.0,
                "lambda_cue": 0.0,
                "lambda_cooc_l2": 0.0,
                "pol_eval_nonneg_weight": 2.0,
                "use_aux_literal": False,
                "aux_ratio": 0.0,
                "use_pcgrad": True,
            }
        )
    else:
        raise ValueError(
            f"Unknown condition '{condition}'. Expected one of B1, B1_ASL_POOLMID, B2, B2_AUX_MATCHED, B3, "
            "P4, P5, P6, P7_MASKED_ONLY, P7, P4_V2, P5_V2, P6_V2, P7_V2, P4_CAP, P5_RAND, P5_RAT, "
            "P5_NO_GSCALE, P6_V2_NO_GSCALE, P6_SHUF, B2_PCGRAD, P4_PCGRAD, P4_PAR, P4_PAR_ASYM, P4_FLAT_POOL_MID, "
            "P4_ADAPTER, P4_ADAPTER_CUE, SYM_FORK_SEMANTIC, SYM_FORK_RAND1."
        )

    if overrides:
        for k, v in overrides.items():
            if hasattr(model_cfg, k):
                setattr(model_cfg, k, v)
            elif k in loss_cfg:
                loss_cfg[k] = v

    return model_cfg, loss_cfg
