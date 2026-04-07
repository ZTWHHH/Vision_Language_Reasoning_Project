"""Scoring utilities for MCQ (A/B/C) and open-ended VQA."""

import math
import torch
import torch.nn.functional as F
from typing import Dict, Iterable, Optional

from .vqa_eval import compute_vqa_accuracy

CHOICE_LETTERS = ("A", "B", "C")


def _safe_float(value: float, fallback: float = 0.0) -> float:
    out = float(value)
    return out if math.isfinite(out) else float(fallback)


def resolve_abc_token_ids(tokenizer) -> Dict[str, int]:
    """Determine the correct token IDs for A, B, C scoring.

    Each candidate letter must encode to exactly one token (bare encoding).
    Single-step next-token scoring is only valid when the answer letter is
    a single token at the decision position.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizer

    Returns
    -------
    dict mapping letter -> token id, e.g. {"A": 32, "B": 33, "C": 34}

    Raises
    ------
    ValueError
        If any letter does not encode to a single bare token.
    """
    result = {}
    for letter in CHOICE_LETTERS:
        bare_ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(bare_ids) != 1:
            raise ValueError(
                f"Cannot resolve single bare token for {letter!r}: {bare_ids}. "
                f"Single-step next-token A/B/C scoring requires each candidate "
                f"to be a single token at the decision position."
            )
        result[letter] = bare_ids[0]

    return result


def score_abc(
    logits_at_decision: torch.Tensor,
    abc_token_ids: Dict[str, int],
    gold_letter: str,
) -> Dict:
    """Score A/B/C from logits at the answer decision position.

    Parameters
    ----------
    logits_at_decision : Tensor [vocab_size]
        Logits at the decision position.
    abc_token_ids : dict
        Mapping from letter to token id.
    gold_letter : str
        Ground-truth answer letter.

    Returns
    -------
    dict with keys: abc_logits, abc_logprobs_3way, pred_letter, correct,
                    top1_top2_margin, abc_token_ids

    Notes
    -----
    ``abc_logprobs_3way`` is normalized only across A/B/C candidates
    (3-way renormalization), not across the full vocabulary.
    """
    if logits_at_decision.ndim != 1:
        raise ValueError(
            f"logits_at_decision must be 1D [vocab_size], got {tuple(logits_at_decision.shape)}"
        )
    ids = [abc_token_ids[l] for l in CHOICE_LETTERS]
    abc_logits = logits_at_decision[ids].float()
    abc_logprobs_3way = F.log_softmax(abc_logits, dim=0)

    pred_idx = abc_logits.argmax().item()
    pred_letter = CHOICE_LETTERS[pred_idx]

    sorted_logits, _ = abc_logits.sort(descending=True)
    margin = _safe_float((sorted_logits[0] - sorted_logits[1]).item(), fallback=0.0)
    safe_abc_logits = [_safe_float(v, fallback=0.0) for v in abc_logits.tolist()]
    safe_abc_logprobs = [_safe_float(v, fallback=-1e9) for v in abc_logprobs_3way.tolist()]

    return {
        "abc_token_ids": {l: abc_token_ids[l] for l in CHOICE_LETTERS},
        "abc_logits": safe_abc_logits,
        # Keep legacy key for backward compatibility.
        "abc_logprobs": safe_abc_logprobs,
        "abc_logprobs_3way": safe_abc_logprobs,
        "pred_letter": pred_letter,
        "gold_letter": gold_letter,
        "correct": pred_letter == gold_letter,
        "top1_top2_margin": margin,
    }


def score_oe(
    logits_at_decision: torch.Tensor,
    response: str,
    gold_answer: Optional[str],
    answers: Optional[Iterable],
) -> Dict:
    """Score an open-ended VQA response with VQA-style soft accuracy.

    Accuracy follows the standard VQA convention:
    ``vqa_accuracy = min(match_count / 3, 1)``.
    """
    if logits_at_decision.ndim != 1:
        raise ValueError(
            f"logits_at_decision must be 1D [vocab_size], got {tuple(logits_at_decision.shape)}"
        )

    # Confidence proxy from full-vocabulary logits at decision position.
    top2 = torch.topk(logits_at_decision.float(), k=2).values
    margin = _safe_float((top2[0] - top2[1]).item(), fallback=0.0)

    vqa_accuracy, _ = compute_vqa_accuracy(response, answers)

    return {
        "response": response,
        "gold_answer": gold_answer,
        "vqa_accuracy": float(vqa_accuracy),
        "correct": bool(vqa_accuracy > 0.0),
        "top1_top2_margin": margin,
    }
