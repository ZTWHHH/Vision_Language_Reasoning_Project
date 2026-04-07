"""Standalone intervention experiment runner.

Loads the model once, iterates over a dataset split, installs hooks per
experiment config, scores A/B/C at the decision position, and computes
all metrics from the plan (Section IX Part C).

Usage::

    python -m mmeval.interpretability.intervention_runner \
        --model Qwen/Qwen2.5-VL-7B-Instruct \
        --dataset /path/to/v1_7frames.json \
        --split_file /path/to/v1_7frames_split.json \
        --split tuning \
        --output_dir /path/to/results \
        --gpu 0
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
)
from qwen_vl_utils import process_vision_info

from .scorer import CHOICE_LETTERS, resolve_abc_token_ids, score_abc
from .visual_token_mapper import QwenVLVisualTokenMapper
from .intervention import (
    HookHandles,
    InterventionConfig,
    InterventionTarget,
    install_hooks,
)


# -------------------------------------------------------------------------
# Gold-letter extraction  [M4]
# -------------------------------------------------------------------------

_GOLD_LETTER_RE = re.compile(r"^\s*([ABC])(?:[.)\]:\s,]|$)", re.IGNORECASE)


def extract_gold_letter(sample: dict) -> str:
    """Extract a validated A/B/C gold letter from a sample.

    Checks ``answer`` first, then ``label``.  Accepts formats where A/B/C
    appears as a leading choice letter: ``"A"``, ``" b "``, ``"B. Yes"``,
    ``"C)"``.  Rejects strings where A/B/C only appears mid-word (e.g.
    ``"CABBAGE"`` would NOT match).

    Raises ``ValueError`` if no valid letter can be extracted.
    """
    raw = sample.get("answer", sample.get("label"))
    if raw is None:
        raise ValueError(
            f"Sample has no 'answer' or 'label' field "
            f"(id={sample.get('id')}, batch_id={sample.get('batch_id')})"
        )
    text = str(raw).strip()
    m = _GOLD_LETTER_RE.match(text)
    if m is None:
        raise ValueError(
            f"Cannot extract leading A/B/C from gold answer {raw!r} "
            f"(id={sample.get('id')})"
        )
    return m.group(1).upper()


# -------------------------------------------------------------------------
# Semantic helpers
# -------------------------------------------------------------------------

_SAME_PATTERNS = re.compile(r"\b(same|yes)\b", re.IGNORECASE)
_NOT_SAME_PATTERNS = re.compile(r"\bno\b|^no,", re.IGNORECASE)


_CHOICE_ENTRY_RE = re.compile(r"^([A-C])\.\s*(.*)$", re.DOTALL)


def _choice_map(sample: dict) -> Dict[str, str]:
    """Map A/B/C -> choice text using the structured ``choices`` field.

    Parses each entry with a regex so it tolerates minor format variations
    (e.g. ``"A. text"`` vs ``"A.text"``).  Raises ``ValueError`` if an
    entry cannot be parsed.
    """
    cmap = {}
    for entry in sample["choices"]:
        m = _CHOICE_ENTRY_RE.match(entry.strip())
        if m is None:
            raise ValueError(
                f"Cannot parse choice entry {entry!r} "
                f"(expected 'X. text' format, id={sample.get('id')})"
            )
        cmap[m.group(1)] = m.group(2)
    return cmap


def _classify_choice_text(text: str) -> str:
    """Classify a single choice text as 'same' or 'not_same'.

    Uses word-boundary-aware patterns.  Raises if neither pattern matches.
    """
    lo = text.strip()
    if _NOT_SAME_PATTERNS.search(lo):
        return "not_same"
    if _SAME_PATTERNS.search(lo):
        return "same"
    raise ValueError(
        f"Cannot classify choice text as same/not_same: {text!r}"
    )


def _pred_semantic(sample: dict, pred_letter: str) -> str:
    """Return 'same' or 'not_same' for a predicted letter."""
    cmap = _choice_map(sample)
    text = cmap.get(pred_letter, "")
    return _classify_choice_text(text)


def _gold_semantic(sample: dict) -> str:
    letter = extract_gold_letter(sample)
    return _pred_semantic(sample, letter)


def _conserve_status(sample: dict) -> str:
    return "conserve" if _gold_semantic(sample) == "same" else "non_conserve"


# -------------------------------------------------------------------------
# .pt file resolution  [M2]
# -------------------------------------------------------------------------

_manifest_cache: Dict[str, Dict[int, str]] = {}


def _load_manifest_index(attn_dir: str) -> Dict[int, str]:
    """Build eval_id -> .pt filename mapping from manifest.csv (cached)."""
    if attn_dir in _manifest_cache:
        return _manifest_cache[attn_dir]
    manifest_path = os.path.join(attn_dir, "manifest.csv")
    index: Dict[int, str] = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, newline="") as f:
            for row in csv.DictReader(f):
                eid = int(row["eval_id"])
                fname = row.get("filename", f"{eid:06d}.pt")
                index[eid] = fname
    _manifest_cache[attn_dir] = index
    return index


def _resolve_attn_pt_path(attn_dir: str, sample_idx: int) -> str:
    """Resolve the .pt attention file path for a given dataset index.

    Strategy:
    1. Look up ``manifest.csv`` for authoritative eval_id -> filename mapping.
    2. Fall back to zero-padded (``000042.pt``) then unpadded (``42.pt``).

    Raises ``FileNotFoundError`` if the file does not exist.
    """
    manifest = _load_manifest_index(attn_dir)
    if sample_idx in manifest:
        path = os.path.join(attn_dir, manifest[sample_idx])
        if os.path.exists(path):
            return path
    path = os.path.join(attn_dir, f"{sample_idx:06d}.pt")
    if os.path.exists(path):
        return path
    alt = os.path.join(attn_dir, f"{sample_idx}.pt")
    if os.path.exists(alt):
        return alt
    raise FileNotFoundError(
        f"Attention .pt file not found for sample_idx={sample_idx}. "
        f"Tried manifest lookup, {path}, {alt}"
    )


# -------------------------------------------------------------------------
# Metrics computation  [M3 refactored]
# -------------------------------------------------------------------------

def compute_metrics(records: List[dict]) -> dict:
    """Compute all required metrics from a list of per-sample result dicts.

    Metrics include:
    - ``direction_acc_conditional``: among samples where BOTH gold and pred
      are not_same, fraction with correct direction (pred_letter == gold_letter).
    - ``not_same_precision``: among all pred not_same, fraction where gold
      is also not_same.
    - The legacy ``direction_acc`` (pred_not_same denominator) is kept for
      backward compatibility but is NOT the primary direction metric.
    """
    n = len(records)
    if n == 0:
        return {}

    acc = sum(r["correct"] for r in records) / n

    conserve = [r for r in records if r["conserve_status"] == "conserve"]
    non_conserve = [r for r in records if r["conserve_status"] == "non_conserve"]

    acc_conserve = sum(r["correct"] for r in conserve) / max(len(conserve), 1)
    acc_non_conserve = sum(r["correct"] for r in non_conserve) / max(len(non_conserve), 1)

    sem_acc = sum(r["pred_semantic"] == r["gold_semantic"] for r in records) / n

    # not-same recall: among gold not-same, fraction predicted not-same
    gold_ns = [r for r in records if r["gold_semantic"] == "not_same"]
    ns_recall = (
        sum(r["pred_semantic"] == "not_same" for r in gold_ns) /
        max(len(gold_ns), 1)
    )

    # not-same precision: among pred not-same, fraction where gold is not-same
    pred_ns = [r for r in records if r["pred_semantic"] == "not_same"]
    ns_precision = (
        sum(r["gold_semantic"] == "not_same" for r in pred_ns) /
        max(len(pred_ns), 1)
    ) if pred_ns else float("nan")

    # direction_acc_conditional: among gold=not_same AND pred=not_same,
    # fraction with correct direction (exact letter match)
    both_ns = [r for r in records
               if r["gold_semantic"] == "not_same"
               and r["pred_semantic"] == "not_same"]
    dir_acc_cond = (
        sum(r["pred_letter"] == r["gold_letter"] for r in both_ns) /
        len(both_ns)
    ) if both_ns else float("nan")

    # Legacy direction_acc (all pred not-same in denominator) — kept for
    # backward compat but NOT the primary direction metric.
    dir_acc_legacy = (
        sum(r["pred_letter"] == r["gold_letter"] for r in pred_ns) /
        len(pred_ns)
    ) if pred_ns else float("nan")

    same_rate = sum(r["pred_semantic"] == "same" for r in records) / n
    median_margin = float(np.median([r["top1_top2_margin"] for r in records]))

    return {
        "n": n,
        "exact_acc": acc,
        "exact_acc_conserve": acc_conserve,
        "exact_acc_non_conserve": acc_non_conserve,
        "n_conserve": len(conserve),
        "n_non_conserve": len(non_conserve),
        "semantic_acc": sem_acc,
        "not_same_recall": ns_recall,
        "not_same_precision": ns_precision,
        "direction_acc_conditional": dir_acc_cond,
        "direction_acc": dir_acc_legacy,
        "same_pred_rate": same_rate,
        "median_margin": median_margin,
    }


def bootstrap_ci(records_a: List[dict], records_b: List[dict],
                 metric: str, n_boot: int = 2000, alpha: float = 0.05) -> dict:
    """Paired bootstrap CI for delta = metric(B) - metric(A).

    Raises ``ValueError`` if the two record lists are misaligned.
    """
    if len(records_a) != len(records_b):
        raise ValueError(
            f"bootstrap_ci: record lists differ in length "
            f"({len(records_a)} vs {len(records_b)})"
        )
    for i, (a, b) in enumerate(zip(records_a, records_b)):
        if a["sample_idx"] != b["sample_idx"]:
            raise ValueError(
                f"bootstrap_ci: sample mismatch at position {i}: "
                f"sample_idx {a['sample_idx']} vs {b['sample_idx']}"
            )

    rng = np.random.RandomState(42)
    n = len(records_a)
    deltas = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        ra = [records_a[i] for i in idx]
        rb = [records_b[i] for i in idx]
        ma = compute_metrics(ra).get(metric, 0)
        mb = compute_metrics(rb).get(metric, 0)
        deltas.append(mb - ma)
    deltas = sorted(deltas)
    lo = deltas[int(n_boot * alpha / 2)]
    hi = deltas[int(n_boot * (1 - alpha / 2))]
    return {"delta_mean": float(np.mean(deltas)), "ci_lo": lo, "ci_hi": hi}


# -------------------------------------------------------------------------
# Input parsing  [S2 validated]
# -------------------------------------------------------------------------

def _parse_input_for_qwen(sample: dict, processor):
    """Convert a dataset sample into Qwen2.5-VL chat-format messages.

    Raises ``ValueError`` on missing required fields.
    """
    if "messages" not in sample or not sample["messages"]:
        raise ValueError(
            f"Sample missing 'messages' field (id={sample.get('id')})"
        )
    message = sample["messages"][0]
    if "prompt" not in message:
        raise ValueError(
            f"messages[0] missing 'prompt' (id={sample.get('id')})"
        )
    question = message["prompt"]
    q_chunks = re.split(r'(<(?:image|video)>)', question)
    media_list = sample.get("media", [])
    user_content = []
    media_idx = 0
    for chunk in q_chunks:
        if not chunk.strip():
            continue
        if chunk == "<image>":
            if media_idx >= len(media_list):
                raise ValueError(
                    f"More <image> placeholders than media entries "
                    f"(id={sample.get('id')})"
                )
            user_content.append({"type": "image", "image": media_list[media_idx]})
            media_idx += 1
        elif chunk == "<video>":
            if media_idx >= len(media_list):
                raise ValueError(
                    f"More <video> placeholders than media entries "
                    f"(id={sample.get('id')})"
                )
            user_content.append({
                "type": "video", "video": media_list[media_idx],
                "max_pixels": 360 * 420, "fps": 1.0,
            })
            media_idx += 1
        else:
            user_content.append({"type": "text", "text": chunk})
    if media_idx != len(media_list):
        raise ValueError(
            f"Unused media entries: {len(media_list)} media but only "
            f"{media_idx} placeholders consumed (id={sample.get('id')})"
        )
    return [{"role": "user", "content": user_content}]


# -------------------------------------------------------------------------
# Experiment runner
# -------------------------------------------------------------------------

class InterventionRunner:
    """Run a set of intervention experiments on a given data split."""

    def __init__(self, model_path: str, device: str = "cuda"):
        self.model_path = model_path
        self.device = torch.device(device)
        self._load_model()

    def _load_model(self):
        print(f"[InterventionRunner] Loading model: {self.model_path}")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype="auto",
            attn_implementation="eager",
            device_map="auto",
        )
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            min_pixels=256 * 28 * 28,
            max_pixels=1280 * 28 * 28,
        )
        self.abc_ids = resolve_abc_token_ids(self.tokenizer)
        self.visual_mapper = QwenVLVisualTokenMapper(self.tokenizer, expected_frames=7)
        print(f"[InterventionRunner] Model loaded. ABC IDs: {self.abc_ids}")

    def _prepare_inputs(self, sample: dict):
        user_msg = _parse_input_for_qwen(sample, self.processor)
        text = self.processor.apply_chat_template(
            user_msg, tokenize=False, add_generation_prompt=True,
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            user_msg, return_video_kwargs=True,
        )
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt", **video_kwargs,
        )
        return inputs.to(self.device)

    def _forward_score(self, inputs, sample: dict) -> dict:
        """Forward pass + A/B/C scoring at decision position."""
        gold_letter = extract_gold_letter(sample)
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=False, return_dict=True)
        decision_pos = inputs.input_ids.shape[1] - 1
        logits = outputs.logits[0, decision_pos, :]
        scoring = score_abc(logits, self.abc_ids, gold_letter)
        del outputs
        return scoring

    def _run_experiment(
        self,
        config: InterventionConfig,
        samples: List[dict],
        sample_indices: List[int],
    ) -> List[dict]:
        print(f"\n{'='*60}")
        print(f"Experiment: {config.label}  (mode={config.mode})")
        print(f"{'='*60}")

        records = []
        t0 = time.time()
        for i, (si, sample) in enumerate(zip(sample_indices, samples)):
            inputs = self._prepare_inputs(sample)
            frame_mapping = self.visual_mapper.map_frames(inputs.input_ids)
            decision_pos = inputs.input_ids.shape[1] - 1
            frame_spans = frame_mapping.visual_token_spans_per_frame

            handles = install_hooks(
                self.model, config, decision_pos,
                frame_spans=frame_spans if config.mode == "attn_row_edit" else None,
            )
            try:
                scoring = self._forward_score(inputs, sample)
            finally:
                handles.remove_all()

            rec = {
                "sample_idx": si,
                "id": sample.get("id"),
                "batch_id": sample.get("batch_id"),
                "concept_type": sample.get("concept_type"),
                "gold_letter": scoring["gold_letter"],
                "pred_letter": scoring["pred_letter"],
                "correct": scoring["correct"],
                "top1_top2_margin": scoring["top1_top2_margin"],
                "abc_logprobs_3way": scoring["abc_logprobs_3way"],
                "gold_semantic": _gold_semantic(sample),
                "pred_semantic": _pred_semantic(sample, scoring["pred_letter"]),
                "conserve_status": _conserve_status(sample),
                "experiment": config.label,
            }
            records.append(rec)

            if (i + 1) % 50 == 0 or (i + 1) == len(samples):
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                print(f"  [{config.label}] {i+1}/{len(samples)}  "
                      f"({rate:.1f} samples/s)")

            del inputs
            torch.cuda.empty_cache()

        return records

    def run_two_pass_gated(
        self,
        baseline_records: List[dict],
        intervention_config: InterventionConfig,
        samples: List[dict],
        sample_indices: List[int],
        anchor_score_threshold: float = 0.35,
        anchor_heads: Optional[List[Tuple[int, int]]] = None,
        attn_dir: Optional[str] = None,
    ) -> List[dict]:
        """Two-pass gated intervention.

        Pass 1 results come from ``baseline_records``.  Samples where
        ``pred_semantic == 'same'`` and ``anchor_score > threshold`` are
        re-run with the intervention.

        Raises immediately if ``attn_dir`` is not provided or any sample's
        ``.pt`` file is missing — never silently defaults to zero.
        """
        # --- Strict pre-flight checks [M1] ---
        if not attn_dir:
            raise ValueError(
                "attn_dir is required for gated intervention. "
                "Cannot compute anchor scores without attention .pt files."
            )
        if not anchor_heads:
            raise ValueError("anchor_heads is required for gated intervention.")

        print(f"\n{'='*60}")
        print(f"Two-pass gated: {intervention_config.label}")
        print(f"  attn_dir: {attn_dir}")
        print(f"  anchor_heads: {anchor_heads}")
        print(f"  trigger: pred_same AND anchor_score > {anchor_score_threshold}")
        print(f"{'='*60}")

        # --- Load anchor scores strictly [M1 + M2] ---
        anchor_scores = {}
        n_loaded = 0
        for si in sample_indices:
            pt_path = _resolve_attn_pt_path(attn_dir, si)
            d = torch.load(pt_path, map_location="cpu", weights_only=False)
            fa = d.get("frame_attn_visnorm")
            if fa is None:
                raise ValueError(
                    f"frame_attn_visnorm missing in {pt_path}"
                )
            scores = []
            for layer, head in anchor_heads:
                scores.append(fa[layer, head, 0].item())
            anchor_scores[si] = float(np.mean(scores))
            n_loaded += 1

        print(f"  Anchor scores loaded: {n_loaded}/{len(sample_indices)}")

        # --- Compute trigger statistics ---
        n_pred_same = sum(
            1 for r in baseline_records if r["pred_semantic"] == "same"
        )
        records = []
        n_triggered = 0
        t0 = time.time()
        for i, (si, sample, base_rec) in enumerate(
            zip(sample_indices, samples, baseline_records)
        ):
            pred_sem = base_rec["pred_semantic"]
            a_score = anchor_scores[si]

            triggered = (pred_sem == "same" and a_score > anchor_score_threshold)

            if triggered:
                n_triggered += 1
                inputs = self._prepare_inputs(sample)
                frame_mapping = self.visual_mapper.map_frames(inputs.input_ids)
                decision_pos = inputs.input_ids.shape[1] - 1

                handles = install_hooks(
                    self.model, intervention_config, decision_pos,
                    frame_spans=frame_mapping.visual_token_spans_per_frame,
                )
                try:
                    scoring = self._forward_score(inputs, sample)
                finally:
                    handles.remove_all()

                rec = {
                    "sample_idx": si,
                    "id": sample.get("id"),
                    "batch_id": sample.get("batch_id"),
                    "concept_type": sample.get("concept_type"),
                    "gold_letter": scoring["gold_letter"],
                    "pred_letter": scoring["pred_letter"],
                    "correct": scoring["correct"],
                    "top1_top2_margin": scoring["top1_top2_margin"],
                    "abc_logprobs_3way": scoring["abc_logprobs_3way"],
                    "gold_semantic": _gold_semantic(sample),
                    "pred_semantic": _pred_semantic(sample, scoring["pred_letter"]),
                    "conserve_status": _conserve_status(sample),
                    "experiment": intervention_config.label,
                    "gated_triggered": True,
                    "anchor_score": a_score,
                }
                del inputs
                torch.cuda.empty_cache()
            else:
                rec = copy.deepcopy(base_rec)
                rec["experiment"] = intervention_config.label
                rec["gated_triggered"] = False
                rec["anchor_score"] = a_score

            records.append(rec)

            if (i + 1) % 100 == 0 or (i + 1) == len(samples):
                print(f"  [{intervention_config.label}] {i+1}/{len(samples)}  "
                      f"triggered={n_triggered}")

        print(f"  Gated summary: total={len(samples)}, "
              f"pred_same={n_pred_same}, triggered={n_triggered}, "
              f"trigger_rate={n_triggered/max(len(samples),1):.3f}, "
              f"trigger_rate_over_pred_same="
              f"{n_triggered/max(n_pred_same,1):.3f}")
        return records


# -------------------------------------------------------------------------
# Experiment configs (the 6 priority experiments)
# -------------------------------------------------------------------------

ANCHOR_GROUP = [
    InterventionTarget(layer=8, heads=[7]),
    InterventionTarget(layer=18, heads=[23]),
    InterventionTarget(layer=19, heads=[1]),
]
ANCHOR_HEADS_LH = [(8, 7), (18, 23), (19, 1)]


def get_experiment_configs() -> List[InterventionConfig]:
    return [
        InterventionConfig(mode="none", label="A1_baseline"),
        InterventionConfig(
            mode="head_ablate", label="A2_ablate_L8H7",
            targets=[InterventionTarget(layer=8, heads=[7])],
        ),
        InterventionConfig(
            mode="head_ablate", label="A3_ablate_L18H23",
            targets=[InterventionTarget(layer=18, heads=[23])],
        ),
        InterventionConfig(
            mode="head_ablate", label="A6_ablate_anchor_group",
            targets=ANCHOR_GROUP,
        ),
        InterventionConfig(
            mode="attn_row_edit", label="B4_route_anchor_group",
            targets=ANCHOR_GROUP,
            f1_scale=0.7, f7_scale=1.3,
        ),
    ]


def get_gated_config() -> InterventionConfig:
    return InterventionConfig(
        mode="attn_row_edit", label="B6_gated_route_anchor",
        targets=ANCHOR_GROUP,
        f1_scale=0.7, f7_scale=1.3,
    )


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def _run_shard(args):
    """Run all 6 experiments on a shard of the split, save per-shard records."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.dataset) as f:
        all_data = json.load(f)
    with open(args.split_file) as f:
        split_info = json.load(f)

    all_indices = sorted(int(k) for k, v in split_info["split"].items() if v == args.split)
    shard_indices = all_indices[args.shard_id::args.num_shards]
    shard_samples = [all_data[i] for i in shard_indices]
    print(f"Shard {args.shard_id}/{args.num_shards}  "
          f"split='{args.split}'  samples={len(shard_samples)}")

    runner = InterventionRunner(args.model, device="cuda")

    baseline_records = None
    for cfg in get_experiment_configs():
        out = os.path.join(args.output_dir, f"records_{cfg.label}_shard{args.shard_id}.json")
        if os.path.exists(out):
            print(f"  [SKIP] {out} exists, loading cached results")
            with open(out) as f:
                records = json.load(f)
        else:
            records = runner._run_experiment(cfg, shard_samples, shard_indices)
            with open(out, "w") as f:
                json.dump(records, f, indent=2, default=str)
            print(f"  Saved {out}")
        if cfg.mode == "none":
            baseline_records = records

    gated_cfg = get_gated_config()
    out = os.path.join(args.output_dir, f"records_{gated_cfg.label}_shard{args.shard_id}.json")
    if os.path.exists(out):
        print(f"  [SKIP] {out} exists, loading cached results")
    else:
        gated_records = runner.run_two_pass_gated(
            baseline_records=baseline_records,
            intervention_config=gated_cfg,
            samples=shard_samples,
            sample_indices=shard_indices,
            anchor_score_threshold=args.anchor_threshold,
            anchor_heads=ANCHOR_HEADS_LH,
            attn_dir=args.attn_dir,
        )
        with open(out, "w") as f:
            json.dump(gated_records, f, indent=2, default=str)
        print(f"  Saved {out}")
    print(f"Shard {args.shard_id} done.")


def _merge_shards(args):
    """Merge per-shard records, compute metrics + bootstrap CIs, print table."""
    labels = [c.label for c in get_experiment_configs()] + [get_gated_config().label]
    all_results = {}
    for label in labels:
        merged = []
        for sid in range(args.num_shards):
            path = os.path.join(args.output_dir, f"records_{label}_shard{sid}.json")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing shard file: {path}")
            with open(path) as f:
                merged.extend(json.load(f))
        merged.sort(key=lambda r: r["sample_idx"])
        metrics = compute_metrics(merged)
        all_results[label] = {"metrics": metrics, "records": merged}
        rec_path = os.path.join(args.output_dir, f"records_{label}.json")
        with open(rec_path, "w") as f:
            json.dump(merged, f, indent=2, default=str)

    baseline_records = all_results["A1_baseline"]["records"]
    ci_metrics = [
        "exact_acc", "exact_acc_conserve", "exact_acc_non_conserve",
        "semantic_acc", "not_same_recall", "not_same_precision",
        "same_pred_rate", "direction_acc_conditional",
    ]
    ci_results = {}
    for label, data in all_results.items():
        if label == "A1_baseline":
            continue
        cis = {}
        for m in ci_metrics:
            cis[m] = bootstrap_ci(baseline_records, data["records"], m)
        ci_results[label] = cis

    summary = {}
    for label, data in all_results.items():
        summary[label] = {
            "metrics": data["metrics"],
            "bootstrap_ci": ci_results.get(label, {}),
        }
    out_path = os.path.join(args.output_dir, f"intervention_results_{args.split}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Merged results saved to {out_path}")
    _print_comparison_table(all_results, ci_results)


def main():
    parser = argparse.ArgumentParser(description="Head intervention experiments")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--split", default="tuning", choices=["discovery", "tuning", "eval"])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--attn_dir", default=None,
                        help="Dir with .pt attention files for anchor score")
    parser.add_argument("--anchor_threshold", type=float, default=0.35)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--merge", action="store_true",
                        help="Merge shard results instead of running inference")
    args = parser.parse_args()

    if args.merge:
        _merge_shards(args)
    else:
        _run_shard(args)


def _print_comparison_table(all_results: dict, ci_results: dict):
    print("\n" + "=" * 120)
    print("INTERVENTION COMPARISON TABLE")
    print("=" * 120)

    header = (f"{'Experiment':<28} {'Acc':>6} {'Acc(C)':>7} {'Acc(NC)':>7} "
              f"{'SemAcc':>7} {'NS_Rec':>7} {'NS_Pre':>7} "
              f"{'DirAcc':>7} {'SameR':>6} {'Margin':>7}")
    print(header)
    print("-" * 120)

    baseline_m = all_results.get("A1_baseline", {}).get("metrics", {})

    for label in all_results:
        m = all_results[label]["metrics"]

        def _fmt(v):
            return f"{v:.3f}" if not (isinstance(v, float) and np.isnan(v)) else "  N/A"

        row = (f"{label:<28} "
               f"{_fmt(m['exact_acc']):>6}  "
               f"{_fmt(m['exact_acc_conserve']):>6}   "
               f"{_fmt(m['exact_acc_non_conserve']):>6}   "
               f"{_fmt(m['semantic_acc']):>6}   "
               f"{_fmt(m['not_same_recall']):>6}   "
               f"{_fmt(m['not_same_precision']):>6}   "
               f"{_fmt(m['direction_acc_conditional']):>6}   "
               f"{_fmt(m['same_pred_rate']):>5} "
               f"{m['median_margin']:>7.2f}")
        print(row)

        if label != "A1_baseline" and baseline_m:
            delta_parts = []
            for key in ["exact_acc", "exact_acc_conserve", "exact_acc_non_conserve",
                        "semantic_acc", "not_same_recall", "not_same_precision",
                        "direction_acc_conditional"]:
                bv = baseline_m.get(key, 0)
                mv = m.get(key, 0)
                if isinstance(bv, float) and np.isnan(bv):
                    bv = 0
                if isinstance(mv, float) and np.isnan(mv):
                    mv = 0
                delta_parts.append(f"{mv - bv:+.3f}")
            delta_row = f"{'  (delta)':<28} " + "   ".join(delta_parts)
            ci = ci_results.get(label, {})
            ci_acc = ci.get("exact_acc", {})
            if ci_acc:
                delta_row += f"  [acc CI: {ci_acc['ci_lo']:+.3f}, {ci_acc['ci_hi']:+.3f}]"
            print(delta_row)

    print("=" * 120)


if __name__ == "__main__":
    main()
