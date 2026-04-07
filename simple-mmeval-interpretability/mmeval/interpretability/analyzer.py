"""Unified attention analysis utility.

Encapsulates the full pipeline: forward pass with output_attentions,
A/B/C scoring at the decision position, attention extraction,
frame-level aggregation, and .pt storage.  Any model's ``run_sample``
can delegate to ``AttentionAnalyzer.analyze()`` when ``--attn_analysis``
is enabled.
"""

import os
import re
import uuid

import torch

from .extractor import extract_decision_attention
from .aggregator import (
    compute_modality_mass,
    compute_frame_attn_visnorm,
    compute_frame_entropy,
    compute_grid_attn,
)
from .visual_token_mapper import QwenVLVisualTokenMapper
from .scorer import CHOICE_LETTERS, resolve_abc_token_ids, score_abc, score_oe
from .storage import AttentionStorage


class AttentionAnalyzer:
    """Reusable attention analysis pipeline.

    Initialize once per model (after tokenizer is available), then call
    :meth:`analyze` for each sample inside ``run_sample``.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizer
        Used to resolve A/B/C token IDs.
    model_path : str
        HuggingFace model identifier (stored in .pt metadata).
    out_dir : str
        Root output directory; attention data goes to ``{out_dir}/attn/``.
    rank : int
        Shard rank for parallel-safe manifest writing.
    grid_size : int
        Coarse spatial grid per frame (0 = disabled).
    debug_attn_samples : int
        Number of samples for which raw attention rows are saved.
    visual_mapper : VisualTokenMapper, optional
        Model-specific visual-token mapper.  Defaults to
        ``QwenVLVisualTokenMapper(tokenizer, expected_frames=7)``.
    """

    def __init__(
        self,
        tokenizer,
        model_path: str,
        out_dir: str,
        rank: int = 0,
        grid_size: int = 0,
        debug_attn_samples: int = 5,
        expected_frames: int = 7,
        visual_mapper=None,
    ):
        self.abc_token_ids = resolve_abc_token_ids(tokenizer)
        self.visual_mapper = visual_mapper or QwenVLVisualTokenMapper(
            tokenizer, expected_frames=expected_frames
        )
        self.attn_storage = AttentionStorage(os.path.join(out_dir, "attn"), rank=rank)
        self.model_path = model_path
        self.grid_size = grid_size
        self._debug_limit = debug_attn_samples
        self._debug_count = 0
        self._samples_processed = 0
        self.run_id = uuid.uuid4().hex[:8]

        print(f"[AttnAnalysis] model_path: {self.model_path}")
        print(f"[AttnAnalysis] ABC token IDs: {self.abc_token_ids}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, model, inputs, sample: dict, generated_response: str = None) -> dict:
        """Run the full attention analysis pipeline on one sample.

        1. Forward pass with ``output_attentions=True``
        2. Score A/B/C at the answer decision position
        3. Map visual tokens to per-frame spans
        4. Extract and aggregate attention summaries
        5. Save compact ``.pt`` record

        Parameters
        ----------
        model : PreTrainedModel
            The loaded VLM (must have been loaded with
            ``attn_implementation="eager"`` or equivalent).
        inputs : BatchEncoding or dict
            Tokenized + vision-processed inputs already on the target device.
            Can be a HuggingFace ``BatchEncoding`` (Qwen-style) or a plain
            ``dict`` with at least ``"input_ids"`` (InternVL-style).
        sample : dict
            Original dataset sample (must contain ``eval-id``).

        Returns
        -------
        dict
            JSON-serializable scoring results with keys: ``pred_letter``,
            ``correct``, ``abc_logits``, ``abc_logprobs_3way``,
            ``top1_top2_margin``.
        """
        eval_id = sample["eval-id"]
        sample_type = str(sample.get("type", "MC")).upper()

        # ---- Resolve input_ids from inputs (BatchEncoding or dict) ----
        input_ids = (
            inputs["input_ids"] if isinstance(inputs, dict)
            else inputs.input_ids
        )

        # ---- Forward pass ----
        with torch.no_grad():
            outputs = model(
                **inputs,
                output_attentions=True,
                return_dict=True,
            )

        seq_len = input_ids.shape[1]
        decision_pos = seq_len - 1

        # ---- Scoring ----
        logits = outputs.logits[0, decision_pos, :]
        if sample_type == "OE":
            if generated_response is None:
                raise ValueError(
                    f"generated_response is required for OE scoring (eval_id: {eval_id})"
                )
            scoring = score_oe(
                logits_at_decision=logits,
                response=generated_response,
                gold_answer=sample.get("answer", sample.get("label", None)),
                answers=sample.get("answers"),
            )
            scoring_mode = "open_ended_vqa"
        else:
            raw_gold = sample.get("answer", sample.get("label", None))
            gold_letter = self._extract_choice_letter(raw_gold)
            if gold_letter is None:
                raise ValueError(
                    f"Invalid gold letter: {raw_gold!r} (eval_id: {eval_id})"
                )
            scoring = score_abc(logits, self.abc_token_ids, gold_letter)
            scoring_mode = "next_token_abc"

        # ---- Visual token mapping ----
        frame_mapping = self.visual_mapper.map_frames(input_ids)

        # ---- Attention at decision position ----
        attn_at_decision = extract_decision_attention(
            outputs.attentions, decision_pos
        )
        attn_at_decision = attn_at_decision.cpu().float()

        del outputs
        torch.cuda.empty_cache()

        # ---- Aggregation ----
        visual_mask = frame_mapping.visual_mask.cpu()
        text_mask = frame_mapping.text_mask.cpu()

        visual_mass, text_mass = compute_modality_mass(
            attn_at_decision, visual_mask, text_mask
        )
        frame_attn = None
        frame_ent = None
        if len(frame_mapping.visual_token_spans_per_frame) > 1:
            frame_attn = compute_frame_attn_visnorm(
                attn_at_decision, frame_mapping.visual_token_spans_per_frame
            )
            frame_ent = compute_frame_entropy(frame_attn)

        grid_attn = None
        if (
            self.grid_size > 0
            and frame_mapping.h_tokens > 0
            and frame_mapping.w_tokens > 0
        ):
            grid_attn = compute_grid_attn(
                attn_at_decision,
                frame_mapping.visual_token_spans_per_frame,
                self.grid_size,
                self.grid_size,
                frame_mapping.h_tokens,
                frame_mapping.w_tokens,
            )

        # ---- Build compact .pt record ----
        record = {
            "id": sample.get("id"),
            "batch_id": sample.get("batch_id"),
            "concept_type": sample.get("concept_type"),
            "stage_lvl": sample.get("stage_lvl"),
            "media_paths": sample.get("media", []),
            "model_name": self.model_path,
            "processor_name": self.model_path,
            "scoring_mode": scoring_mode,
            "prompt_template_version": sample.get("type", "unknown"),
            "run_id": self.run_id,
            "image_count": len(frame_mapping.visual_token_spans_per_frame),
            **scoring,
            "decision_pos": decision_pos,
            "total_seq_len": frame_mapping.total_seq_len,
            "total_visual_tokens": frame_mapping.total_visual_tokens,
            "total_text_tokens": frame_mapping.total_text_tokens,
            "visual_token_spans_per_frame": frame_mapping.visual_token_spans_per_frame,
            "tokens_per_frame": frame_mapping.tokens_per_frame,
            "visual_mass": visual_mass,
            "text_mass": text_mass,
        }
        if frame_attn is not None:
            record["frame_attn_visnorm"] = frame_attn
            record["frame_entropy"] = frame_ent

        if grid_attn is not None:
            record["grid_attn_visnorm"] = grid_attn

        if self._debug_count < self._debug_limit:
            record["debug_attn_at_decision"] = attn_at_decision
            self._debug_count += 1

        self.attn_storage.save_sample(eval_id, record)

        self._samples_processed += 1
        if self._samples_processed % 50 == 0:
            self.attn_storage.flush_manifest()

        return scoring

    def flush(self):
        """Flush any buffered manifest rows to disk."""
        self.attn_storage.flush_manifest()

    @staticmethod
    def _extract_choice_letter(raw_gold):
        """Extract A/B/C from a potentially noisy gold-label field."""
        if raw_gold is None:
            return None
        text = str(raw_gold).strip().upper()
        if not text:
            return None
        match = re.search(r"\b([ABC])\b", text)
        if match is None:
            return None
        letter = match.group(1)
        if letter not in CHOICE_LETTERS:
            return None
        return letter
