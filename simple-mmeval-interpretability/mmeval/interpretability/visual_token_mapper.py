"""Map visual tokens in the input sequence to per-frame spans."""

import math
import torch
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class FrameMapping:
    """Result of visual-token-to-frame mapping."""

    visual_token_spans_per_frame: List[Tuple[int, int]]
    tokens_per_frame: List[int]
    total_visual_tokens: int
    total_text_tokens: int
    total_seq_len: int
    visual_mask: torch.Tensor  # [S] bool
    text_mask: torch.Tensor    # [S] bool

    # Spatial layout per frame (if available)
    h_tokens: int = 0
    w_tokens: int = 0


class VisualTokenMapper(ABC):
    """Base class for model-specific visual token mapping."""

    @abstractmethod
    def map_frames(
        self, input_ids: torch.Tensor, **kwargs
    ) -> FrameMapping:
        """Identify per-frame visual token spans in the input sequence.

        Parameters
        ----------
        input_ids : Tensor [1, S]
            Tokenized input sequence (batch size 1).

        Returns
        -------
        FrameMapping
        """


class BracketedVisualTokenMapper(VisualTokenMapper):
    """Generic visual token mapper for models that bracket visual tokens
    with a start and end special token pair.

    Works for any model whose tokenized input contains sequences of the form::

        <start_token> <visual_tokens...> <end_token>

    where each such block corresponds to one frame / image.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizer
    start_token : str
        The string representation of the start bracket token.
    end_token : str
        The string representation of the end bracket token.
    expected_frames : int
        Number of vision blocks expected in the input.
    start_attr : str, optional
        Tokenizer attribute name for direct start-token ID lookup
        (e.g. ``"vision_start_token_id"`` for Qwen).
    end_attr : str, optional
        Tokenizer attribute name for direct end-token ID lookup.
    """

    def __init__(
        self,
        tokenizer,
        start_token: str,
        end_token: str,
        expected_frames: int = 7,
        start_attr: Optional[str] = None,
        end_attr: Optional[str] = None,
    ):
        self.expected_frames = expected_frames
        self.start_token = start_token
        self.end_token = end_token
        self.vision_start_id = self._resolve_token_id(
            tokenizer, start_attr, start_token
        )
        self.vision_end_id = self._resolve_token_id(
            tokenizer, end_attr, end_token
        )
        print(f"[AttnAnalysis] Vision token IDs: "
              f"start({start_token})={self.vision_start_id}, "
              f"end({end_token})={self.vision_end_id}")

    def map_frames(
        self, input_ids: torch.Tensor, **kwargs
    ) -> FrameMapping:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(
                f"Expected input_ids shape [1, S], got {tuple(input_ids.shape)}"
            )
        ids = input_ids[0].tolist()
        seq_len = len(ids)

        spans: List[Tuple[int, int]] = []
        tokens_per_frame: List[int] = []
        total_visual = 0
        bracket_indices: List[int] = []
        current_start = None

        for idx, tok in enumerate(ids):
            if tok == self.vision_start_id:
                if current_start is not None:
                    raise ValueError(
                        f"Nested {self.start_token} before closing "
                        f"previous block at index {idx}"
                    )
                current_start = idx
                bracket_indices.append(idx)
            elif tok == self.vision_end_id:
                bracket_indices.append(idx)
                if current_start is None:
                    raise ValueError(
                        f"{self.end_token} without matching "
                        f"{self.start_token} at index {idx}"
                    )
                if idx <= current_start:
                    raise ValueError(
                        f"Vision bracket ordering violated: "
                        f"start={current_start} >= end={idx}"
                    )
                span_start = current_start + 1
                span_end = idx
                n_tokens = span_end - span_start
                if n_tokens <= 0:
                    raise ValueError(
                        f"Empty vision block at positions "
                        f"({current_start}, {idx})"
                    )
                spans.append((span_start, span_end))
                tokens_per_frame.append(n_tokens)
                total_visual += n_tokens
                current_start = None

        if current_start is not None:
            raise ValueError(
                f"Unclosed {self.start_token} at index {current_start}"
            )
        if self.expected_frames > 0 and len(spans) != self.expected_frames:
            raise ValueError(
                f"Expected {self.expected_frames} frames, "
                f"found {len(spans)} vision blocks"
            )
        if len(spans) == 0:
            raise ValueError("No vision blocks found in input sequence")

        visual_mask = torch.zeros(seq_len, dtype=torch.bool)
        for s, e in spans:
            visual_mask[s:e] = True

        text_mask = ~visual_mask
        for idx in bracket_indices:
            text_mask[idx] = False

        h_tokens, w_tokens = self._infer_spatial_layout(tokens_per_frame[0])

        return FrameMapping(
            visual_token_spans_per_frame=spans,
            tokens_per_frame=tokens_per_frame,
            total_visual_tokens=total_visual,
            total_text_tokens=int(text_mask.sum().item()),
            total_seq_len=seq_len,
            visual_mask=visual_mask,
            text_mask=text_mask,
            h_tokens=h_tokens,
            w_tokens=w_tokens,
        )

    @staticmethod
    def _infer_spatial_layout(n_tokens: int) -> Tuple[int, int]:
        """Heuristic: try to factor n_tokens into (h, w) for spatial grid.

        Returns (0, 0) if no clean factorization is found.
        """
        if n_tokens <= 0:
            return (0, 0)
        sqrt = int(math.isqrt(n_tokens))
        if sqrt * sqrt == n_tokens:
            return (sqrt, sqrt)
        for h in range(sqrt, 0, -1):
            if n_tokens % h == 0:
                return (h, n_tokens // h)
        return (0, 0)

    @staticmethod
    def _resolve_token_id(
        tokenizer, attr_name: Optional[str], token: str
    ) -> int:
        """Resolve a special-token id from tokenizer attributes or vocab."""
        token_id = None
        if attr_name is not None:
            token_id = getattr(tokenizer, attr_name, None)
        if token_id is None:
            token_id = tokenizer.convert_tokens_to_ids(token)

        unk_token_id = getattr(tokenizer, "unk_token_id", None)
        if (
            token_id is None
            or token_id < 0
            or (unk_token_id is not None and token_id == unk_token_id)
        ):
            raise ValueError(
                f"Failed to resolve token id for {token} "
                f"(attr={attr_name}, resolved={token_id})"
            )
        return int(token_id)


class QwenVLVisualTokenMapper(BracketedVisualTokenMapper):
    """Visual token mapper for Qwen2-VL / Qwen2.5-VL.

    Brackets: ``<|vision_start|>`` ... ``<|vision_end|>``
    """

    def __init__(self, tokenizer, expected_frames: int = 7):
        super().__init__(
            tokenizer,
            start_token="<|vision_start|>",
            end_token="<|vision_end|>",
            expected_frames=expected_frames,
            start_attr="vision_start_token_id",
            end_attr="vision_end_token_id",
        )


class InternVLVisualTokenMapper(BracketedVisualTokenMapper):
    """Visual token mapper for InternVL2 / InternVL3 / InternVL3.5.

    Brackets: ``<img>`` ... ``</img>``
    """

    def __init__(self, tokenizer, expected_frames: int = 7):
        super().__init__(
            tokenizer,
            start_token="<img>",
            end_token="</img>",
            expected_frames=expected_frames,
        )
