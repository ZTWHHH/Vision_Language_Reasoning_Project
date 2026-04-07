"""Compute compact attention summaries from the decision-position attention row."""

import torch
from typing import List, Tuple, Optional


def _validate_attn_3d(attn: torch.Tensor) -> int:
    if attn.ndim != 3:
        raise ValueError(f"attn must be 3D [L, H, S], got {tuple(attn.shape)}")
    return attn.shape[-1]


def _validate_frame_spans(
    frame_spans: List[Tuple[int, int]],
    seq_len: int,
    allow_empty: bool = False,
) -> None:
    if not frame_spans and not allow_empty:
        raise ValueError("frame_spans cannot be empty")
    for i, (start, end) in enumerate(frame_spans):
        if start < 0 or end < 0:
            raise ValueError(f"Negative frame span at index {i}: ({start}, {end})")
        if end <= start:
            raise ValueError(f"Invalid frame span at index {i}: ({start}, {end})")
        if end > seq_len:
            raise ValueError(
                f"Frame span out of bounds at index {i}: ({start}, {end}), seq_len={seq_len}"
            )


def compute_modality_mass(
    attn: torch.Tensor,
    visual_mask: torch.Tensor,
    text_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute total attention mass on visual vs text tokens.

    Parameters
    ----------
    attn : Tensor [L, H, S]
    visual_mask : Tensor [S] (bool)
    text_mask : Tensor [S] (bool)

    Returns
    -------
    visual_mass : Tensor [L, H]
    text_mass   : Tensor [L, H]
    """
    seq_len = _validate_attn_3d(attn)
    if visual_mask.ndim != 1 or visual_mask.shape[0] != seq_len:
        raise ValueError(
            f"visual_mask must be [S] matching attn seq length {seq_len}, got {tuple(visual_mask.shape)}"
        )
    if text_mask.ndim != 1 or text_mask.shape[0] != seq_len:
        raise ValueError(
            f"text_mask must be [S] matching attn seq length {seq_len}, got {tuple(text_mask.shape)}"
        )
    visual_mass = (attn * visual_mask.unsqueeze(0).unsqueeze(0).float()).sum(dim=-1)
    text_mass = (attn * text_mask.unsqueeze(0).unsqueeze(0).float()).sum(dim=-1)
    return visual_mass, text_mass


def compute_frame_attn_visnorm(
    attn: torch.Tensor,
    frame_spans: List[Tuple[int, int]],
) -> torch.Tensor:
    """Compute frame-level attention normalized over frames (visual-only).

    For each layer/head, sums attention to tokens within each frame,
    then normalizes so the 7 frame values sum to 1.

    Parameters
    ----------
    attn : Tensor [L, H, S]
    frame_spans : list of (start, end) index pairs, one per frame

    Returns
    -------
    Tensor [L, H, num_frames]
    """
    seq_len = _validate_attn_3d(attn)
    _validate_frame_spans(frame_spans, seq_len)
    L, H, _ = attn.shape
    num_frames = len(frame_spans)
    frame_mass = torch.zeros(L, H, num_frames, device=attn.device, dtype=attn.dtype)

    for f, (start, end) in enumerate(frame_spans):
        frame_mass[:, :, f] = attn[:, :, start:end].sum(dim=-1)

    total = frame_mass.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return frame_mass / total


def compute_frame_entropy(frame_attn_visnorm: torch.Tensor) -> torch.Tensor:
    """Entropy over the frame-normalized attention distribution.

    Parameters
    ----------
    frame_attn_visnorm : Tensor [L, H, num_frames]

    Returns
    -------
    Tensor [L, H]
    """
    p = frame_attn_visnorm.clamp(min=1e-12)
    return -(p * p.log()).sum(dim=-1)


def compute_grid_attn(
    attn: torch.Tensor,
    frame_spans: List[Tuple[int, int]],
    grid_h: int,
    grid_w: int,
    h_tokens: int,
    w_tokens: int,
) -> Optional[torch.Tensor]:
    """Compute coarse spatial grid attention per frame.

    Assumes visual tokens within each frame are laid out in a 2D raster
    order of shape (h_tokens, w_tokens).  Aggregates into (grid_h, grid_w)
    cells and normalizes within each frame.

    Parameters
    ----------
    attn : Tensor [L, H, S]
    frame_spans : list of (start, end)
    grid_h, grid_w : target coarse grid size
    h_tokens, w_tokens : spatial dimensions of visual tokens per frame

    Returns
    -------
    Tensor [L, H, num_frames, grid_h, grid_w] or None if layout mismatch
    """
    seq_len = _validate_attn_3d(attn)
    _validate_frame_spans(frame_spans, seq_len)
    L, H, _ = attn.shape
    num_frames = len(frame_spans)
    expected_tokens = h_tokens * w_tokens

    if grid_h <= 0 or grid_w <= 0 or grid_h > h_tokens or grid_w > w_tokens:
        return None

    for start, end in frame_spans:
        if (end - start) != expected_tokens:
            return None

    result = torch.zeros(
        L, H, num_frames, grid_h, grid_w, device=attn.device, dtype=attn.dtype
    )

    cell_h = h_tokens // grid_h
    cell_w = w_tokens // grid_w

    for f, (start, end) in enumerate(frame_spans):
        frame_attn = attn[:, :, start:end].reshape(L, H, h_tokens, w_tokens)
        for gh in range(grid_h):
            rh_start = gh * cell_h
            rh_end = rh_start + cell_h if gh < grid_h - 1 else h_tokens
            for gw in range(grid_w):
                rw_start = gw * cell_w
                rw_end = rw_start + cell_w if gw < grid_w - 1 else w_tokens
                result[:, :, f, gh, gw] = frame_attn[
                    :, :, rh_start:rh_end, rw_start:rw_end
                ].sum(dim=(-2, -1))

    # Normalize within each frame
    frame_total = result.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    return result / frame_total
