"""Extract attention weights at the answer decision position."""

import torch
from typing import Tuple


def extract_decision_attention(
    attentions: Tuple[torch.Tensor, ...],
    decision_pos: int,
) -> torch.Tensor:
    """Extract the attention row at the decision position for all layers/heads.

    Parameters
    ----------
    attentions : tuple of Tensor
        Model output attentions, one tensor per layer.
        Each tensor has shape [batch, num_heads, seq_len, seq_len].
    decision_pos : int
        The sequence index of the answer decision position.

    Returns
    -------
    Tensor of shape [num_layers, num_heads, seq_len] on CPU
        Attention weights from the decision position to all key positions,
        stacked across layers.
    """
    if not attentions:
        raise ValueError("attentions is empty; cannot extract decision attention")

    rows = []
    for layer_attn in attentions:
        # layer_attn: [B, H, S, S] — take batch 0, query=decision_pos
        # Move each layer slice to CPU before stacking to avoid cross-device
        # errors when model layers are sharded across multiple GPUs.
        row = layer_attn[0, :, decision_pos, :].detach().cpu()  # [H, S]
        rows.append(row)
    return torch.stack(rows, dim=0)  # [L, H, S]
