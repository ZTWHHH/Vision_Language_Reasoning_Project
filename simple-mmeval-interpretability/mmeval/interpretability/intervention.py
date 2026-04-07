"""Head-level intervention hooks for causal verification and routing edits.

Two intervention modes:
1. ``head_ablate``  -- zero per-head output at decision_pos via o_proj pre-hook.
2. ``attn_row_edit`` -- scale F1/F7 attention weights and re-normalise by
   temporarily replacing the module-level ``eager_attention_forward``.

All interventions act only on the answer-token query position
(``decision_pos``) and leave all other positions untouched.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class InterventionTarget:
    layer: int
    heads: List[int]


@dataclass
class InterventionConfig:
    mode: str = "none"  # "none" | "head_ablate" | "attn_row_edit"
    targets: List[InterventionTarget] = field(default_factory=list)
    f1_scale: float = 1.0
    f7_scale: float = 1.0
    label: str = "baseline"

    def target_dict(self) -> Dict[int, List[int]]:
        return {t.layer: t.heads for t in self.targets}


class HookHandles:
    """Collects registered hook handles and module patches for batch removal."""

    def __init__(self):
        self._handles: List = []
        self._patches: List[Tuple] = []

    def add(self, handle):
        self._handles.append(handle)

    def add_patch(self, module, attr, original):
        self._patches.append((module, attr, original))

    def remove_all(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for mod, attr, orig in self._patches:
            setattr(mod, attr, orig)
        self._patches.clear()


# ---------------------------------------------------------------------------
# Head ablation
# ---------------------------------------------------------------------------

def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve the decoder layer list from a Qwen2.5-VL model.

    Handles the VL hierarchy: ForConditionalGeneration → VLModel → TextModel.
    """
    m = model.model
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model.layers
    if hasattr(m, "layers"):
        return m.layers
    raise AttributeError(
        f"Cannot locate decoder layers in model hierarchy. "
        f"model.model is {type(m).__name__}, tried .language_model.layers and .layers"
    )


def install_ablation_hooks(
    model: nn.Module,
    config: InterventionConfig,
    decision_pos: int,
) -> HookHandles:
    """Pre-hook on ``self_attn.o_proj`` to zero targeted heads at decision_pos.

    Before o_proj, the tensor is [B, q_len, num_heads * head_dim].
    We zero the slice ``[h*head_dim : (h+1)*head_dim]`` at ``decision_pos``.
    """
    handles = HookHandles()
    layer_heads = config.target_dict()
    decoder_layers = _get_decoder_layers(model)

    for layer_idx, head_list in layer_heads.items():
        attn = decoder_layers[layer_idx].self_attn
        hd = attn.head_dim

        def _make_hook(_heads, _hd):
            def hook_fn(module, args):
                x = args[0]  # [B, q_len, num_heads * head_dim]
                for h in _heads:
                    x[:, decision_pos, h * _hd:(h + 1) * _hd] = 0.0
                return (x,)
            return hook_fn

        h = attn.o_proj.register_forward_pre_hook(_make_hook(head_list, hd))
        handles.add(h)
    return handles


# ---------------------------------------------------------------------------
# Attention-row editing
# ---------------------------------------------------------------------------

def install_attn_edit_hooks(
    model: nn.Module,
    config: InterventionConfig,
    decision_pos: int,
    frame_spans: List[Tuple[int, int]],
) -> HookHandles:
    """Replace module-level ``eager_attention_forward`` with an edited version
    that scales F1/F7 attention weights at ``decision_pos`` for targeted heads,
    then re-normalises.

    Uses the fact that ``Qwen2_5_VLAttention.forward`` resolves
    ``attention_interface = eager_attention_forward`` at call time from the
    module namespace, so replacing the function there affects all subsequent
    forward passes.  Target-layer filtering is done inside the wrapper.

    Depends on: ``transformers`` Qwen2.5-VL eager attention implementation
    with module-level ``eager_attention_forward`` and ``repeat_kv`` functions.
    """
    import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_mod

    if not hasattr(qwen_mod, "eager_attention_forward"):
        raise RuntimeError(
            "Cannot find eager_attention_forward in qwen2_5_vl module. "
            "The transformers version may be incompatible."
        )
    if not hasattr(qwen_mod, "repeat_kv"):
        raise RuntimeError(
            "Cannot find repeat_kv in qwen2_5_vl module. "
            "The transformers version may be incompatible."
        )

    if len(frame_spans) != 7:
        raise ValueError(
            f"attn_row_edit requires exactly 7 frame spans (F1-F7), "
            f"got {len(frame_spans)}"
        )

    handles = HookHandles()
    layer_heads = config.target_dict()

    f1_start, f1_end = frame_spans[0]
    f7_start, f7_end = frame_spans[6]
    f1_idx = torch.arange(f1_start, f1_end)
    f7_idx = torch.arange(f7_start, f7_end)
    f1_scale = config.f1_scale
    f7_scale = config.f7_scale

    original_fn = qwen_mod.eager_attention_forward

    def edited_eager_attention_forward(
        module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs
    ):
        if not hasattr(module, "layer_idx"):
            return original_fn(
                module, query, key, value, attention_mask,
                scaling=scaling, dropout=dropout, **kwargs,
            )
        target_heads = layer_heads.get(module.layer_idx)
        if target_heads is None:
            return original_fn(
                module, query, key, value, attention_mask,
                scaling=scaling, dropout=dropout, **kwargs,
            )

        key_states = qwen_mod.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_mod.repeat_kv(value, module.num_key_value_groups)

        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)

        dev = attn_weights.device
        f1 = f1_idx.to(dev)
        f7 = f7_idx.to(dev)
        for h in target_heads:
            row = attn_weights[:, h, decision_pos, :]
            row[:, f1] = row[:, f1] * f1_scale
            row[:, f7] = row[:, f7] * f7_scale
            row_sum = row.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            attn_weights[:, h, decision_pos, :] = row / row_sum

        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    qwen_mod.eager_attention_forward = edited_eager_attention_forward
    handles.add_patch(qwen_mod, "eager_attention_forward", original_fn)
    return handles


# ---------------------------------------------------------------------------
# Convenience dispatcher
# ---------------------------------------------------------------------------

def install_hooks(
    model: nn.Module,
    config: InterventionConfig,
    decision_pos: int,
    frame_spans: Optional[List[Tuple[int, int]]] = None,
) -> HookHandles:
    if config.mode == "none":
        return HookHandles()
    if config.mode == "head_ablate":
        return install_ablation_hooks(model, config, decision_pos)
    if config.mode == "attn_row_edit":
        if frame_spans is None:
            raise ValueError("frame_spans required for attn_row_edit mode")
        return install_attn_edit_hooks(model, config, decision_pos, frame_spans)
    raise ValueError(f"Unknown intervention mode: {config.mode!r}")
