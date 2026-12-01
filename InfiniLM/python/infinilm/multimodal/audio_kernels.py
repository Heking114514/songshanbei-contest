"""Optional NineToothed kernels for the MiniMax-H3 audio VAE."""

from __future__ import annotations

import types

import torch
from torch.nn.utils import remove_weight_norm

from infinicore.nn.functional import snake_beta_ninetoothed
from infinicore.nn.functional.snake_beta_ninetoothed import prepare_snake_beta


def materialize_audio_weight_norm(audio_vae: torch.nn.Module) -> int:
    """Freeze legacy weight-norm hooks into ordinary inference weights."""
    materialized = 0
    for module in audio_vae.modules():
        if not (hasattr(module, "weight_g") and hasattr(module, "weight_v")):
            continue
        remove_weight_norm(module)
        materialized += 1
    return materialized


def _snake_kernel_options():
    # The formal kernel uses the reviewed static tile/warp policy. Runtime
    # environment overrides are not part of the submission contract.
    return dict(strided=False, tile_width=512, num_warps=4)


def _snake_beta_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.training or torch.is_grad_enabled():
        return self._infinilm_snake_beta_original(hidden_states)

    # The inference path can retain the checkpoint Parameter objects directly.
    # detach() would create new objects and invalidate a reusable plan every call.
    alpha_log, beta_log = self.alpha, self.beta

    options = getattr(self, "_infinilm_snake_beta_experiment", None)
    prepared = getattr(self, "_infinilm_snake_beta_prepared", None) if options is not None else None
    if options is not None:
        signature = (tuple(hidden_states.shape), tuple(hidden_states.stride()),
                     hidden_states.dtype, hidden_states.device)
        if (prepared is None or prepared.signature != signature
                or not prepared.matches_parameters(alpha_log, beta_log)):
            prepared = prepare_snake_beta(
                hidden_states,
                alpha_log,
                beta_log,
                **options,
            )
            # A single last-signature plan per module keeps the cache bounded.
            object.__setattr__(self, "_infinilm_snake_beta_prepared", prepared)

    if prepared is None:
        return snake_beta_ninetoothed(
            hidden_states,
            alpha_log,
            beta_log,
        )
    return snake_beta_ninetoothed(
        hidden_states,
        alpha_log,
        beta_log,
        prepared=prepared,
    )


def install_ninetoothed_audio_kernels(audio_vae: torch.nn.Module) -> int:
    """Replace BigVGAN SnakeBeta forwards while preserving checkpoint state."""
    options = _snake_kernel_options()
    installed = 0
    for module in audio_vae.modules():
        if module.__class__.__name__ != "MiniMaxH3AudioSnakeBeta":
            continue
        if getattr(module, "_infinilm_snake_beta_nt", False):
            continue
        if module.training:
            raise RuntimeError("Install NineToothed audio kernels after calling eval()")
        object.__setattr__(
            module,
            "_infinilm_snake_beta_original",
            module.forward,
        )
        object.__setattr__(
            module,
            "forward",
            types.MethodType(_snake_beta_forward, module),
        )
        object.__setattr__(module, "_infinilm_snake_beta_experiment", options)
        object.__setattr__(module, "_infinilm_snake_beta_prepared", None)
        object.__setattr__(module, "_infinilm_snake_beta_nt", True)
        installed += 1
    return installed
