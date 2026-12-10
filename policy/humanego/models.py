"""Build the HumanEgo policy from this repository's training/ package."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Any

from .config import HumanEgoLiftConfig

# sim/humanego_lift/models.py -> repository root containing training/.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def model_source_path() -> Path:
    """Path of the FlowMatchingModel source this adapter trains and rolls out."""
    source = Path(__file__).resolve().parent / "flow_matching_model.py"
    if not source.is_file():
        raise FileNotFoundError(f"HumanEgo model source is missing: {source}")
    return source


def model_source_sha256() -> str:
    """Checkpoints record this so rollout cannot silently use a different revision."""
    return hashlib.sha256(model_source_path().read_bytes()).hexdigest()


def create_model(config: HumanEgoLiftConfig) -> Any:
    """Instantiate HumanEgo's FlowMatchingModel; only its public constructor flags vary."""
    config.validate()
    # Imported lazily: FlowMatchingModel pulls in torch, and --help should stay light.
    from policy.humanego.flow_matching_model import FlowMatchingModel

    loaded_from = Path(inspect.getfile(FlowMatchingModel)).resolve()
    if loaded_from != model_source_path():
        raise ImportError(
            f"training.FlowMatchingModel was imported from {loaded_from}, expected "
            f"{model_source_path()}; run from the repository root."
        )
    return FlowMatchingModel(
        single_hand=config.single_hand,
        pred_horizon=config.pred_horizon,
        max_ict=config.max_ict,
        img_size=(config.image_height, config.image_width),
        patch_size=config.image_patch_size,
        vision_embed_dim=config.vision_embed_dim,
        num_decoder_layers=config.num_decoder_layers,
        num_heads=config.num_heads,
        use_pcd_features=config.use_pcd_features,
        use_aux_obj_dynamics=config.use_aux_obj_dynamics,
        use_aux_visual_foresight=config.use_aux_visual_foresight,
        use_aux_temporal_contrastive=config.use_aux_temporal_contrastive,
        use_region_attn=config.use_region_attn,
        use_pre_norm=config.use_pre_norm,
        use_ctx_norm=config.use_ctx_norm,
        use_done_in_flow=config.use_done_in_flow,
    )
