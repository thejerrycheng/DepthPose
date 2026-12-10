from __future__ import annotations

from dataclasses import dataclass

from sim.humanego_lift.config import HumanEgoLiftConfig


@dataclass
class HumanEgoPickPlaceConfig(HumanEgoLiftConfig):
    """Model and data conventions for the adapted HumanEgo PickPlace policy. Same model and conventions as Lift,"""

    max_ict: int = 3
    success_hold_steps: int = 15

    def validate(self) -> None:
        if self.mode not in ("ict", "ict_image"):
            raise ValueError("mode must be either 'ict' or 'ict_image'")
        if not self.single_hand or self.single_hand_side != "right":
            raise ValueError("The PickPlace adapter supports one right hand only.")
        if self.centric_mode != "object_centric" or self.frame_mode != "anchor_frame":
            raise ValueError("PickPlace training uses an object-centric, fixed initial-object anchor frame.")
        if self.action_mode != "absolute":
            raise ValueError("The PickPlace flow policy predicts absolute future poses in the anchor frame.")
        if self.max_ict != 3:
            raise ValueError("The PickPlace adapter encodes exactly three ICTs: hand, object, target.")
        if self.ict_dim != 20:
            raise ValueError("Upstream HumanEgo single-hand ICTs use 20 features per token.")
        if self.use_done_in_flow:
            raise ValueError("PickPlace uses the upstream separate done head, not a done flow dimension.")
        if self.vision_embed_dim % self.num_heads:
            raise ValueError("vision_embed_dim must be divisible by num_heads")
        if self.image_height % self.image_patch_size or self.image_width % self.image_patch_size:
            raise ValueError("HumanEgo image dimensions must be divisible by its patch size")
        if self.pred_horizon < 1 or self.num_inference_steps < 1:
            raise ValueError("pred_horizon and num_inference_steps must be positive")
        if self.success_hold_steps < 0:
            raise ValueError("success_hold_steps cannot be negative")
        if self.use_pcd_features or self.use_region_attn:
            raise ValueError("Point-cloud features and region attention are not implemented in this adapter.")
        if self.use_aux_visual_foresight and not self.use_rgb:
            raise ValueError("Visual foresight requires mode='ict_image'.")
        self._validate_training_targets()
