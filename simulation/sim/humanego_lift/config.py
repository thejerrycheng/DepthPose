from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class HumanEgoLiftConfig:
    """Model and data conventions for the adapted HumanEgo Lift policy."""

    single_hand: bool = True
    single_hand_side: str = "right"
    centric_mode: str = "object_centric"
    frame_mode: str = "anchor_frame"
    action_mode: str = "absolute"
    mode: str = "ict"
    image_name: str = "humanego_static"
    img_name: str | None = None
    image_height: int = 240
    image_width: int = 320
    image_patch_size: int = 16
    pred_horizon: int = 50
    max_ict: int = 2
    ict_dim: int = 20
    vision_embed_dim: int = 384
    num_decoder_layers: int = 6
    num_heads: int = 8
    num_inference_steps: int = 10
    use_pre_norm: bool = False
    use_ctx_norm: bool = False
    use_done_in_flow: bool = False
    ema_decay: float = 0.999
    lift_success_height_m: float = 1.0
    control_frequency_hz: int = 30
    use_pcd_features: bool = False
    use_region_attn: bool = False
    use_aux_obj_dynamics: bool = False
    use_aux_visual_foresight: bool = False
    use_aux_temporal_contrastive: bool = False
    visual_foresight_loss_weight: float = 1.0
    temporal_aux_loss_weight: float = 1.0
    terminal_hold_padding: bool = False
    continuous_grasp_input: bool = False
    # Training targets: "observed" next TCP poses, or "commanded" controller targets
    # reconstructed from recorded actions with ``command_contract`` (sim.commanded_targets).
    tcp_target: str = "observed"
    command_contract: dict | None = None
    # None = the adapters' shared defaults (sim.train_humanego_lift.DEFAULT_LOSS_WEIGHTS).
    loss_weights: dict | None = None
    # Where object poses come from: "privileged" (simulator truth), "depth" (a fixed depth
    # camera, sim.depth_object_pose) or "triangulation" (HumanEgo-style head-sweep keypoints,
    # sim.triangulated_object_pose); estimator settings recorded below (sim.object_pose_tasks).
    object_pose_source: str = "privileged"
    depth_pose_settings: dict | None = None

    @property
    def use_rgb(self) -> bool:
        return self.mode == "ict_image"

    def validate(self) -> None:
        if self.mode not in ("ict", "ict_image"):
            raise ValueError("mode must be either 'ict' or 'ict_image'")
        if not self.single_hand or self.single_hand_side != "right":
            raise ValueError("The Lift adapter currently supports one right hand only.")
        if self.centric_mode != "object_centric" or self.frame_mode != "anchor_frame":
            raise ValueError("Lift training uses an object-centric, fixed initial-cube anchor frame.")
        if self.action_mode != "absolute":
            raise ValueError("The Lift flow policy predicts absolute future poses in the fixed episode anchor frame.")
        if self.max_ict != 2:
            raise ValueError("The Lift adapter currently encodes exactly two ICTs: hand and cube.")
        if self.ict_dim != 20:
            raise ValueError("Upstream HumanEgo single-hand ICTs use 20 features per token.")
        if self.use_done_in_flow:
            raise ValueError("Lift uses the upstream separate done head, not a done flow dimension.")
        if self.vision_embed_dim < 1 or self.num_decoder_layers < 1 or self.num_heads < 1:
            raise ValueError("HumanEgo model width, decoder layers, and heads must be positive")
        if self.vision_embed_dim % self.num_heads:
            raise ValueError("vision_embed_dim must be divisible by num_heads")
        if self.image_height < 1 or self.image_width < 1 or self.image_patch_size < 1:
            raise ValueError("HumanEgo image dimensions and patch size must be positive")
        if self.image_height % self.image_patch_size or self.image_width % self.image_patch_size:
            raise ValueError("HumanEgo image dimensions must be divisible by its patch size")
        if self.pred_horizon < 1 or self.num_inference_steps < 1:
            raise ValueError("pred_horizon and num_inference_steps must be positive")
        if self.lift_success_height_m <= 0:
            raise ValueError("Lift success height must be positive")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        if isinstance(self.control_frequency_hz, bool) or not isinstance(self.control_frequency_hz, int) or self.control_frequency_hz < 1:
            raise ValueError("control_frequency_hz must be a positive integer")
        if self.use_pcd_features or self.use_region_attn:
            raise ValueError("Point-cloud features and region attention are not implemented in this Lift adapter.")
        if self.use_aux_visual_foresight and not self.use_rgb:
            raise ValueError("Visual foresight requires mode='ict_image'.")
        self._validate_training_targets()

    def _validate_training_targets(self) -> None:
        if self.loss_weights is not None:
            expected = {"w_pos", "w_rot", "w_g", "w_done", "w_flow"}
            if set(self.loss_weights) != expected or any(
                not isinstance(v, (int, float)) or v < 0 for v in self.loss_weights.values()
            ):
                raise ValueError(f"loss_weights must set exactly {sorted(expected)} to non-negative numbers")
        if self.tcp_target not in ("observed", "commanded"):
            raise ValueError("tcp_target must be observed or commanded")
        if self.tcp_target == "commanded":
            from sim.commanded_targets import validate_contract
            validate_contract(self.command_contract)
        elif self.command_contract is not None:
            raise ValueError("command_contract is only valid with commanded TCP targets")
        if self.object_pose_source not in ("privileged", "depth", "triangulation"):
            raise ValueError("object_pose_source must be privileged, depth or triangulation")
        if (self.object_pose_source != "privileged") != (self.depth_pose_settings is not None):
            raise ValueError("depth_pose_settings is required exactly when object poses are estimated")

    def to_dict(self) -> dict:
        result = asdict(self)
        result["use_rgb"] = self.use_rgb
        return result
