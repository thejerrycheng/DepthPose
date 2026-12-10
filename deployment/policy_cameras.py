"""The cameras a policy run can use. make_camera("d435" | "ml2") -> object with .cam, .read(), .T_world_cam, .C,
.correction, .check_alignment(), .close()."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def correction_path(kind):
    batch = os.environ.get("ML2_STACK_BATCH", "stack")
    if kind == "d435":
        # same rule as d435_policy_camera.CORRECTION (fixed 2026-12-08: a nut-scene D435 fit was saved to the stack file)
        return os.path.join(HERE, "calibration", "camera_correction_d435.json" if batch == "stack" else f"camera_correction_d435_{batch}.json")
    # Magic Leap: the correction is relative to the camera that RECORDED the scene, one file per scene - the same file
    # ml2_policy_camera reads (camera_correction_<batch>.json for every scene but stacking). Until 2026-12-08 this always
    # returned camera_correction.json, so a nut-scene arm fit was saved where the nut policy never looked.
    batch = os.environ.get("ML2_STACK_BATCH", "stack")
    return os.path.join(HERE, "calibration", "camera_correction.json" if batch == "stack" else f"camera_correction_{batch}.json")


def make_camera(kind="d435", use_correction=True):
    if kind == "d435":
        from deployment.d435_policy_camera import D435PolicyCamera
        return D435PolicyCamera(use_correction=use_correction)
    if kind == "ml2":
        from deployment.ml2_policy_camera import ML2PolicyCamera
        return ML2PolicyCamera(use_correction=use_correction)
    raise ValueError(f"unknown camera {kind}")
