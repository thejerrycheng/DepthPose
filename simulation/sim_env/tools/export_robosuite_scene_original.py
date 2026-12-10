from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from train.mappings import CONFIG_MAPPING


def _unwrap_env(env: Any) -> Any:
    """Return the first wrapper/base env that owns the robosuite env."""
    cur = env
    for _ in range(64):
        if hasattr(cur, "_env") and hasattr(cur._env, "model") and hasattr(cur._env, "sim"):
            return cur
        if hasattr(cur, "env"):
            cur = cur.env
            continue
        break
    raise RuntimeError("Could not find wrapped RobosuiteBaseEnv with a robosuite _env.")


def _to_list(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _body_pose_snapshot(robosuite_env: Any) -> dict[str, dict[str, list[float]]]:
    sim = robosuite_env.sim
    model = sim.model
    data = sim.data

    names = getattr(model, "body_names", None)
    if names is None:
        names = [model.body_id2name(i) for i in range(model.nbody)]

    snapshot = {}
    for i, name in enumerate(names):
        if name is None:
            continue
        snapshot[name] = {
            "pos": _to_list(data.body_xpos[i].copy()),
            "quat_wxyz": _to_list(data.body_xquat[i].copy()),
        }
    return snapshot


def _export_xml(robosuite_env: Any, xml_path: Path) -> None:
    if not hasattr(robosuite_env.model, "get_xml"):
        raise RuntimeError(
            "The robosuite model does not expose get_xml(); cannot export assembled MJCF."
        )

    xml = robosuite_env.model.get_xml()
    xml_path.write_text(xml, encoding="utf-8")


def _validate_with_fresh_mujoco(xml_path: Path) -> tuple[int, int]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return int(model.nbody), int(model.ngeom)


def _open_viewer(xml_path: Path) -> None:
    import mujoco
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mujoco.viewer.launch(model, data)


def export_scene(
    exp_name: str,
    output_dir: Path,
    env_seed: int,
    reset: bool,
    validate: bool,
    viewer: bool,
) -> None:
    if exp_name not in CONFIG_MAPPING:
        valid = ", ".join(sorted(CONFIG_MAPPING))
        raise ValueError(f"Unknown exp_name '{exp_name}'. Valid values: {valid}")

    output_dir.mkdir(parents=True, exist_ok=True)
    xml_path = output_dir / f"{exp_name}_assembled_scene.xml"
    poses_path = output_dir / f"{exp_name}_body_poses_after_reset.json"

    config = CONFIG_MAPPING[exp_name]()
    env = config.get_environment(
        fake_env=True,
        render_mode="rgb_array",
        eval_env=True,
        env_seed=env_seed,
        init_rg_heuristic=False,
        obs_horizon=1,
    )

    base_env = _unwrap_env(env)
    robosuite_env = base_env._env

    if reset:
        env.reset()

    _export_xml(robosuite_env, xml_path)
    poses_path.write_text(
        json.dumps(_body_pose_snapshot(robosuite_env), indent=2),
        encoding="utf-8",
    )

    print(f"Exported assembled MJCF XML: {xml_path}")
    print(f"Exported post-reset body poses: {poses_path}")

    if validate:
        nbody, ngeom = _validate_with_fresh_mujoco(xml_path)
        print(f"Fresh MuJoCo load OK: {nbody} bodies, {ngeom} geoms")

    if viewer:
        print("Opening exported XML in a fresh MuJoCo viewer...")
        _open_viewer(xml_path)

    if hasattr(env, "close"):
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a robosuite experiment's assembled MJCF XML."
    )
    parser.add_argument("--exp_name", required=True, help="Experiment name from train.mappings.")
    parser.add_argument("--env_seed", type=int, default=0, help="Seed passed to the env config.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("exported_scenes"),
        help="Directory for exported XML and pose JSON.",
    )
    parser.add_argument(
        "--no_reset",
        action="store_true",
        help="Skip env.reset() before writing the body pose snapshot.",
    )
    parser.add_argument(
        "--no_validate",
        action="store_true",
        help="Skip loading the exported XML in a separate MuJoCo model.",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open the exported XML in a fresh MuJoCo viewer after validation.",
    )
    args = parser.parse_args()

    export_scene(
        exp_name=args.exp_name,
        output_dir=args.output_dir,
        env_seed=args.env_seed,
        reset=not args.no_reset,
        validate=not args.no_validate,
        viewer=args.viewer,
    )


if __name__ == "__main__":
    main()