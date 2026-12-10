from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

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


def _name_from_address(model: Any, address: int) -> str | None:
    if address < 0 or not hasattr(model, "names"):
        return None

    names = model.names
    if isinstance(names, bytes):
        end = names.find(b"\x00", address)
        if end < 0:
            return None
        return names[address:end].decode("utf-8")

    names_array = np.asarray(names)
    end = address
    while end < len(names_array) and int(names_array[end]) != 0:
        end += 1
    if end == address:
        return None
    return bytes(names_array[address:end]).decode("utf-8")


def _names_from_model(
    model: Any,
    attr_name: str,
    count_name: str,
    id2name_name: str,
    address_attr_name: str | None = None,
) -> list[str | None]:
    names = getattr(model, attr_name, None)
    if names is not None:
        return list(names)

    count = int(getattr(model, count_name))
    id2name = getattr(model, id2name_name, None)
    if id2name is not None:
        return [id2name(i) for i in range(count)]

    addresses = getattr(model, address_attr_name, None) if address_attr_name else None
    if addresses is not None:
        return [_name_from_address(model, int(addresses[i])) for i in range(count)]

    return [None] * count


def _geom_type_name(geom_type: int) -> str:
    geom_types = {
        0: "plane",
        1: "hfield",
        2: "sphere",
        3: "capsule",
        4: "ellipsoid",
        5: "cylinder",
        6: "box",
        7: "mesh",
        8: "sdf",
    }
    return geom_types.get(int(geom_type), f"unknown_{int(geom_type)}")


def _body_pose_snapshot(robosuite_env: Any) -> dict[str, dict[str, list[float]]]:
    sim = robosuite_env.sim
    model = sim.model
    data = sim.data

    names = _names_from_model(model, "body_names", "nbody", "body_id2name", "name_bodyadr")

    snapshot = {}
    for i, name in enumerate(names):
        if name is None:
            continue
        snapshot[name] = {
            "pos": _to_list(data.body_xpos[i].copy()),
            "quat_wxyz": _to_list(data.body_xquat[i].copy()),
        }
    return snapshot


def _geom_asset_pose_snapshot(robosuite_env: Any) -> dict[str, Any]:
    """Return final world poses for MuJoCo render/collision geoms after reset."""
    sim = robosuite_env.sim
    model = sim.model
    data = sim.data

    geom_names = _names_from_model(model, "geom_names", "ngeom", "geom_id2name", "name_geomadr")
    body_names = _names_from_model(model, "body_names", "nbody", "body_id2name", "name_bodyadr")
    mesh_names = _names_from_model(model, "mesh_names", "nmesh", "mesh_id2name", "name_meshadr")
    material_names = _names_from_model(model, "mat_names", "nmat", "mat_id2name", "name_matadr")

    assets = []
    for geom_id, geom_name in enumerate(geom_names):
        geom_type = int(model.geom_type[geom_id])
        mesh_id = int(model.geom_dataid[geom_id]) if hasattr(model, "geom_dataid") else -1
        mat_id = int(model.geom_matid[geom_id]) if hasattr(model, "geom_matid") else -1
        body_id = int(model.geom_bodyid[geom_id]) if hasattr(model, "geom_bodyid") else -1
        group = int(model.geom_group[geom_id]) if hasattr(model, "geom_group") else None

        xmat = np.asarray(data.geom_xmat[geom_id]).reshape(3, 3)
        quat_xyzw = R.from_matrix(xmat).as_quat()
        quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

        assets.append(
            {
                "geom_id": geom_id,
                "geom_name": geom_name,
                "body_name": body_names[body_id] if 0 <= body_id < len(body_names) else None,
                "geom_type": _geom_type_name(geom_type),
                "mesh_name": mesh_names[mesh_id] if 0 <= mesh_id < len(mesh_names) else None,
                "material_name": material_names[mat_id] if 0 <= mat_id < len(material_names) else None,
                "group": group,
                "world_pos": _to_list(data.geom_xpos[geom_id].copy()),
                "world_quat_wxyz": _to_list(quat_wxyz),
                "world_rot_matrix_rowmajor": _to_list(xmat.reshape(-1)),
                "size": _to_list(model.geom_size[geom_id].copy()),
            }
        )

    return {
        "frame": "mujoco_world",
        "quat_order": "wxyz",
        "count": len(assets),
        "assets": assets,
    }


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
    json_mode: str,
) -> None:
    if exp_name not in CONFIG_MAPPING:
        valid = ", ".join(sorted(CONFIG_MAPPING))
        raise ValueError(f"Unknown exp_name '{exp_name}'. Valid values: {valid}")

    output_dir.mkdir(parents=True, exist_ok=True)
    xml_path = output_dir / f"{exp_name}_assembled_scene.xml"
    if json_mode == "legacy_body_poses":
        json_path = output_dir / f"{exp_name}_body_poses_after_reset.json"
    else:
        json_path = output_dir / f"{exp_name}_{json_mode}_after_reset.json"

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

    print(f"Exported assembled MJCF XML: {xml_path}")

    if json_mode == "assets":
        json_path.write_text(
            json.dumps(_geom_asset_pose_snapshot(robosuite_env), indent=2),
            encoding="utf-8",
        )
        print(f"Exported post-reset MuJoCo asset world poses: {json_path}")
    elif json_mode == "bodies":
        json_path.write_text(
            json.dumps(_body_pose_snapshot(robosuite_env), indent=2),
            encoding="utf-8",
        )
        print(f"Exported post-reset MuJoCo body poses: {json_path}")
    elif json_mode == "legacy_body_poses":
        json_path.write_text(
            json.dumps(_body_pose_snapshot(robosuite_env), indent=2),
            encoding="utf-8",
        )
        print(f"Exported legacy post-reset MuJoCo body poses: {json_path}")
    elif json_mode == "none":
        print("Skipped JSON export.")
    else:
        raise ValueError(f"Unsupported json_mode '{json_mode}'")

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
        help="Skip env.reset() before writing the JSON snapshot.",
    )
    parser.add_argument(
        "--json_mode",
        choices=("assets", "bodies", "legacy_body_poses", "none"),
        default="assets",
        help=(
            "assets exports final geom/asset world poses; bodies exports the original "
            "body pose snapshot with the new filename; legacy_body_poses exports the "
            "original body pose snapshot and filename; none exports only XML."
        ),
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
        json_mode=args.json_mode,
    )


if __name__ == "__main__":
    main()
