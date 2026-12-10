import argparse
import json
import sys
import time
import types
from pathlib import Path


ML2_IP = "192.168.42.129"
UMQ_PORT = 50_002
SCENE_JSON_COMMAND_ID = 0x00000001

_ML2SS_PARENT = (
    Path(__file__).resolve().parent
    / "external"
    / "conrft"
    / "serl_robot_infra"
)
if str(_ML2SS_PARENT) not in sys.path:
    sys.path.insert(0, str(_ML2SS_PARENT))


def _ensure_namespace_package(name, path):
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


_FRANKA_ENV_DIR = _ML2SS_PARENT / "franka_env"
_SPACEMOUSE_DIR = _FRANKA_ENV_DIR / "spacemouse"
_ML2SS_DIR = _SPACEMOUSE_DIR / "ml2ss"
_ensure_namespace_package("franka_env", _FRANKA_ENV_DIR)
_ensure_namespace_package("franka_env.spacemouse", _SPACEMOUSE_DIR)
_ensure_namespace_package("franka_env.spacemouse.ml2ss", _ML2SS_DIR)

from franka_env.spacemouse.unity_umq import get_shared_unity_umq


class SceneJsonTransmitter:
    def __init__(
        self,
        host=ML2_IP,
        port=UMQ_PORT,
        command_id=SCENE_JSON_COMMAND_ID,
        wait_for_response=True,
    ):
        self.host = host
        self.port = port
        self.command_id = command_id
        self.wait_for_response = wait_for_response
        self.client_umq = get_shared_unity_umq(self.host, self.port)

    def open(self):
        self.client_umq.open()
        return self

    def send(self, json_obj):
        data_json = json.dumps(json_obj, separators=(",", ":")).encode("utf-8")
        return self.client_umq.send(
            self.command_id,
            data_json,
            wait_for_response=self.wait_for_response,
        )

    def close(self):
        self.client_umq.close()

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _iter_scene_files(input_dir, count):
    scene_files = sorted(Path(input_dir).glob("*.json"))
    if count is not None:
        scene_files = scene_files[:count]
    return scene_files


def main():
    parser = argparse.ArgumentParser(
        description="Send scene JSON files to Magic Leap 2 over ml2ss UMQ."
    )
    parser.add_argument(
        "--input_dir",
        default="simulated_mujoco_jsons",
        help="Directory of JSON files to replay for standalone testing.",
    )
    parser.add_argument("--host", default=ML2_IP, help="Magic Leap 2 IP address.")
    parser.add_argument("--port", type=int, default=UMQ_PORT, help="UMQ port.")
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Maximum number of JSON files to send. Defaults to all files.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.3,
        help="Seconds to wait between file sends.",
    )
    parser.add_argument(
        "--no_wait_for_response",
        action="store_true",
        help="Do not block waiting for the Unity UMQ response.",
    )
    args = parser.parse_args()

    with SceneJsonTransmitter(
        host=args.host,
        port=args.port,
        wait_for_response=not args.no_wait_for_response,
    ) as transmitter:
        for scene_file in _iter_scene_files(args.input_dir, args.count):
            scene_json = json.loads(scene_file.read_text(encoding="utf-8"))
            response = transmitter.send(scene_json)
            print(scene_file, response)
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
