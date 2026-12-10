from __future__ import annotations

from dataclasses import dataclass

from sim.humanego_pick_place.config import HumanEgoPickPlaceConfig


@dataclass
class HumanEgoStackConfig(HumanEgoPickPlaceConfig):
    """Model and data conventions for the adapted HumanEgo Stack policy.

    Same model and token layout as PickPlace / NutAssembly (three ICTs): right hand
    (type 2), cube A, the cube picked up and stacked, as anchor (type 3), and cube B,
    the cube it is placed on, as other object (type 4). The anchor frame is cube A's
    pose at episode start, held fixed for the whole episode.
    """
