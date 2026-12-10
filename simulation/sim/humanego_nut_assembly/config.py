from __future__ import annotations
from dataclasses import dataclass
from sim.humanego_pick_place.config import HumanEgoPickPlaceConfig


@dataclass
class HumanEgoNutAssemblyConfig(HumanEgoPickPlaceConfig):
    """Model and data conventions for the adapted HumanEgo NutAssembly policy.

    Same model and token layout as PickPlace
    """
