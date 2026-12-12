"""Label handling for the HELMET dataset (Siebert and Lin, 2020).

Each motorcycle box in HELMET carries one string that lists every rider
position and its helmet status, for example:

    "DHelmet"                    driver with helmet
    "DNoHelmetP1Helmet"          driver without, passenger 1 with helmet
    "DHelmetP0NoHelmetP1Helmet"  P0 is a child in front of the driver

Positions: D (driver), P0 (in front of the driver), P1, P2, P3 (behind).

We turn this string into two binary targets:

* ``y_all`` (primary):  0 = every rider wears a helmet, 1 = at least one rider has none
* ``y_driver`` (extra): 0 = driver wears a helmet, 1 = driver has no helmet

Class 1 ("no helmet") is the class we care most about, so its recall is
reported separately in metrics.py.
"""
import re
from typing import Dict, Optional

# One (position, status) pair, e.g. ("P1", "NoHelmet").
_PAIR = re.compile(r"(D|P0|P1|P2|P3)(NoHelmet|Helmet)")

CLASS_NAMES = ["helmet", "no_helmet"]


def parse_label(label: str) -> Dict[str, bool]:
    """Return {position: wears_helmet} for one HELMET label string.

    >>> parse_label("DHelmetP1NoHelmet")
    {'D': True, 'P1': False}
    """
    if not isinstance(label, str):
        return {}
    return {pos: status == "Helmet" for pos, status in _PAIR.findall(label)}


def driver_target(label: str) -> Optional[int]:
    """1 if the driver has no helmet, 0 if they have one, None if no driver is listed."""
    riders = parse_label(label)
    if "D" not in riders:
        return None
    return 0 if riders["D"] else 1


def all_riders_target(label: str) -> Optional[int]:
    """1 if any rider has no helmet, 0 if all have one, None if the string has no riders."""
    riders = parse_label(label)
    if not riders:
        return None
    return 0 if all(riders.values()) else 1


def make_label(driver_helmet: bool, passengers: Optional[Dict[str, bool]] = None) -> str:
    """Build a HELMET-style label string, used when labelling our own clips.

    >>> make_label(True, {"P1": False})
    'DHelmetP1NoHelmet'
    """
    parts = ["D" + ("Helmet" if driver_helmet else "NoHelmet")]
    for pos in ("P0", "P1", "P2", "P3"):
        if passengers and pos in passengers:
            parts.append(pos + ("Helmet" if passengers[pos] else "NoHelmet"))
    return "".join(parts)
