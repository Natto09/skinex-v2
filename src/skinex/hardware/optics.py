"""Optics of the SKINEX phone dermatoscope: a close-up (macro) lens in front of the
phone's main camera, with the skin at the lens's focal plane.

Model (thin lens, phone focused at infinity):
    f_lens       = 1000 / D                    (D = lens power in dioptres)
    working dist = f_lens                      (skin -> close-up lens)
    field width  = sensor_width * f_lens / f_phone
    resolution   = pixels across / field width (px per mm)

Why these numbers matter biologically: the dermoscopic structures the AI looks for
(pigment network holes, dots, globules, vessel loops) are about 0.1-0.5 mm wide, and a
lesion worth checking is usually 3-20 mm across. So the design needs a field of
~18-35 mm and at least ~6 pixels across a 0.1 mm structure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List

SMALLEST_FEATURE_MM = 0.1   # dots / network holes / vessel loops
MIN_PX_PER_FEATURE = 6      # pixels across the smallest feature to resolve it reliably
FIELD_MM = (18.0, 35.0)     # whole lesion + margin + calibration strip, but not too wide


@dataclass(frozen=True)
class Phone:
    name: str
    focal_mm: float           # real (not 35mm-equivalent) focal length of the main camera
    sensor_width_mm: float    # long side of the sensor
    pixels_wide: int          # long side of the photo in pixels
    screen_width_mm: float = 70.0


# Typical values; check your own phone's specs (or measure the field with a ruler).
TYPICAL_PHONE = Phone("typical 12 MP main camera", focal_mm=6.0, sensor_width_mm=7.6,
                      pixels_wide=4032)


def close_up(phone: Phone, dioptre: float) -> Dict[str, float]:
    if dioptre <= 0:
        raise ValueError("close-up lens power must be positive (dioptres)")
    f_lens = 1000.0 / dioptre
    field = phone.sensor_width_mm * f_lens / phone.focal_mm
    px_mm = phone.pixels_wide / field
    return {
        "dioptre": dioptre,
        "lens_focal_mm": f_lens,
        "working_distance_mm": f_lens,
        "field_width_mm": field,
        "px_per_mm": px_mm,
        "um_per_px": 1000.0 / px_mm,
        "px_per_feature": px_mm * SMALLEST_FEATURE_MM,
        "screen_magnification": phone.screen_width_mm / field,
    }


def ok(d: Dict[str, float]) -> bool:
    return (FIELD_MM[0] <= d["field_width_mm"] <= FIELD_MM[1]
            and d["px_per_feature"] >= MIN_PX_PER_FEATURE)


def table(phone: Phone, dioptres: Iterable[float]) -> List[Dict[str, float]]:
    return [close_up(phone, d) for d in dioptres]


def led_angle_deg(ring_radius_mm: float, height_mm: float) -> float:
    """Angle between the LED light and the skin normal at the lesion centre. Low angles
    (<~45 deg) light the lesion evenly; the cross-polarisers remove the glare."""
    return math.degrees(math.atan2(ring_radius_mm, height_mm))
