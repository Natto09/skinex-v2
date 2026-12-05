"""Dermatoscope optics and the OpenSCAD model.

    pytest -q tests/test_hardware.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from skinex.hardware.optics import TYPICAL_PHONE, Phone, close_up, led_angle_deg, ok  # noqa: E402


def test_close_up_lens_maths():
    phone = Phone("p", focal_mm=6.0, sensor_width_mm=7.5, pixels_wide=4000)
    d = close_up(phone, 40)                       # +40 D -> f = 25 mm
    assert d["working_distance_mm"] == pytest.approx(25.0)
    assert d["field_width_mm"] == pytest.approx(31.25)      # 7.5 * 25 / 6
    assert d["px_per_mm"] == pytest.approx(128.0)
    assert d["px_per_feature"] == pytest.approx(12.8)
    with pytest.raises(ValueError):
        close_up(phone, 0)


def test_recommended_lens_range():
    # a weak lens shows too much skin, a very strong one too little
    assert not ok(close_up(TYPICAL_PHONE, 10))
    assert ok(close_up(TYPICAL_PHONE, 40))
    assert not ok(close_up(TYPICAL_PHONE, 80))


def test_led_angle():
    assert led_angle_deg(15, 15) == pytest.approx(45.0)
    assert led_angle_deg(0, 20) == 0


def test_optics_table_script(tmp_path):
    root = tmp_path / "p"
    for d in ("scripts", "src"):
        shutil.copytree(REPO / d, root / d)
    r = subprocess.run([sys.executable, "scripts/hw_optics_table.py"], cwd=root,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "+40 D" in (root / "docs/hardware/optics_table.md").read_text()


@pytest.mark.skipif(shutil.which("openscad") is None, reason="OpenSCAD not installed")
@pytest.mark.parametrize("part", ["body", "lens_cap", "plate", "box"])
def test_scad_parts_render(tmp_path, part):
    out = tmp_path / f"{part}.stl"
    r = subprocess.run(["openscad", "-q", "-D", f'part="{part}"', "-o", str(out),
                        str(REPO / "hardware/cad/skinex_scope.scad")], capture_output=True, text=True)
    assert r.returncode == 0 and out.stat().st_size > 10_000, r.stderr


@pytest.mark.skipif(shutil.which("openscad") is None, reason="OpenSCAD not installed")
def test_scad_rejects_impossible_lens(tmp_path):
    r = subprocess.run(["openscad", "-D", "lens_f=12", "-o", str(tmp_path / "x.stl"),
                        str(REPO / "hardware/cad/skinex_scope.scad")], capture_output=True, text=True)
    assert r.returncode != 0 and "weaker lens" in r.stderr
