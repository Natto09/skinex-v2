"""Pair experts, layer stack search and ISIC 2018 attribute labels.

    pytest -q tests/test_experts.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from skinex.data.taxonomy import CLASSES  # noqa: E402
from skinex.experts.pairs import CLINICAL_PAIRS, confusion_pairs, final_pairs  # noqa: E402
from skinex.experts.stack import (apply_mal, apply_ovr, apply_pair, from_json,  # noqa: E402
                                  search, to_json)

MEL, NV, BKL = CLASSES.index("MEL"), CLASSES.index("NV"), CLASSES.index("BKL")


def _probs(rows):
    p = np.full((len(rows), len(CLASSES)), 0.01)
    for i, d in enumerate(rows):
        for c, v in d.items():
            p[i, CLASSES.index(c)] = v
    return p / p.sum(1, keepdims=True)


def test_apply_pair_only_touches_its_pair():
    p = _probs([{"MEL": .45, "NV": .5}, {"BKL": .5, "NV": .45}, {"MEL": .9, "NV": .05}])
    expert = _probs([{"MEL": .9, "NV": .1}] * 3)
    q = apply_pair(p, expert, "MEL", "NV", alpha=1.0, margin=0.5)
    assert q[0].argmax() == MEL                     # close MEL/NV call -> expert decides
    np.testing.assert_allclose(q[1], p[1])          # top-2 is BKL/NV -> untouched
    np.testing.assert_allclose(q[2], p[2])          # not close (margin) -> untouched
    np.testing.assert_allclose(q.sum(1), 1)


def test_apply_mal_and_ovr_keep_probabilities():
    p = _probs([{"MEL": .3, "NV": .6}])
    q = apply_mal(p, np.array([0.9]), beta=0.5)
    assert q[0, MEL] > p[0, MEL]
    np.testing.assert_allclose(q.sum(1), 1)
    o = np.full((1, len(CLASSES)), 0.1)
    o[0, MEL] = 0.95
    assert apply_ovr(p, o, 1.0)[0].argmax() == MEL


def test_search_keeps_useful_expert_and_drops_useless_one():
    rng = np.random.default_rng(0)
    n = 400
    y = np.where(rng.random(n) < 0.5, MEL, NV)
    base = _probs([{"MEL": .5, "NV": .5}] * n)
    base[:, MEL] += rng.normal(0, 0.05, n)          # base is basically a coin flip
    base = np.clip(base, 1e-3, None)
    base /= base.sum(1, keepdims=True)
    good = np.zeros_like(base)
    good[np.arange(n), y] = 0.9
    good[np.arange(n), np.where(y == MEL, NV, MEL)] = 0.1
    junk = _probs([{"MEL": .5, "NV": .5}] * n)
    comp = {"base": base, "pair_MEL_NV": good, "pair_BKL_NV": junk}
    half = rng.integers(0, 2, n)
    layers, trace = search(y, comp, [("MEL", "NV"), ("BKL", "NV")], half)
    assert [l.name for l in layers] == ["pair MEL-NV"]
    assert trace[-1]["val_score"] > trace[0]["val_score"]
    assert from_json(to_json(layers))[0].pair == ("MEL", "NV")


def test_pair_selection():
    y = np.array([MEL] * 20 + [NV] * 20 + [BKL] * 20)
    pred = y.copy()
    pred[:8] = NV                                   # 8 melanomas called nevus
    p = np.eye(len(CLASSES))[pred]
    found = confusion_pairs(y, p, top=3)
    assert found[0][:2] == ("MEL", "NV")
    pairs = final_pairs(found, {c: 1000 for c in CLASSES}, 200)
    keys = [(q.a, q.b) for q in pairs]
    assert ("MEL", "NV") in keys and len(keys) >= len(CLINICAL_PAIRS)
    assert pairs[0].crosses_cancer_line
    assert "MEL_NV" not in [q.key for q in final_pairs(found, {"MEL": 1000, "NV": 50}, 200)]


def _png(arr):
    b = BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


def test_attribute_script(tmp_path):
    root = tmp_path / "p"
    for d in ("scripts", "src"):
        shutil.copytree(REPO / d, root / d)
    zdir = root / "data/raw/isic2018_task2"
    zdir.mkdir(parents=True)
    on = np.zeros((8, 8), np.uint8)
    on[2, 2] = 255
    off = np.zeros((8, 8), np.uint8)
    with zipfile.ZipFile(zdir / "task2_groundtruth.zip", "w") as zf:
        zf.writestr("gt/ISIC_0000001_attribute_globules.png", _png(on))
        zf.writestr("gt/ISIC_0000001_attribute_streaks.png", _png(off))
        zf.writestr("../evil/ISIC_0000002_attribute_streaks.png", _png(on))  # never extracted
    r = subprocess.run([sys.executable, "scripts/07_isic2018_attributes.py"], cwd=root,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(zdir / "attributes.csv").set_index("isic_id")
    assert df.loc["ISIC_0000001", "globules"] == 1 and df.loc["ISIC_0000001", "streaks"] == 0
    assert not (tmp_path / "p/data/raw/evil").exists()



def _serve(directory):
    import functools
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(directory))
    handler.log_message = lambda *a: None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_attribute_script_handles_moved_link(tmp_path):
    """The old S3 link started serving an HTML 'moved' page; that must never be kept as
    the zip, and a bad cached file must be downloaded again."""
    root = tmp_path / "p"
    for d in ("scripts", "src"):
        shutil.copytree(REPO / d, root / d)
    web = tmp_path / "web"
    web.mkdir()
    (web / "moved.html").write_text("<!doctype html><title>Moved</title>")
    with zipfile.ZipFile(web / "gt.zip", "w") as zf:
        zf.writestr("ISIC_0000001_attribute_globules.png", _png(np.full((4, 4), 255, np.uint8)))
    cached = root / "data/raw/isic2018_task2/task2_groundtruth.zip"
    srv, url = _serve(web)
    try:
        run = lambda u: subprocess.run([sys.executable, "scripts/07_isic2018_attributes.py",
                                        "--url", u], cwd=root, capture_output=True, text=True)
        r = run(f"{url}/moved.html")
        assert r.returncode != 0 and "did not return a zip" in r.stderr
        assert not cached.exists()
        cached.write_text("<!doctype html>")          # bad file left by the old script
        r = run(f"{url}/gt.zip")
        assert r.returncode == 0, r.stderr
        assert zipfile.is_zipfile(cached)
    finally:
        srv.shutdown()
