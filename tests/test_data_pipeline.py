"""End-to-end test of steps 4-6 on tiny fake data (no internet needed).

    pip install pytest && pytest -q tests/
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from skinex.data.dedup import assign_groups, near_duplicate_pairs  # noqa: E402
from skinex.data.taxonomy import (BENIGN_UNSPECIFIED, CLASSES, MALIGNANT_UNSPECIFIED,  # noqa: E402
                                  is_malignant_label, map_ddi, map_isic)


def _img(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(base).resize((128, 128), Image.NEAREST).save(path, quality=95)


def test_taxonomy_basics():
    assert map_isic("Malignant", "Malignant melanocytic proliferations (Melanoma)",
                    "Melanoma Invasive") == "MEL"
    assert map_isic("Indeterminate", "Indeterminate melanocytic proliferations") is None
    assert len(CLASSES) == 10
    # "Benign" / "Malignant" with no disease -> weak label, not OBEN / OMAL
    assert map_isic("Benign") == BENIGN_UNSPECIFIED
    assert map_isic("Malignant") == MALIGNANT_UNSPECIFIED
    assert map_isic("Benign", "Benign - Other") == "OBEN"
    assert map_isic("Malignant", "Malignant - Other") == "OMAL"
    assert is_malignant_label(MALIGNANT_UNSPECIFIED) and not is_malignant_label(BENIGN_UNSPECIFIED)
    assert BENIGN_UNSPECIFIED not in CLASSES


def test_isic_exclude_regex():
    import importlib.util
    import re
    spec = importlib.util.spec_from_file_location("m01", REPO / "scripts/01_isic_metadata.py")
    m01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m01)
    skip = ["Challenge 2024: Training", "ISIC 2024 SLICE-3D", "TBP tiles", "Total body photos"]
    keep = ["Challenge 2019: Training", "HAM10000", "DERM12345", "MILK10k (released 2024)",
            "ISIC 2018 Novice Segmentation masks", "Dermoscopy 3D-printed phantom"]
    assert all(re.search(m01.DEFAULT_EXCLUDE, n) for n in skip)
    assert not any(re.search(m01.DEFAULT_EXCLUDE, n) for n in keep)


def test_ddi_mapping():
    assert map_ddi("melanocytic-nevi", False) == "NV"
    assert map_ddi("lentigo-maligna", True) == "MEL"
    assert map_ddi("keratoacanthoma", True) == "SCC"
    assert map_ddi("solar-lentigo", False) == "BKL"
    assert map_ddi("verruca-vulgaris", False) == "OBEN"


def test_near_duplicates():
    h = [0x0123456789ABCDEF, 0x0123456789ABCDEF ^ 0b1011, 0xFFFF0000FFFF0000, None]
    assert list(near_duplicate_pairs(h, max_dist=4)) == [(0, 1, 3)]


def test_groups_do_not_chain_inside_a_dataset():
    # a chain a-b-c-d, each step 2 bits apart: inside ISIC it must NOT become one group
    a = 0x0123456789ABCDEF
    chain = [a, a ^ 0b11, a ^ 0b1111, a ^ 0b111111]
    none = [None] * 4
    g, _ = assign_groups(4, none, chain, none, none, 1, ["ISIC"] * 4, 4)
    assert len(set(g)) == 4
    # the same 2-bit pair across datasets (ISIC vs DDI) IS linked: a re-saved copy
    g, _ = assign_groups(2, none[:2], chain[:2], none[:2], none[:2], 1, ["ISIC", "DDI"], 4)
    assert g[0] == g[1]
    # 1 bit apart inside one dataset is still a near-duplicate
    g, _ = assign_groups(2, none[:2], [a, a ^ 1], none[:2], none[:2], 1, ["ISIC", "ISIC"], 4)
    assert g[0] == g[1]


def test_phash_does_not_bridge_different_patients():
    a = 0x0123456789ABCDEF
    none = [None] * 4
    # a 1-bit pHash match between two DIFFERENT known patients must not merge their
    # images (seen on ISIC 2020: low-detail images bridged 126 patients into 13.7k)
    g, _ = assign_groups(4, none, [a, a ^ 1, None, None], none, ["P1", "P2", "P1", "P2"],
                         1, ["ISIC"] * 4, 4)
    assert g[0] == g[2] and g[1] == g[3] and g[0] != g[1]
    # same patient, or a patient id missing on one side: still linked
    g, _ = assign_groups(2, none[:2], [a, a ^ 1], none[:2], ["P1", "P1"], 1, ["ISIC"] * 2, 4)
    assert g[0] == g[1]
    g, _ = assign_groups(2, none[:2], [a, a ^ 1], none[:2], ["P1", None], 1, ["ISIC"] * 2, 4)
    assert g[0] == g[1]
    # an exact copy (md5) is linked even when the patient ids disagree
    g, _ = assign_groups(2, ["m", "m"], [a, a], none[:2], ["P1", "P2"], 1, ["ISIC"] * 2, 4)
    assert g[0] == g[1]
    # across datasets patient ids are unrelated, so the pHash link stays
    g, _ = assign_groups(2, none[:2], [a, a ^ 1], none[:2], ["P1", "P2"], 1, ["ISIC", "DDI"], 4)
    assert g[0] == g[1]


def test_pipeline(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REPO / "scripts", root / "scripts")
    shutil.copytree(REPO / "src", root / "src")
    (root / "docs/results").mkdir(parents=True)
    isic = root / "data/raw/isic"
    (isic / "images").mkdir(parents=True)

    rows = []
    labels = ["MEL", "NV", "BCC", "BKL"]
    dx = {"MEL": ("Malignant", "Malignant melanocytic proliferations (Melanoma)", "Melanoma Invasive"),
          "NV": ("Benign", "Benign melanocytic proliferations", "Nevus"),
          "BCC": ("Malignant", "Malignant adnexal epithelial proliferations - Follicular", "Basal cell carcinoma"),
          "BKL": ("Benign", "Benign epidermal proliferations", "Seborrheic keratosis")}
    for i in range(80):
        lab = labels[i % 4]
        iid = f"ISIC_{i:07d}"
        _img(isic / "images" / f"{iid}.jpg", seed=i)
        rows.append({"isic_id": iid, "diagnosis_1": dx[lab][0], "diagnosis_2": dx[lab][1],
                     "diagnosis_3": dx[lab][2], "label": lab, "source": "HAM10000",
                     "lesion_id": f"L{i // 2}",  # pairs of images share a lesion
                     "fitzpatrick_skin_type": ["II", "V", None][i % 3],
                     "image_type": "dermoscopic", "challenge_year": 2018 + i % 3,
                     "url": "x", "file_size": 1})
    # an exact copy of image 0 under another id + a copy with a conflicting label
    shutil.copy(isic / "images/ISIC_0000000.jpg", isic / "images/ISIC_0000900.jpg")
    rows.append({**rows[0], "isic_id": "ISIC_0000900", "lesion_id": None})
    shutil.copy(isic / "images/ISIC_0000003.jpg", isic / "images/ISIC_0000901.jpg")
    rows.append({**rows[1], "isic_id": "ISIC_0000901", "lesion_id": None})  # NV label on a BKL image
    # weak labels: a "Benign"-only copy of labelled image 5 (dropped, the NV copy is kept)
    # and new "Benign"-only / "Malignant"-only images (kept with a weak label). The
    # metadata "label" column is stale on purpose: step 4 re-maps from the diagnosis.
    shutil.copy(isic / "images/ISIC_0000005.jpg", isic / "images/ISIC_0000902.jpg")
    weak = {"label": "OBEN", "diagnosis_1": "Benign", "diagnosis_2": None, "diagnosis_3": None,
            "lesion_id": None}
    rows.append({**rows[5], **weak, "isic_id": "ISIC_0000902"})
    for k, d1 in enumerate(["Benign"] * 4 + ["Malignant"] * 4):
        iid = f"ISIC_{910 + k:07d}"
        _img(isic / "images" / f"{iid}.jpg", seed=910 + k)
        rows.append({**rows[0], **weak, "isic_id": iid, "diagnosis_1": d1,
                     "challenge_year": None})  # no year -> Int64 NA in step 5
    pd.DataFrame(rows).to_csv(isic / "isic_metadata.csv", index=False)

    # external test set that contains a copy of a training image
    ddi = root / "data/raw/ddi"
    ddi.mkdir(parents=True)
    shutil.copy(isic / "images/ISIC_0000010.jpg", ddi / "d0.png")
    _img(ddi / "d1.png", seed=999)
    pd.DataFrame({"source": "DDI", "source_id": ["d0", "d1"],
                  "path": ["data/raw/ddi/d0.png", "data/raw/ddi/d1.png"],
                  "label": ["BCC", "MEL"], "skin_group": "dark(V-VI)",
                  "role": "external_test"}).to_csv(ddi / "index.csv", index=False)

    py = sys.executable
    for s in ["04_build_manifest.py --workers 2", "05_report_counts.py",
              "06_make_splits.py --folds 3 --test-frac 0.25"]:
        r = subprocess.run(f"{py} scripts/{s}", shell=True, cwd=root, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr

    man = pd.read_csv(root / "data/processed/manifest.csv")
    # re-run uses the hash cache and must give the same groups (cache read back as text)
    r = subprocess.run(f"{py} scripts/04_build_manifest.py --workers 2", shell=True, cwd=root,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    again = pd.read_csv(root / "data/processed/manifest.csv")
    assert list(again.group_id) == list(man.group_id) and again.phash.notna().all()
    # a giant group (chained near-duplicates) stops the pipeline before the split
    r = subprocess.run(f"{py} scripts/04_build_manifest.py --workers 2 --max-group 1", shell=True,
                       cwd=root, capture_output=True, text=True)
    assert r.returncode != 0 and "STOP" in r.stderr
    rem = pd.read_csv(root / "data/processed/duplicates_removed.csv")
    assert "ISIC_0000900" not in set(man.source_id)          # exact duplicate removed
    assert not {"ISIC_0000003", "ISIC_0000901"} & set(man.source_id)  # label conflict dropped
    assert "ISIC_0000010" not in set(man.source_id)          # overlaps external test
    assert "ISIC_0000011" not in set(man.source_id)          # same lesion as #10
    assert set(rem.reason) >= {"exact duplicate", "same image, different labels",
                               "overlaps external test set", "weak-label copy of a labelled image"}
    lab = man.set_index("source_id").label
    assert "ISIC_0000902" not in lab and lab["ISIC_0000005"] == "NV"
    assert lab["ISIC_0000910"] == BENIGN_UNSPECIFIED and lab["ISIC_0000917"] == MALIGNANT_UNSPECIFIED
    assert man.set_index("source_id").malignant["ISIC_0000917"]
    assert "Weak-label images" in (root / "docs/results/dataset_counts.md").read_text()

    split = pd.read_csv(root / "data/splits/split_v1.csv")
    inner = split[split.split != "external_test"]
    assert (inner.groupby("group_id").split.nunique() == 1).all()
    assert (split.split == "external_test").sum() == 2
    assert "Total images" in (root / "docs/results/dataset_counts.md").read_text()

    # frozen split refuses to overwrite
    r = subprocess.run(f"{py} scripts/06_make_splits.py", shell=True, cwd=root,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "frozen" in (r.stdout + r.stderr)


def test_counts_table_survives_nan():
    import importlib.util
    spec = importlib.util.spec_from_file_location("counts", REPO / "scripts/05_report_counts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ct = pd.DataFrame({"a": [1.0, float("nan")], "total": [1.0, 2.0]}, index=["MEL", "total"])
    assert "| total | 0 | 2 |" in mod.table(ct)

