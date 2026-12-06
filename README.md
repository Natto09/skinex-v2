# SKINEX v2

AI screening for skin lesions: 10 classes, built to work on light **and** dark skin
(Asia, Africa), with explainable results (Grad-CAM) and a 3D-printed camera adapter.

> Research prototype for screening — **not** a diagnosis. Results must be reviewed by a doctor.

## 1. Dataset pipeline (step 1)

```bash
source venv/bin/activate
# torch must match the GPU driver: nvidia-smi shows "CUDA Version: 12.8" -> cu128 wheels.
# A plain `pip install torch` may bring a newer CUDA build that cannot use the GPU.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"  # want: True 2
nohup bash scripts/run_data_pipeline.sh > outputs/logs/data_pipeline.log 2>&1 &
tail -f outputs/logs/data_pipeline.log
```

| step | script | what it does |
|---|---|---|
| 1 | `scripts/01_isic_metadata.py` | metadata of every public ISIC collection (HAM10000, BCN20000, MSK, Challenges 2016-2020, archive) |
| 2 | `scripts/02_isic_download.py` | downloads the labelled images (resized to ≤1024 px, resumable) |
| 3 | `scripts/03_external_datasets.py` | Fitzpatrick17k (dark skin), PAD-UFES-20 (smartphone), DDI (external test) |
| 4 | `scripts/04_build_manifest.py` | merges everything, removes exact/near duplicates, groups by lesion & patient |
| 5 | `scripts/05_report_counts.py` | counts per class / dataset / year / skin type → `docs/results/dataset_counts.md` |
| 6 | `scripts/06_make_splits.py` | frozen, group-aware train / val / test split |

## 2. The 10 classes

| code | disease | | code | disease |
|---|---|---|---|---|
| MEL | Melanoma | | NV | Nevus |
| BCC | Basal cell carcinoma | | BKL | Benign keratosis |
| SCC | Squamous cell carcinoma | | DF | Dermatofibroma |
| AK | Actinic keratosis (pre-cancer) | | VASC | Vascular lesion |
| OMAL | Other malignant | | OBEN | Other benign |

Mapping rules: `src/skinex/data/taxonomy.py`.

## 3. Design notes

* [One model that keeps improving — lessons from v1](docs/design/continual_training.md)
* Weak labels: ~65k ISIC images say only "Benign" / "Malignant". They train the
  malignant-vs-benign head only, so they don't blur the 10 classes (see `taxonomy.py`)
* Pair experts: `scripts/select_pairs.py` → `scripts/run_pair_experts.sh` → `docs/design/pair_experts.md`, `docs/results/stack.md`

## 4. SKINEX Scope — 3D-printed phone dermatoscope

![SKINEX Scope](docs/hardware/scope_preview.png)

Cross-polarised LED ring, 4 light colours (white / green / blue / red), fixed focus
and a colour-calibration ring in every photo. Parts cost about 510–1,370 THB.

* Design + biology behind each part: [docs/hardware/dermatoscope_design.md](docs/hardware/dermatoscope_design.md)
* Pick a macro lens: `python scripts/hw_optics_table.py` → [optics table](docs/hardware/optics_table.md)
* CAD (OpenSCAD, parametric): `hardware/cad/skinex_scope.scad` · firmware: `hardware/firmware/code.py` · parts: `hardware/bom/bom.csv`

## 5. Competition pack

* [Pitch, business model, impact and judge Q&A (Thai)](docs/competition/pitch_th.md)

## Tests

```bash
pip install pytest && pytest -q tests/
```
