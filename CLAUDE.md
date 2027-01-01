# SKINEX v2 — rules for working on this project

## Workflow (always, even when not asked)

1. **Before starting:** say what you will do and give 2–3 approaches with pros and
   cons. Agree on one approach before writing code. For bigger work, start in plan mode.
2. **While working:** work in small steps, and add or update tests that check each
   step still works (`pytest -q tests/`).
3. **After each finished part, before handing code over or pushing:**
   1. `/code-review high --fix` — find and fix bugs
   2. `/simplify` — clean up and simplify
   3. a security check (`/security-review` or the same checks by hand: untrusted
      input, downloads, paths, secrets, dependencies)
   4. run the tests again, then commit and push
4. **Keep this file up to date:** when a new project rule or decision is made,
   add it here, so the project keeps one direction.

## Project rules

* **Honest results only.**
  * Never report a score that could be inflated by leakage.
  * Always de-duplicate (`scripts/04_build_manifest.py`) and split by lesion,
    patient and near-duplicate group (`scripts/06_make_splits.py`).
* **Frozen test sets.**
  * `data/splits/split_v1.csv` is never regenerated.
  * External test sets (`role == external_test`, e.g. DDI) are never used for
    training, tuning or model selection.
* **Report what matters clinically:**
  * per-class sensitivity and specificity
  * malignant-vs-benign sensitivity
  * balanced accuracy
  * results split by skin type (Fitzpatrick I–II / III–IV / V–VI)
  * results on each external dataset
* **One improving model.** New versions warm-start from the current champion and
  are accepted only if they beat it on the frozen tests. No skin-type group may get
  worse. See `docs/design/continual_training.md`.
* **No offline augmentation to disk.** Augment on the fly during training.
* **Wording.** SKINEX is a screening aid and research prototype. It does not
  diagnose, prescribe or replace a doctor; results are for a doctor to review.
* **Data and weights never go into git:** `data/`, `outputs/`, `*.pth`, venv.
  Put large weights in GitHub Releases or Hugging Face.
* **Code runs on the school HPC:**
  * Python 3.9+ compatible
  * every long step is resumable
  * long jobs start with `bash scripts/launch.sh <name> KEY=value ... -- <command>`
    (a systemd user unit, outside code-server) and write logs to `outputs/logs/`
* **10 classes:** defined only in `src/skinex/data/taxonomy.py`. Change them there,
  nowhere else.
* **Weak labels** (decided 2026-12-05): ISIC images labelled only "Benign" or
  "Malignant" (no disease, ~65k, mostly ISIC 2020) are `BEN_UNSPEC` / `MAL_UNSPEC`,
  never OBEN / OMAL. They train only the malignant-vs-benign head and are never in
  the 10-class validation / test metrics. Switch off with `weak_labels: false`.
* **De-duplication rule** (decided 2026-12-06): pHash links are <= 1 bit inside one
  dataset family (all ISIC is one family) and <= 4 bits across families. Inside a
  family, a pHash match between two DIFFERENT known patient ids is ignored (low-detail
  images bridged 126 patients into a 13.7k group). md5 copies are always linked.
  `run_unattended.sh` stops before the split if a group exceeds `--max-group`.
* **Training safety nets** (decided 2026-12-06, after a run sat 15 h on CPU without
  one epoch): training refuses to run without a GPU (`require_gpu: true`); a progress
  line is logged every `log_every` steps; `run_experiments.sh` runs a 2,000-image smoke
  test first and stops any run whose heartbeat is silent for 30 min (`STALL_SEC`).
* **GPU use** (decided 2026-12-06): `run_experiments.sh` MODE=auto — with 2+ models
  waiting, each GPU trains its own model from a shared queue (`accum_scale` keeps the
  effective batch the same); with one model left, all GPUs train it together (DDP).
* **PyTorch build** (found 2026-12-06): the HPC driver supports CUDA 12.8, so torch
  comes from the cu128 index (`torch 2.11.0+cu128`). The default pip wheel was
  cu132, which cannot use the GPU and made training fall back to CPU.
* **Screening round** (decided 2026-12-06): candidate models are compared on a
  class-balanced 30k subsample for 8 epochs (`run_unattended.sh` defaults; every
  rare-class image is kept). Only the winner(s) get a full-data run (`MAX_TRAIN=0`).
  Speed-ups: channels_last, cudnn.benchmark, and gradient checkpointing switched off
  automatically on one GPU when a probe batch shows it fits in memory.
* **Screening operating point** (decided 2026-12-07): the "refer to a doctor" threshold
  is chosen on validation to catch 95% of cancers (`scripts/choose_threshold.py`) and
  applied unchanged to test / external. Report sensitivity, specificity and referrals
  per 1000 at that threshold, not only at 0.5.
* **Long runs must not live inside code-server** (found 2026-12-12): the HPC terminal is
  code-server, a system service (`code-server@student.service`). Every process started
  from it, even with `setsid nohup`, belongs to that service's cgroup, so when the
  service restarts (unattended-upgrades restarted it on Dec 8 06:05 and Dec 12 06:18
  UTC) every training process is killed with no error in the log. Auto-upgrades are
  now off (server admin, 2026-12-12), but long jobs must still start OUTSIDE it, as a
  systemd user unit (`Linger=yes` keeps it alive without a login), via
  `bash scripts/launch.sh <name> KEY=value ... -- <command>` (tested on the HPC).
  Check with `cat /proc/<pid>/cgroup` (must show `user@<uid>.service`, not code-server).
  A killed run resumes from `last.pt`; restart it with `SMOKE=0`.
* **Per-class push** (decided 2026-12-22): only NV passed 90% sensitivity (test: MEL 71,
  BCC 87, SCC 60, AK 66, OMAL 65, NV 93, BKL 64, DF 77, VASC 80, OBEN 84). Steps:
  1. `scripts/calibrate_classes.py <ensemble>`: one bias per class, fitted on validation
     only for balanced accuracy (the screening score is untouched).
  2. Long runs `configs/train/*_long.yaml`: warm-start from the `_e8` runs, 20 epochs,
     `balanced_sampling: 0.5` (each epoch re-drawn, class c ∝ n_c^0.5), half the lr.
  Progress is judged on validation; the test set is opened once at the end.
  **Result (2026-12-24): the long runs did not help.** Best val score: effnetv2 0.7564
  (e8 0.7569), swinv2 0.7631 (e8 0.7587), eva02 0.7511 (e8 0.7529); all stopped early
  as training loss kept falling while validation fell (overfitting repeated rare images).
  The class-bias calibration gave +1.0 point on test and pushed NV under 90%, so it is
  not used. More epochs on the same data is not the way forward.
* **Balanced subsample keeps dark skin** (decided 2026-12-29): `max_train_images` runs
  always keep every `subsample_keep_skin` image (default `["dark(V-VI)"]`) and cap the
  classes over the rest. Next round: swinv2 / eva02 / convnextv2 / effnetv2,
  `EPOCHS=12 MAX_TRAIN=30000` (from ImageNet weights, no warm start), judged on val
  score AND dark-skin balanced accuracy against `ens_full`.
* **New data extends the split, never regenerates it** (decided 2026-12-29):
  `scripts/07_extend_split.py --add <index.csv> --name split_v2 --test-part test_phone`
  copies every split_v1 row unchanged, drops new images that copy (md5 / pHash <= 4
  bits) any base image, groups by lesion / patient, and sends 20% of the new groups to a
  new frozen part `test_phone` (smartphone photos, PAD-UFES-20); the rest train with
  fold -1 (never validation, so val scores stay comparable). Every evaluation script
  scores the parts in `taxonomy.EVAL_PARTS`. Runs on split_v2 set `split:
  data/splits/split_v2.csv`.
  **PAD-UFES-20 is already in ISIC** (found 2027-01-01): 2,272 of 2,298 images match an
  ISIC image (1,968 at 0 bits, all with the same label; 1,910 in train folds, 362 in
  test). It adds no data, so there is no split_v2. `scripts/phone_subset.py <ensemble>`
  scores those smartphone test images and uses PAD's patient ids to check for patients
  in both train and test. Before downloading any "new" dataset, check it is not in ISIC.
* **Round 3 result** (2026-12-30, `*_e12_n30k`): val score up slightly for all four models
  (swinv2 0.7753, eva02 0.7714, convnextv2 0.7681, effnetv2 0.7589; best ensemble
  `ensemble_20261230` 0.7873, was 0.7845; `ens_full` 0.7689).
* **The dark-skin "gap" was one image** (found 2027-01-01): the 63-68% vs 80-85%
  dark-skin balanced accuracy of 30k vs full-data runs came from the single dark-skin NV
  in validation; on all other dark-skin classes swinv2 / eva02 are within 1 image of each
  other. Skin-group balanced accuracy now leaves out classes with n < `MIN_CLASS_N` (5),
  also in the champion gate. Dark-skin validation has only 23 cancers, so small
  differences there prove nothing either way.
* **Test set use** (noted 2027-01-01): test has been scored several times (screening,
  ens_full, ens_all, class bias), so it is no longer a one-time measurement; say so when
  reporting. Never compare our numbers with other devices' as if on the same patients.
* **Image only, no patient data** (user decision 2027-01-01): the app never asks for age,
  sex or other personal details, and the model never needs them: taking a photo must be
  enough (ease of use and privacy). Do not propose metadata inputs again. Next round
  instead: larger image models (`swinv2_large_384`, `convnextv2_large_384`) with the
  round 3 recipe (`EPOCHS=12 MAX_TRAIN=30000`), judged on validation.
* **Two ensembles, two strengths** (2027-01-01, validation): at 95% cancer sensitivity
  `ens_full` has the better screening score (AUC 0.966, specificity 83.5%) than
  `ensemble_20261230` (0.962, 81.3%), which is better at naming the disease (selection score 0.7873 vs
  0.7689). Keep `ens_full` for the "see a doctor" decision until something beats it on
  validation specificity at 95% sensitivity, not only on the selection score.
* **Smartphone photos** (2027-01-01, 362 PAD images in test, no patient shared with
  train): `ensemble_20261230` catches 178/190 cancers (93.7%, CI 89-96%), specificity
  73.3% (CI 66-79%), AUC 0.947; `ens_full`
  184/190 (96.8%, CI 93-99%), specificity 69.8% (CI 63-76%), AUC 0.948. Same source as some training images, so this is not an
  external test; MEL (10) and SCC (30) are too few for a per-class claim.
