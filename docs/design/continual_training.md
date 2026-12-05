# One model that keeps getting better (instead of retraining from zero)

## The problem with v1

* **Offline augmentation to 1M / 6M images** did not add new information. A rotated
  or color-shifted copy of a lesion is still the same lesion. Accuracy went up mainly
  because copies of the same lesion ended up in both train and test (leakage).
  The score measured memorisation, not diagnosis.
* **Every experiment started from zero.** Each run trained a fresh model,
  then the run was closed. Nothing carried over except the `.pth` file, and runs
  were compared on test sets that were not always the same.

## The v2 rules

1. **Augment on the fly, not on disk.** Random flips, rotations, colour and scale
   changes are applied while training, so each epoch sees a different version. This
   gives the same benefit as a 6M-image folder, with no disk use and no copies to leak.
2. **Remove duplicates before splitting** (`scripts/04_build_manifest.py`). Split by
   lesion, patient and near-duplicate group (`scripts/06_make_splits.py`).
3. **Freeze the test set.** `data/splits/split_v1.csv` is written once and never
   regenerated. External test sets (DDI, ...) are never trained on.
4. **One "champion" model that each new version must beat.**

```
            new verified data ─┐
                               ▼
 champion vN ──(load weights)──► fine-tune on old + new data (replay, low LR)
                                         │
                                         ▼
                          evaluate on FROZEN internal test + external tests
                                         │
                 better on malignant sensitivity AND no skin-type group worse?
                         │ yes                               │ no
                         ▼                                   ▼
                champion vN+1 (registry)             keep vN, log why
```

* **Resume, don't restart.** Every run saves a checkpoint each epoch, so a killed
  HPC job continues where it stopped.
* **Warm start.** A new version loads the champion's weights and fine-tunes. It does
  not start from random weights.
* **Replay.** Each fine-tune mixes old data with new data, so the model does not
  forget earlier classes (catastrophic forgetting).
* **Adding a class.** The new classifier head copies the old rows and adds one new
  row. The old knowledge is kept.
* **A better backbone.** The new architecture learns from the champion
  (knowledge distillation) and from the labels, so the old model's knowledge
  carries over.

## "Adding layers" — what helps and what doesn't

Stacking more layers onto one network rarely helps. More data, a better
pretrained backbone and cleaner labels help far more. What we add instead are
**pipeline stages**, each one testable on its own:

| stage | what it adds |
|---|---|
| 1. image-quality gate | rejects dark, blurry or off-target photos before the AI sees them |
| 2. lesion crop | finds the lesion and crops it, so the model sees the same scale every time |
| 3. colour constancy | removes colour casts from different cameras and lights |
| 4. classifier (ensemble) | 10-class prediction, test-time augmentation |
| 5. calibration | makes "80% sure" really mean right ~80% of the time |
| 6. out-of-distribution check | says "not sure — see a doctor" for images unlike the training data |
| 7. explanation | Grad-CAM + ABCD features for the doctor report |

## Self-learning, safely

New images enter training only after a doctor confirms the label (ideally a biopsy).
They enter through the champion/challenger gate above. The model never trains on
its own predictions.
