"""Clinically meaningful metrics, overall and per skin type."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from skinex.data.taxonomy import ATTRIBUTES, CLASSES, MALIGNANT

MAL_IDX = [CLASSES.index(c) for c in CLASSES if c in MALIGNANT]


def malignant_prob(probs: np.ndarray) -> np.ndarray:
    return probs[:, MAL_IDX].sum(axis=1)


# A skin group's balanced accuracy leaves out classes with fewer images than this: the one
# dark-skin nevus in validation once moved that score by 17 points on its own.
MIN_CLASS_N = 5


def compute_metrics(y: np.ndarray, probs: np.ndarray, groups: Optional[Sequence[str]] = None,
                    mal_threshold: float = 0.5) -> Dict:
    """y: (N,) class index, probs: (N, C). Classes absent from y are left out of averages."""
    y = np.asarray(y)
    pred = probs.argmax(1)
    present = np.unique(y)
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    per_class = {}
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        per_class[c] = {
            "n": int(cm[i].sum()),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
            "specificity": float(tn / (tn + fp)) if tn + fp else None,
            "precision": float(tp / (tp + fp)) if tp + fp else None,
        }
    recalls = [per_class[CLASSES[i]]["sensitivity"] for i in present]
    out = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()) if len(y) else None,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
    try:
        sub = probs[:, present]
        sub = sub / np.clip(sub.sum(1, keepdims=True), 1e-12, None)  # sklearn needs rows summing to 1
        out["macro_auc"] = float(roc_auc_score(y, sub, multi_class="ovr",
                                               labels=present)) if len(present) > 2 else None
    except ValueError:
        out["macro_auc"] = None

    is_mal = np.isin(y, MAL_IDX)
    pm = malignant_prob(probs)
    flag = pm >= mal_threshold
    out["malignant"] = {
        "threshold": mal_threshold,
        "n_malignant": int(is_mal.sum()),
        "sensitivity": float(flag[is_mal].mean()) if is_mal.any() else None,
        "specificity": float((~flag[~is_mal]).mean()) if (~is_mal).any() else None,
        "auc": float(roc_auc_score(is_mal, pm)) if 0 < is_mal.sum() < len(y) else None,
    }
    if groups is not None:
        g = np.asarray(groups)
        out["by_skin_group"] = {}
        for name in sorted(set(g)):
            m = g == name
            if m.sum() == 0:
                continue
            sub = compute_metrics(y[m], probs[m], None, mal_threshold)
            sens = [v["sensitivity"] for v in sub["per_class"].values() if v["n"] >= MIN_CLASS_N]
            out["by_skin_group"][name] = {
                "n": sub["n"], "balanced_accuracy": float(np.mean(sens)) if sens else None,
                "n_malignant": sub["malignant"]["n_malignant"],
                "malignant_sensitivity": sub["malignant"]["sensitivity"],
                "malignant_specificity": sub["malignant"]["specificity"],
            }
    return out


def selection_score(m: Dict) -> float:
    """Single number used to pick the best epoch / model / ensemble on VALIDATION data:
    balanced accuracy, with malignant sensitivity weighted in (missing a cancer is worse
    than a false alarm)."""
    ba = m["balanced_accuracy"] or 0.0
    ms = m["malignant"]["sensitivity"]
    return ba if ms is None else 0.7 * ba + 0.3 * ms


def summary_table(metrics: Dict) -> str:
    rows = ["| class | n | sensitivity | specificity |", "|---|---:|---:|---:|"]
    for c in CLASSES:
        p = metrics["per_class"][c]
        if p["n"] == 0:
            continue
        rows.append(f"| {c} | {p['n']:,} | {_pct(p['sensitivity'])} | {_pct(p['specificity'])} |")
    mal = metrics["malignant"]
    head = (f"- balanced accuracy **{_pct(metrics['balanced_accuracy'])}**, accuracy "
            f"{_pct(metrics['accuracy'])}, macro AUC {_num(metrics.get('macro_auc'))}\n"
            f"- malignant vs benign: sensitivity **{_pct(mal['sensitivity'])}**, specificity "
            f"{_pct(mal['specificity'])}, AUC {_num(mal['auc'])}\n")
    text = head + "\n" + "\n".join(rows)
    if metrics.get("by_skin_group"):
        g = ["", "| skin type | n | balanced acc | malignant sens | malignant spec |",
             "|---|---:|---:|---:|---:|"]
        for k, v in metrics["by_skin_group"].items():
            g.append(f"| {k} | {v['n']:,} | {_pct(v['balanced_accuracy'])} | "
                     f"{_pct(v['malignant_sensitivity'])} | {_pct(v['malignant_specificity'])} |")
        text += "\n" + "\n".join(g)
    return text


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def _num(v) -> str:
    return "–" if v is None else f"{v:.3f}"


def preds_to_frame(df: pd.DataFrame, probs: np.ndarray, heads: Optional[Dict] = None
                   ) -> pd.DataFrame:
    """Columns: p_<class> (10-way softmax) and, when the extra heads are given,
    o_<class> (one-vs-rest), m_malignant (malignant head), a_<attribute>."""
    keep = [c for c in ("path", "label", "y", "skin_group", "group_id") if c in df]
    out = df[keep].copy().reset_index(drop=True)
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = probs[:, i]
    if heads:
        for i, c in enumerate(CLASSES):
            out[f"o_{c}"] = heads["ovr"][:, i]
        out["m_malignant"] = heads["mal"]
        for i, a in enumerate(ATTRIBUTES):
            out[f"a_{a}"] = heads["attr"][:, i]
    return out


SCORE_PREFIXES = ("p_", "o_", "m_", "a_")


def score_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith(SCORE_PREFIXES)]


def frame_to_probs(df: pd.DataFrame) -> np.ndarray:
    return df[[f"p_{c}" for c in CLASSES]].to_numpy(dtype=np.float64)
