"""Champion / challenger: a new model (or ensemble) replaces the current champion only
if it is better on the FROZEN internal test and no skin-type group gets worse."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

MAX_GROUP_DROP = 0.02      # a skin-type group may not lose more than 2 points
MAX_MAL_SENS_DROP = 0.01   # malignant sensitivity may not drop more than 1 point
MIN_GROUP_N = 30           # groups smaller than this are too noisy to judge


def compare(new: Dict, old: Optional[Dict]) -> Tuple[bool, List[str]]:
    """new/old: metrics dicts (compute_metrics) on the same frozen test set."""
    if old is None:
        return True, ["no champion yet"]
    reasons, ok = [], True
    nb, ob = new["balanced_accuracy"] or 0, old["balanced_accuracy"] or 0
    if nb <= ob:
        ok = False
    reasons.append(f"balanced accuracy {100 * ob:.1f}% -> {100 * nb:.1f}%")
    ns, os_ = new["malignant"]["sensitivity"], old["malignant"]["sensitivity"]
    if ns is not None and os_ is not None:
        if ns < os_ - MAX_MAL_SENS_DROP:
            ok = False
        reasons.append(f"malignant sensitivity {100 * os_:.1f}% -> {100 * ns:.1f}%")
    for g, ov in (old.get("by_skin_group") or {}).items():
        nv = (new.get("by_skin_group") or {}).get(g)
        if (nv is None or ov["n"] < MIN_GROUP_N or ov["balanced_accuracy"] is None
                or nv["balanced_accuracy"] is None):
            continue
        drop = ov["balanced_accuracy"] - nv["balanced_accuracy"]
        if drop > MAX_GROUP_DROP:
            ok = False
            reasons.append(f"skin type {g} got worse by {100 * drop:.1f} points")
    for g, ov in (old.get("by_skin_group") or {}).items():   # cancers, whatever their class
        nv = (new.get("by_skin_group") or {}).get(g) or {}
        os_, ns = ov.get("malignant_sensitivity"), nv.get("malignant_sensitivity")
        if ov.get("n_malignant", 0) < MIN_GROUP_N or os_ is None or ns is None:
            continue
        if os_ - ns > MAX_GROUP_DROP:
            ok = False
            reasons.append(f"skin type {g} misses more cancers: sensitivity "
                           f"{100 * os_:.1f}% -> {100 * ns:.1f}%")
    return ok, reasons
