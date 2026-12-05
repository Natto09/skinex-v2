"""Combine all layers — base ensemble, one-vs-rest head, malignant head, pair experts —
and search for the combination that works best ("จับคู่ทุกชั้นใหม่").

Each layer is a small, explainable adjustment of the 10 class probabilities:

  ovr   p_c <- p_c * o_c^gamma, renormalised. The per-disease experts sharpen or veto.
  mal   shift the total malignant probability toward the malignant head:
        target = (1-beta) * sum(p_malignant) + beta * m_malignant
  pair  only when the current top-2 classes are exactly that pair and the decision is
        close (margin < m): mix the two probabilities with the pair expert's
        (alpha = how much to trust the expert). Everything else is left untouched,
        so a pair expert can never pull an image into a pair it does not belong to.

Search (on VALIDATION only): layers are tried one at a time in order; for each layer
every option is scored. The best option is kept only if it beats the current stack on
the whole validation set AND on each random half of it (a guard against picking
noise). Two passes. The frozen test set is scored once, at the end.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from skinex.data.taxonomy import CLASSES, MALIGNANT
from skinex.training.metrics import compute_metrics, frame_to_probs, selection_score

MAL_IDX = [CLASSES.index(c) for c in CLASSES if c in MALIGNANT]
BEN_IDX = [i for i in range(len(CLASSES)) if i not in MAL_IDX]
EPS = 1e-9

OVR_GAMMAS = [0.25, 0.5, 1.0, 2.0]
MAL_BETAS = [0.25, 0.5, 0.75]
PAIR_ALPHAS = [0.25, 0.5, 0.75, 1.0]
PAIR_MARGINS = [0.2, 0.5, 1.0]


@dataclass
class Layer:
    kind: str                       # "ovr" | "mal" | "pair"
    params: Dict[str, float] = field(default_factory=dict)
    pair: Optional[Tuple[str, str]] = None

    @property
    def name(self) -> str:
        return f"pair {self.pair[0]}-{self.pair[1]}" if self.kind == "pair" else self.kind


# ----------------------------------------------------------------------------- layers
def apply_ovr(p: np.ndarray, o: np.ndarray, gamma: float) -> np.ndarray:
    q = p * np.clip(o, EPS, 1) ** gamma
    return q / q.sum(1, keepdims=True)


def apply_mal(p: np.ndarray, m: np.ndarray, beta: float) -> np.ndarray:
    pm = p[:, MAL_IDX].sum(1)
    target = (1 - beta) * pm + beta * m
    q = p.copy()
    q[:, MAL_IDX] *= (target / np.clip(pm, EPS, None))[:, None]
    q[:, BEN_IDX] *= ((1 - target) / np.clip(1 - pm, EPS, None))[:, None]
    return q / q.sum(1, keepdims=True)


def apply_pair(p: np.ndarray, expert: np.ndarray, a: str, b: str, alpha: float,
               margin: float) -> np.ndarray:
    """expert: the pair expert's class probabilities (N, 10); only columns a, b are used."""
    ia, ib = CLASSES.index(a), CLASSES.index(b)
    top2 = np.argsort(-p, 1)[:, :2]
    in_pair = ((top2[:, 0] == ia) & (top2[:, 1] == ib)) | ((top2[:, 0] == ib) & (top2[:, 1] == ia))
    s = p[:, ia] + p[:, ib]
    close = np.abs(p[:, ia] - p[:, ib]) / np.clip(s, EPS, None) < margin
    use = in_pair & close
    ea = expert[:, ia] / np.clip(expert[:, ia] + expert[:, ib], EPS, None)
    q = p.copy()
    new_a = s * ((1 - alpha) * p[:, ia] / np.clip(s, EPS, None) + alpha * ea)
    q[use, ia] = new_a[use]
    q[use, ib] = s[use] - new_a[use]
    return q


def apply_layer(p: np.ndarray, layer: Layer, comp: Dict[str, np.ndarray]) -> np.ndarray:
    if layer.kind == "ovr":
        return apply_ovr(p, comp["ovr"], layer.params["gamma"])
    if layer.kind == "mal":
        return apply_mal(p, comp["mal"], layer.params["beta"])
    a, b = layer.pair
    return apply_pair(p, comp[f"pair_{a}_{b}"], a, b, layer.params["alpha"], layer.params["margin"])


def apply_stack(layers: List[Layer], comp: Dict[str, np.ndarray]) -> np.ndarray:
    p = comp["base"]
    for layer in layers:
        p = apply_layer(p, layer, comp)
    return p


# ----------------------------------------------------------------------------- inputs
def components(base: pd.DataFrame, experts: Dict[Tuple[str, str], pd.DataFrame]
               ) -> Dict[str, np.ndarray]:
    """base: ensemble preds frame (p_, o_, m_ columns). experts: pair -> expert preds
    frame on the same images."""
    comp = {"base": frame_to_probs(base)}
    if all(f"o_{c}" in base for c in CLASSES):
        comp["ovr"] = base[[f"o_{c}" for c in CLASSES]].to_numpy(dtype=np.float64)
    if "m_malignant" in base:
        comp["mal"] = base["m_malignant"].to_numpy(dtype=np.float64)
    for (a, b), f in experts.items():
        if list(f.path) != list(base.path):
            raise ValueError(f"pair expert {a}-{b} predicted different images than the base")
        comp[f"pair_{a}_{b}"] = frame_to_probs(f)
    return comp


def halves(preds: pd.DataFrame) -> np.ndarray:
    """Stable random half per lesion group (all photos of one lesion in the same half);
    falls back to the image path for prediction files without group_id."""
    keys = preds.group_id.astype(str) if "group_id" in preds else preds.path
    return np.array([int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 for k in keys])


# ----------------------------------------------------------------------------- search
def layer_names(comp: Dict[str, np.ndarray], pairs: List[Tuple[str, str]]) -> List[str]:
    return [g[0].name for g in _candidates(comp, pairs)]


def _candidates(comp: Dict[str, np.ndarray], pairs: List[Tuple[str, str]]) -> List[List[Layer]]:
    groups = []
    if "ovr" in comp:
        groups.append([Layer("ovr", {"gamma": g}) for g in OVR_GAMMAS])
    if "mal" in comp:
        groups.append([Layer("mal", {"beta": b}) for b in MAL_BETAS])
    for a, b in pairs:
        if f"pair_{a}_{b}" in comp:
            groups.append([Layer("pair", {"alpha": al, "margin": m}, (a, b))
                           for al in PAIR_ALPHAS for m in PAIR_MARGINS])
    return groups


def search(y: np.ndarray, comp: Dict[str, np.ndarray], pairs: List[Tuple[str, str]],
           half: np.ndarray, passes: int = 2, min_gain: float = 1e-4
           ) -> Tuple[List[Layer], List[Dict]]:
    """Greedy layer search. Returns (chosen layers, ablation trace)."""
    def score(p, mask=None):
        if mask is None:
            return selection_score(compute_metrics(y, p))
        return selection_score(compute_metrics(y[mask], p[mask]))

    chosen: List[Layer] = []
    cur = comp["base"]
    cur_s = score(cur)
    trace = [{"layer": "base ensemble", "params": {}, "val_score": cur_s, "gain": 0.0}]
    for _ in range(passes):
        changed = False
        for group in _candidates(comp, pairs):
            name = group[0].name
            if any(l.name == name for l in chosen):
                continue
            best = max(group, key=lambda l: score(apply_layer(cur, l, comp)))
            new = apply_layer(cur, best, comp)
            s = score(new)
            both_halves = all(score(new, half == h) >= score(cur, half == h) for h in (0, 1))
            if s > cur_s + min_gain and both_halves:
                chosen.append(best)
                trace.append({"layer": best.name, "params": best.params, "val_score": s,
                              "gain": s - cur_s})
                cur, cur_s, changed = new, s, True
        if not changed:
            break
    return chosen, trace


def to_json(layers: List[Layer]) -> List[Dict]:
    return [{"kind": l.kind, "params": l.params, "pair": list(l.pair) if l.pair else None}
            for l in layers]


def from_json(spec: List[Dict]) -> List[Layer]:
    return [Layer(d["kind"], d["params"], tuple(d["pair"]) if d["pair"] else None) for d in spec]
