"""Find the best combination of trained models ("จับคู่โมเดล").

Greedy ensemble selection (Caruana et al., 2004): start empty, repeatedly add the
model (repeats allowed = weighting) that most improves the VALIDATION score of the
averaged probabilities; stop when nothing helps. Uses only validation predictions,
so the frozen test set stays an honest final check.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from skinex.training.metrics import SCORE_PREFIXES, compute_metrics, frame_to_probs, selection_score


def load_run_preds(run_dir: Path, part: str) -> pd.DataFrame:
    return pd.read_csv(run_dir / f"preds_{part}.csv")


def aligned(frames: Dict[str, pd.DataFrame]) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Make sure every run predicted the same images in the same order."""
    names = list(frames)
    ref = frames[names[0]]
    for n in names[1:]:
        if list(frames[n].path) != list(ref.path):
            raise ValueError(f"run {n!r} predicted different images than {names[0]!r} "
                             "(different split or val_fold?)")
    return ref.y.values, ref.skin_group.values, {n: frame_to_probs(f) for n, f in frames.items()}


def greedy_select(y: np.ndarray, probs: Dict[str, np.ndarray], max_steps: int = 20
                  ) -> Tuple[Dict[str, float], List[Tuple[str, float]]]:
    """Return (weights per run, [(added run, score after adding)])."""
    chosen: List[str] = []
    total = None
    best_score, trace = -1.0, []
    for _ in range(max_steps):
        cand = []
        for name, p in probs.items():
            mix = p if total is None else (total + p) / (len(chosen) + 1)
            cand.append((selection_score(compute_metrics(y, mix)), name))
        score, name = max(cand)
        if score <= best_score + 1e-6:
            break
        chosen.append(name)
        total = probs[name].copy() if total is None else total + probs[name]
        best_score = score
        trace.append((name, score))
    counts = Counter(chosen)
    return {n: c / len(chosen) for n, c in counts.items()}, trace


def combine(probs: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    return sum(w * probs[n] for n, w in weights.items())


def combine_frames(frames: Dict[str, pd.DataFrame], weights: Dict[str, float]) -> pd.DataFrame:
    """Weighted average of every score column (class probs and all extra heads)."""
    aligned(frames)
    ref = next(iter(frames.values()))
    out = ref[[c for c in ref.columns if not c.startswith(SCORE_PREFIXES)]].copy()
    cols = [c for c in ref.columns if c.startswith(SCORE_PREFIXES)
            and all(c in f for f in frames.values())]
    for c in cols:
        out[c] = sum(w * frames[n][c].to_numpy() for n, w in weights.items())
    return out
