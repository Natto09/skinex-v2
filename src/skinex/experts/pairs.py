"""Which diseases look alike, and what separates them.

Step 1: CLINICAL_PAIRS are look-alike pairs from dermoscopy knowledge, chosen before
any model is trained. Each one comes with the features that tell the two apart. The
doctor report uses these, and each pair gets its own expert model.

Step 2: `confusion_pairs` adds the pairs the trained models actually confuse on the
validation set, ranked by how often.

The final list = clinical pairs ∪ top data-driven pairs, highest risk first.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from skinex.data.taxonomy import CLASSES, MALIGNANT, PRECANCER


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    why_similar: str
    how_to_tell: str

    @property
    def key(self) -> str:
        return f"{self.a}_{self.b}"

    @property
    def crosses_cancer_line(self) -> bool:
        """True if mixing the two up means a cancer could be called benign."""
        risky = MALIGNANT | PRECANCER
        return (self.a in risky) != (self.b in risky)


CLINICAL_PAIRS: List[Pair] = [
    Pair("MEL", "NV",
         "both melanocytic (made of pigment cells); an atypical / dysplastic nevus and an "
         "early melanoma can look almost the same",
         "melanoma: asymmetry of colour and structure, atypical pigment network, irregular "
         "streaks, blue-white veil, regression (white scar-like areas), >3 colours. "
         "nevus: symmetric, regular network or globules, 1-2 colours"),
    Pair("MEL", "BKL",
         "pigmented seborrheic keratosis, solar lentigo and LPLK are dark and irregular; "
         "lentigo maligna on the face looks like solar lentigo",
         "BKL: milia-like cysts, comedo-like openings, fissures/ridges (cerebriform), "
         "fingerprint pattern, sharp moth-eaten border. melanoma: atypical network, "
         "asymmetric follicular pigmentation, rhomboidal structures, annular-granular dots"),
    Pair("BCC", "BKL",
         "pigmented BCC and seborrheic keratosis are both brown/grey raised lesions in "
         "older sun-exposed skin",
         "BCC: arborizing (tree-like) vessels, leaf-like areas, blue-grey ovoid nests, "
         "spoke-wheel areas, ulceration, no pigment network. BKL: milia-like cysts, "
         "comedo openings, hairpin vessels with white halo"),
    Pair("AK", "SCC",
         "a continuum: actinic keratosis can turn into SCC in situ (Bowen's) and then "
         "invasive SCC",
         "AK: 'strawberry' pattern (red pseudo-network around white follicles), surface "
         "scale. SCC: glomerular / dotted vessels in clusters, white circles, central "
         "keratin mass, ulceration, more elevation"),
    Pair("BCC", "SCC",
         "both non-melanoma skin cancers of keratinocytes; nodular, pink, ulcerated forms "
         "overlap",
         "BCC: arborizing vessels, translucent pearly border, blue-grey nests. SCC: "
         "keratin / scale, glomerular or hairpin vessels, white structureless areas"),
    Pair("AK", "BKL",
         "flat pigmented AK on the face vs solar lentigo / LPLK / flat seborrheic keratosis",
         "AK: scale, strawberry pattern, red background. BKL: sharp border, fingerprint "
         "or moth-eaten edge, milia-like cysts, no erythema"),
    Pair("NV", "DF",
         "dermal / congenital nevus and dermatofibroma are both firm, tan-brown papules",
         "DF: central white scar-like patch with a delicate peripheral pigment network, "
         "dimple sign when pinched. nevus: globules / cobblestone, no central white patch"),
    Pair("MEL", "VASC",
         "thrombosed angioma / angiokeratoma is dark blue-black and can mimic nodular "
         "melanoma",
         "VASC: red-blue-purple lacunae (round compartments) separated by white septa. "
         "melanoma: blue-white veil, atypical vessels, no lacunae"),
    Pair("OMAL", "VASC",
         "Kaposi sarcoma (common in parts of Africa) is purple and vascular, like benign "
         "vascular lesions",
         "Kaposi: rainbow pattern, bluish-red homogeneous area, scaly surface, often "
         "multiple lesions on legs. benign vascular: well-defined lacunae"),
]


def canonical(a: str, b: str) -> Tuple[str, str]:
    """Same order as CLASSES, so (NV, MEL) and (MEL, NV) are the same pair."""
    return (a, b) if CLASSES.index(a) < CLASSES.index(b) else (b, a)


def confusion_pairs(y: np.ndarray, probs: np.ndarray, top: int = 6,
                    min_count: int = 5) -> List[Tuple[str, str, float]]:
    """Pairs the model mixes up on validation, by how often a true-a is called b plus
    true-b called a, divided by the two classes' sizes. Pairs that cross the
    cancer / not-cancer line count double (missing a cancer is the costly error)."""
    pred = probs.argmax(1)
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y, pred), 1)
    scores = []
    risky = {CLASSES.index(c) for c in MALIGNANT | PRECANCER}
    for i in range(n):
        for j in range(i + 1, n):
            count = cm[i, j] + cm[j, i]
            if count < min_count:
                continue
            rate = cm[i, j] / max(1, cm[i].sum()) + cm[j, i] / max(1, cm[j].sum())
            weight = 2.0 if (i in risky) != (j in risky) else 1.0
            scores.append((CLASSES[i], CLASSES[j], float(rate * weight)))
    return sorted(scores, key=lambda s: -s[2])[:top]


def final_pairs(data_pairs: Sequence[Tuple[str, str, float]],
                class_counts: dict, min_images: int = 200) -> List[Pair]:
    """Clinical pairs + data-driven pairs, keeping only pairs with enough training
    images in BOTH classes to train an expert."""
    known = {canonical(p.a, p.b): p for p in CLINICAL_PAIRS}
    out = []
    for a, b, _ in data_pairs:
        a, b = canonical(a, b)
        out.append(known.get((a, b)) or Pair(a, b, "confused by the model on validation",
                                             "learned by the pair expert"))
    for p in CLINICAL_PAIRS:
        if canonical(p.a, p.b) not in {canonical(q.a, q.b) for q in out}:
            out.append(p)
    ok = [p for p in out if min(class_counts.get(p.a, 0), class_counts.get(p.b, 0)) >= min_images]
    return sorted(ok, key=lambda p: not p.crosses_cancer_line)
