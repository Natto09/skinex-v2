"""SKINEX v2 label taxonomy: 10 classes, and how each source's labels map onto them.

Classes
-------
Malignant / pre-malignant (the ones we must not miss):
    MEL   melanoma (invasive, in situ, NOS)
    BCC   basal cell carcinoma
    SCC   squamous cell carcinoma (invasive + in situ / Bowen's)
    AK    actinic keratosis (pre-cancer)
    OMAL  other malignant (Merkel, Kaposi sarcoma, adnexal carcinoma, lymphoma, ...)
Benign:
    NV    melanocytic nevus
    BKL   benign keratosis (seborrheic keratosis, solar lentigo, LPLK)
    DF    dermatofibroma
    VASC  vascular lesion (angioma, angiokeratoma, pyogenic granuloma, haemorrhage)
    OBEN  other benign / non-neoplastic (cysts, scars, inflammatory, ...)

Why BKL is one class and not "SK" + "solar lentigo": HAM10000 / ISIC 2018-2019
label many images only as "Pigmented benign keratosis", which cannot be split.

Images that are "Indeterminate melanocytic" (atypical Spitz, MELTUMP, ...) are
dropped: their ground truth is uncertain even for pathologists.

Weak labels: many ISIC images (mostly ISIC 2020) say only "Benign" or "Malignant"
with no disease. They are NOT put into OBEN / OMAL (most "Benign" ones are probably
nevi, so that would teach the model nevus = other benign). They keep a weak label,
train only the malignant-vs-benign head, and are left out of the 10-class metrics.
"""
from __future__ import annotations

from typing import Optional

CLASSES = ["MEL", "BCC", "SCC", "AK", "OMAL", "NV", "BKL", "DF", "VASC", "OBEN"]
MALIGNANT = {"MEL", "BCC", "SCC", "OMAL"}
PRECANCER = {"AK"}

# weak label -> target for the malignant head (1 = malignant)
BENIGN_UNSPECIFIED, MALIGNANT_UNSPECIFIED = "BEN_UNSPEC", "MAL_UNSPEC"
WEAK_LABELS = {BENIGN_UNSPECIFIED: 0, MALIGNANT_UNSPECIFIED: 1}


def is_malignant_label(label) -> bool:
    return label in MALIGNANT or WEAK_LABELS.get(label) == 1

CLASS_NAMES = {
    "MEL": ("Melanoma", "มะเร็งผิวหนังชนิดเมลาโนมา"),
    "BCC": ("Basal cell carcinoma", "มะเร็งผิวหนังชนิดเบซัลเซลล์"),
    "SCC": ("Squamous cell carcinoma", "มะเร็งผิวหนังชนิดสความัสเซลล์"),
    "AK": ("Actinic keratosis", "ผื่นแดดเรื้อรัง (ระยะก่อนมะเร็ง)"),
    "OMAL": ("Other malignant", "มะเร็งผิวหนังชนิดอื่น"),
    "NV": ("Melanocytic nevus", "ไฝ"),
    "BKL": ("Benign keratosis", "กระเนื้อ / กระแดด"),
    "DF": ("Dermatofibroma", "ก้อนพังผืดใต้ผิวหนัง"),
    "VASC": ("Vascular lesion", "รอยโรคหลอดเลือด"),
    "OBEN": ("Other benign", "รอยโรคไม่อันตรายชนิดอื่น"),
}

# --------------------------------------------------------------------------- ISIC
# Rules are checked in order against the full hierarchical diagnosis path
# "diagnosis_1:diagnosis_2:...:diagnosis_5". First match wins.
_ISIC_RULES = [
    ("Indeterminate melanocytic proliferations", None),  # drop
    ("Malignant melanocytic proliferations (Melanoma)", "MEL"),
    ("Basal cell carcinoma", "BCC"),
    ("Baso-squamous carcinoma", "BCC"),
    ("Squamous cell carcinoma", "SCC"),
    ("Bowenoid papulosis", "SCC"),
    ("Solar or actinic keratosis", "AK"),
    ("Solar or actinic cheilitis", "AK"),
    ("Seborrheic keratosis", "BKL"),
    ("Solar lentigo", "BKL"),
    ("Lichen planus like keratosis", "BKL"),
    ("Pigmented benign keratosis", "BKL"),
    ("Benign melanocytic proliferations:Nevus", "NV"),
    ("Benign melanocytic proliferations:Lentigo simplex", "NV"),
    ("Dermatofibroma", "DF"),
    ("Benign soft tissue proliferations - Vascular", "VASC"),
    ("Hemorrhagic lesions", "VASC"),
]


def map_isic(d1: Optional[str], d2: Optional[str] = None, d3: Optional[str] = None,
             d4: Optional[str] = None, d5: Optional[str] = None) -> Optional[str]:
    """Map an ISIC hierarchical diagnosis to a SKINEX class (None = drop)."""
    parts = [p for p in (d1, d2, d3, d4, d5) if isinstance(p, str) and p.strip()]
    if not parts:
        return None
    path = ":".join(parts)
    for needle, cls in _ISIC_RULES:
        if needle in path:
            return cls
    top = parts[0]
    if top == "Malignant":
        return MALIGNANT_UNSPECIFIED if len(parts) == 1 else "OMAL"
    if top == "Benign":
        return BENIGN_UNSPECIFIED if len(parts) == 1 else "OBEN"
    return None  # "Indeterminate" without a usable sub-type


# -------------------------------------------------------------------- PAD-UFES-20
PAD_UFES_MAP = {"MEL": "MEL", "BCC": "BCC", "SCC": "SCC", "ACK": "AK", "NEV": "NV", "SEK": "BKL"}

# ------------------------------------------------------------------ Fitzpatrick17k
# Only lesion-type labels are mapped to a specific class; every other label falls
# back to its "three_partition_label" (malignant -> OMAL, benign/non-neoplastic -> OBEN).
FITZ17K_MAP = {
    "melanoma": "MEL",
    "malignant melanoma": "MEL",
    "superficial spreading melanoma ssm": "MEL",
    "lentigo maligna": "MEL",
    "basal cell carcinoma": "BCC",
    "basal cell carcinoma morpheiform": "BCC",
    "solid cystic basal cell carcinoma": "BCC",
    "squamous cell carcinoma": "SCC",
    "actinic keratosis": "AK",
    "seborrheic keratosis": "BKL",
    "nevocytic nevus": "NV",
    "congenital nevus": "NV",
    "halo nevus": "NV",
    "dysplastic nevus": "NV",
    "dermatofibroma": "DF",
    "pyogenic granuloma": "VASC",
    "port wine stain": "VASC",
    "kaposi sarcoma": "OMAL",
    "mycosis fungoides": "OMAL",
}


def map_fitz17k(label: str, three_partition: str) -> Optional[str]:
    label = (label or "").strip().lower()
    if label in FITZ17K_MAP:
        return FITZ17K_MAP[label]
    tp = (three_partition or "").strip().lower()
    if tp == "malignant":
        return "OMAL"
    if tp in ("benign", "non-neoplastic"):
        return "OBEN"
    return None


# --------------------------------------------------------------------------- DDI
# DDI is external-test only. Its "disease" strings are free text, so map by keyword.
_DDI_KEYWORDS = [  # DDI writes names like "melanocytic-nevi"; order matters
    ("melanoma", "MEL"), ("lentigo-maligna", "MEL"), ("lentigo maligna", "MEL"),
    ("basal-cell", "BCC"), ("basal cell", "BCC"),
    ("squamous", "SCC"), ("keratoacanthoma", "SCC"),
    ("actinic", "AK"), ("seborrheic", "BKL"), ("solar-lentigo", "BKL"), ("solar lentigo", "BKL"),
    ("nevus", "NV"), ("nevi", "NV"), ("dermatofibroma", "DF"), ("hemangioma", "VASC"),
    ("pyogenic", "VASC"), ("angioma", "VASC"),
]


def map_ddi(disease: str, malignant: bool) -> Optional[str]:
    d = (disease or "").lower()
    for kw, cls in _DDI_KEYWORDS:
        if kw in d:
            return cls
    return "OMAL" if malignant else "OBEN"


def fitzpatrick_group(value) -> str:
    """Collapse Fitzpatrick I-VI (or 1-6, or DDI's 12/34/56) into light / medium / dark."""
    if value is None:
        return "unknown"
    s = str(value).strip().upper()
    roman = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
    n = roman.get(s)
    if n is None:
        try:
            f = float(s)
        except ValueError:
            return "unknown"
        if f in (12, 34, 56):  # DDI encoding
            n = int(str(int(f))[0])
        elif 1 <= f <= 6:
            n = int(f)
        else:
            return "unknown"
    return "light(I-II)" if n <= 2 else ("medium(III-IV)" if n <= 4 else "dark(V-VI)")


# ---------------------------------------------------------------- dermoscopic features
# ISIC 2018 Task 2 attributes, used by the "characteristics" head and the doctor report.
ATTRIBUTES = ["pigment_network", "negative_network", "streaks", "milia_like_cyst", "globules"]
ATTRIBUTE_NAMES = {
    "pigment_network": ("Pigment network", "ร่างแหเม็ดสี"),
    "negative_network": ("Negative network", "ร่างแหสีจาง (negative network)"),
    "streaks": ("Streaks", "เส้นรัศมีที่ขอบ (streaks)"),
    "milia_like_cyst": ("Milia-like cysts", "จุดขาวคล้ายสิวหิน (milia-like cysts)"),
    "globules": ("Dots / globules", "จุดและก้อนกลมเม็ดสี (globules)"),
}


# parts that are only predicted and scored, never trained on. test_phone: smartphone
# photos added by scripts/07_extend_split.py (frozen like test).
EVAL_PARTS = ("val", "test", "test_phone", "external_test")
