"""The 12-class label set the demo needs, and mappings into it from ADE20K and NYU Depth V2.

Class ids are stable and shared by the training code, the exported model and the app
(see app/android/.../Classes.kt). Changing the order is a breaking change.
"""

from __future__ import annotations

import re

import numpy as np

IGNORE_INDEX = 255

CLASSES: tuple[str, ...] = (
    "floor",
    "wall",
    "ceiling",
    "door",
    "window",
    "table",
    "chair",
    "sofa",
    "bed",
    "person",
    "stairs",
    "other",
)
NUM_CLASSES = len(CLASSES)
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
OTHER = CLASS_TO_ID["other"]

# RGB palette for visualisation (kept in sync with the app shader palette).
PALETTE = np.array(
    [
        [76, 175, 80],  # floor: green (walkable)
        [158, 158, 158],  # wall
        [224, 224, 224],  # ceiling
        [121, 85, 72],  # door
        [3, 169, 244],  # window
        [255, 152, 0],  # table
        [255, 235, 59],  # chair
        [156, 39, 176],  # sofa
        [233, 30, 99],  # bed
        [244, 67, 54],  # person
        [0, 188, 212],  # stairs
        [96, 125, 139],  # other
    ],
    dtype=np.uint8,
)

# --------------------------------------------------------------------------------------
# ADE20K (SceneParsing 150). Indices are 0-based over the 150 classes, i.e. annotation
# value - 1. Annotation value 0 means "unlabeled" and maps to IGNORE_INDEX.
# --------------------------------------------------------------------------------------
ADE20K_CLASSES: tuple[str, ...] = (
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed", "windowpane", "grass",
    "cabinet", "sidewalk", "person", "earth", "door", "table", "mountain", "plant", "curtain", "chair",
    "car", "water", "painting", "sofa", "shelf", "house", "sea", "mirror", "rug", "field",
    "armchair", "seat", "fence", "desk", "rock", "wardrobe", "lamp", "bathtub", "railing", "cushion",
    "base", "box", "column", "signboard", "chest of drawers", "counter", "sand", "sink", "skyscraper",
    "fireplace", "refrigerator", "grandstand", "path", "stairs", "runway", "case", "pool table",
    "pillow", "screen door", "stairway", "river", "bridge", "bookcase", "blind", "coffee table",
    "toilet", "flower", "book", "hill", "bench", "countertop", "stove", "palm", "kitchen island",
    "computer", "swivel chair", "boat", "bar", "arcade machine", "hovel", "bus", "towel", "light",
    "truck", "tower", "chandelier", "awning", "streetlight", "booth", "television", "airplane",
    "dirt track", "apparel", "pole", "land", "bannister", "escalator", "ottoman", "bottle", "buffet",
    "poster", "stage", "van", "ship", "fountain", "conveyer belt", "canopy", "washer", "plaything",
    "swimming pool", "stool", "barrel", "basket", "waterfall", "tent", "bag", "minibike", "cradle",
    "oven", "ball", "food", "step", "tank", "trade name", "microwave", "pot", "animal", "bicycle",
    "lake", "dishwasher", "screen", "blanket", "sculpture", "hood", "sconce", "vase", "traffic light",
    "tray", "ashcan", "fan", "pier", "crt screen", "plate", "monitor", "bulletin board", "shower",
    "radiator", "glass", "clock", "flag",
)  # fmt: skip
assert len(ADE20K_CLASSES) == 150

_ADE_TO_12_NAMES: dict[str, str] = {
    "floor": "floor",
    "rug": "floor",
    "wall": "wall",
    "ceiling": "ceiling",
    "door": "door",
    "screen door": "door",
    "windowpane": "window",
    "table": "table",
    "desk": "table",
    "coffee table": "table",
    "pool table": "table",
    "kitchen island": "table",
    "chair": "chair",
    "armchair": "chair",
    "swivel chair": "chair",
    "seat": "chair",
    "stool": "chair",
    "sofa": "sofa",
    "bed": "bed",
    "person": "person",
    "stairs": "stairs",
    "stairway": "stairs",
    "step": "stairs",
    "escalator": "stairs",
}


def _build_ade_lut() -> np.ndarray:
    """LUT indexed by raw ADE20K annotation value (0..150) -> 12-class id."""
    lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    for i, name in enumerate(ADE20K_CLASSES):
        lut[i + 1] = CLASS_TO_ID[_ADE_TO_12_NAMES.get(name, "other")]
    return lut


ADE20K_LUT = _build_ade_lut()

# 150x12 0/1 matrix to merge 150-class teacher probabilities into the 12 classes.
ADE20K_MERGE = np.zeros((150, NUM_CLASSES), dtype=np.float32)
for _i in range(150):
    ADE20K_MERGE[_i, ADE20K_LUT[_i + 1]] = 1.0


def map_ade20k(annotation: np.ndarray) -> np.ndarray:
    """Map a raw ADE20K annotation (values 0..150, 0 = unlabeled) to 12-class ids."""
    return ADE20K_LUT[annotation]


# --------------------------------------------------------------------------------------
# NYU Depth V2. The labeled .mat ships 894 free-text class names; we map them by name so
# the mapping needs no extra files. Label 0 = unlabeled -> IGNORE_INDEX.
# --------------------------------------------------------------------------------------
_NYU_NAME_RULES: tuple[tuple[str, str], ...] = (
    # (regex on the normalised name, target class). First match wins.
    (r"^(floor|floor mat|rug|carpet|mat|bath mat|doormat|floor tile)$", "floor"),
    (r"^(wall|wall decoration|wall divider|walls)$", "wall"),
    (r"^(ceiling|ceiling tile)$", "ceiling"),
    (r"^(door|doors|doorway|door frame|closet door|cabinet door\b.*|glass door|sliding door)$", "door"),
    (r"^(window|windows|window frame|window shade)$", "window"),
    (r"^(table|tables|desk|coffee table|end table|side table|dining table|kitchen island|night stand|nightstand|counter table)$", "table"),
    (r"^(chair|chairs|stool|armchair|office chair|bench|swivel chair|high chair|rocking chair|seat)$", "chair"),
    (r"^(sofa|couch|sofa chair|loveseat|futon)$", "sofa"),
    (r"^(bed|beds|bunk bed|crib|baby bed)$", "bed"),
    (r"^(person|people|man|woman|child|baby|girl|boy)$", "person"),
    (r"^(stairs|stair|staircase|step|steps|stairway)$", "stairs"),
)  # fmt: skip
_NYU_COMPILED = [(re.compile(p), c) for p, c in _NYU_NAME_RULES]

# Note: in NYU, cabinet doors and "door knob" etc. are "other"; "cabinet door" is matched above only
# when written exactly so; keep the rule list conservative.


def nyu_name_to_class(name: str) -> int:
    norm = " ".join(name.strip().lower().replace("_", " ").split())
    if norm.startswith("cabinet door"):
        return OTHER
    for pattern, target in _NYU_COMPILED:
        if pattern.match(norm):
            return CLASS_TO_ID[target]
    return OTHER


def build_nyu_lut(names: list[str]) -> np.ndarray:
    """LUT indexed by NYU raw label (0..len(names)) -> 12-class id. names[i] is label i+1."""
    size = max(256, len(names) + 1)
    lut = np.full(size, IGNORE_INDEX, dtype=np.uint8)
    for i, name in enumerate(names):
        lut[i + 1] = nyu_name_to_class(name)
    return lut


def map_nyu(labels: np.ndarray, names: list[str]) -> np.ndarray:
    return build_nyu_lut(names)[labels]


def colorize(seg: np.ndarray) -> np.ndarray:
    """HxW class ids -> HxWx3 uint8 RGB. Ignore pixels are black."""
    out = np.zeros((*seg.shape, 3), dtype=np.uint8)
    valid = seg < NUM_CLASSES
    out[valid] = PALETTE[seg[valid]]
    return out


# Indoor scene categories of ADE20K (sceneCategories.txt) used for the indoor subset.
ADE20K_INDOOR_SCENES = frozenset(
    {
        "bathroom", "bedroom", "kitchen", "living_room", "dining_room", "office", "home_office",
        "corridor", "conference_room", "hotel_room", "staircase", "basement", "attic", "playroom",
        "childs_room", "nursery", "kindergarden_classroom", "classroom", "lobby", "waiting_room",
        "reception", "art_studio", "game_room", "closet", "dorm_room", "laundromat", "pantry",
        "utility_room", "entrance_hall", "hallway", "library_indoor", "bookstore", "restaurant",
        "cafeteria", "bar", "coffee_shop", "shop", "clothing_store", "artists_loft", "television_room",
        "poolroom_home", "recreation_room", "wet_bar", "galley", "kitchenette", "garage_indoor",
        "warehouse_indoor", "gymnasium_indoor", "lecture_room", "computer_room", "home_theater",
        "music_studio", "pub_indoor", "living_room", "bow_window_indoor", "shower", "sauna",
    }
)  # fmt: skip
