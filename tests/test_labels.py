import numpy as np

from pocketvision.data.labels import (
    ADE20K_CLASSES,
    ADE20K_MERGE,
    CLASS_TO_ID,
    CLASSES,
    IGNORE_INDEX,
    NUM_CLASSES,
    PALETTE,
    colorize,
    map_ade20k,
    map_nyu,
    nyu_name_to_class,
)


def test_twelve_classes_in_spec_order():
    assert CLASSES == (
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
    assert NUM_CLASSES == 12 and PALETTE.shape == (12, 3)


def test_ade20k_mapping_known_classes():
    # Annotation values are 1-based (0 = unlabeled).
    def ann(name):
        return ADE20K_CLASSES.index(name) + 1

    raw = np.array(
        [
            [0, ann("wall"), ann("floor"), ann("rug")],
            [ann("armchair"), ann("stairway"), ann("sky"), ann("person")],
        ]
    )
    out = map_ade20k(raw)
    expect = [
        [IGNORE_INDEX, CLASS_TO_ID["wall"], CLASS_TO_ID["floor"], CLASS_TO_ID["floor"]],
        [CLASS_TO_ID["chair"], CLASS_TO_ID["stairs"], CLASS_TO_ID["other"], CLASS_TO_ID["person"]],
    ]
    assert out.tolist() == expect


def test_ade20k_merge_matrix_is_a_partition():
    assert ADE20K_MERGE.shape == (150, 12)
    assert np.all(ADE20K_MERGE.sum(1) == 1)
    # Every one of the 12 classes receives at least one ADE class.
    assert np.all(ADE20K_MERGE.sum(0) >= 1)


def test_nyu_name_mapping():
    assert nyu_name_to_class("floor mat") == CLASS_TO_ID["floor"]
    assert nyu_name_to_class("Night Stand") == CLASS_TO_ID["table"]
    assert nyu_name_to_class("couch") == CLASS_TO_ID["sofa"]
    assert nyu_name_to_class("cabinet door") == CLASS_TO_ID["other"]
    assert nyu_name_to_class("lamp") == CLASS_TO_ID["other"]
    names = ["wall", "floor", "lamp"]
    out = map_nyu(np.array([[0, 1, 2, 3]]), names)
    assert out.tolist() == [[IGNORE_INDEX, CLASS_TO_ID["wall"], CLASS_TO_ID["floor"], CLASS_TO_ID["other"]]]


def test_colorize_ignores_void():
    rgb = colorize(np.array([[0, IGNORE_INDEX]], dtype=np.uint8))
    assert rgb[0, 0].tolist() == PALETTE[0].tolist() and rgb[0, 1].tolist() == [0, 0, 0]
