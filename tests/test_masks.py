from pathlib import Path

import numpy as np

from surgseg.data.masks import build_lut, colorize, load_mapping, mask_to_label

# The real mapping file lives in the repo, so tests can use it
MAPPING = Path(__file__).parents[1] / "configs" / "class_mapping.yaml"


def test_mapping_has_13_classes_with_ids_0_to_12():
    code_to_id, names, ignore, known_ignore = load_mapping(MAPPING)
    assert sorted(code_to_id.values()) == list(range(13))
    assert len(set(code_to_id)) == 13          # no code used twice
    assert ignore == 255


def test_known_codes_become_class_ids():
    code_to_id, _, ignore, known_ignore = load_mapping(MAPPING)
    lut = build_lut(code_to_id, ignore)
    mask = np.array([[50, 21], [22, 5]], dtype=np.uint8)
    label = mask_to_label(mask, lut, ignore, known_ignore)
    assert label.tolist() == [[0, 2], [10, 12]]


def test_unknown_codes_become_ignore_and_warn(capsys):
    code_to_id, _, ignore, known_ignore = load_mapping(MAPPING)
    lut = build_lut(code_to_id, ignore)
    mask = np.array([[50, 99], [255, 0]], dtype=np.uint8)
    label = mask_to_label(mask, lut, ignore, known_ignore)
    assert label.tolist() == [[0, 255], [255, 255]]
    printed = capsys.readouterr().out
    assert "99" in printed                      # 99 is reported...
    assert "255" not in printed.split("codes")[1]   # ...but the known 255 is not


def test_labels_only_contain_valid_values():
    code_to_id, _, ignore, known_ignore = load_mapping(MAPPING)
    lut = build_lut(code_to_id, ignore)
    mask = np.arange(256, dtype=np.uint8).reshape(16, 16)   # every possible code
    label = mask_to_label(mask, lut, ignore, known_ignore)
    assert set(np.unique(label).tolist()) <= set(range(13)) | {255}


def test_colorize_shape():
    label = np.array([[0, 5], [255, 12]], dtype=np.uint8)
    rgb = colorize(label)
    assert rgb.shape == (2, 2, 3) and rgb.dtype == np.uint8
    assert rgb[1, 0].tolist() == [255, 255, 255]   # ignore is white