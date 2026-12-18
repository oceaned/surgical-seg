from pathlib import Path

import pytest

from surgseg.data.index import Frame
from surgseg.data.split import SETS, load_split, split_frames

SPLIT = Path(__file__).parents[1] / "configs" / "split.yaml"


# ---- tests of the decision (the real split file) ----

def test_real_split_sets_do_not_overlap():
    split = load_split(SPLIT)
    train, val, test = (set(split[name]) for name in SETS)
    assert not (train & val) and not (train & test) and not (val & test)


def test_real_split_uses_all_17_videos():
    split = load_split(SPLIT)
    assert sum(len(split[name]) for name in SETS) == 17


def test_rare_class_videos_stay_in_train():
    split = load_split(SPLIT)
    assert {"video01", "video09", "video12"} <= set(split["train"])


# ---- tests of the code (fake inputs) ----

def fake_frames(videos):
    """One Frame per video name; the paths don't need to exist."""
    return [Frame(video_id=v, clip_id=f"{v}_00000", frame_num=0,
                  image=Path("img.png"), watershed=Path("mask.png")) for v in videos]


def test_load_split_refuses_a_video_in_two_sets(tmp_path):
    path = tmp_path / "split.yaml"
    path.write_text("train: [video01, video02]\nval: [video02]\ntest: [video03]\n")
    with pytest.raises(ValueError):
        load_split(path)


def test_split_frames_puts_every_frame_in_exactly_one_set():
    split = {"train": ["video01", "video02"], "val": ["video03"], "test": ["video04"]}
    frames = fake_frames(["video01", "video02", "video03", "video04", "video01"])
    sets = split_frames(frames, split)
    assert [f.video_id for f in sets["train"]] == ["video01", "video02", "video01"]
    assert [f.video_id for f in sets["val"]] == ["video03"]
    assert [f.video_id for f in sets["test"]] == ["video04"]
    assert sum(len(sets[name]) for name in SETS) == len(frames)


def test_split_frames_refuses_an_unknown_video():
    split = {"train": ["video01"], "val": ["video02"], "test": ["video03"]}
    with pytest.raises(ValueError):
        split_frames(fake_frames(["video01", "video99"]), split)