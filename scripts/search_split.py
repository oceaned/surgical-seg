"""Search all train/val/test splits by video and rank them."""

import csv
from itertools import combinations

# ---- The rules ----
FIXED_TRAIN = {"video01", "video09", "video12"}     # option A
N_VAL, N_TEST = 2, 3
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
REQUIRED = ["L-hook Electrocautery", "Gastrointestinal Tract"]   # needed in val AND test
MIN_FRAMES = 20     # a class counts as present in a video only from 20 frames up

# Classes that can be both trained and tested with option A
EVALUABLE = ["Black Background", "Abdominal Wall", "Liver", "Gastrointestinal Tract",
             "Fat", "Grasper", "L-hook Electrocautery", "Gallbladder"]

def load_stats(path):
    """per_video_stats.csv -> {video: {"frames": n, "<class name>": frames with it, ...}}"""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["video"]: {k: int(v) for k, v in r.items() if k != "video"} for r in rows}


def has_class(stats, videos, cls):
    """True if at least one of `videos` really contains class `cls`."""
    return any(stats[v][cls] >= MIN_FRAMES for v in videos)


def is_valid(stats, val, test):
    """Hard rules: val and test each contain every REQUIRED class."""
    return all(has_class(stats, s, c) for s in (val, test) for c in REQUIRED)


def shares(stats, train, val, test):
    """Share of all frames in each set."""
    total = sum(stats[v]["frames"] for v in stats)
    return {name: sum(stats[v]["frames"] for v in videos) / total
            for name, videos in (("train", train), ("val", val), ("test", test))}


def proportion_error(sh):
    """How far from the target: sum of the gaps, e.g. 0.02 = 2 percentage points in total."""
    return sum(abs(sh[name] - TARGET[name]) for name in TARGET)


def weakest_class(stats, videos):
    """Frames of the least-represented evaluable class in these videos."""
    return min(sum(stats[v][c] for v in videos) for c in EVALUABLE)

def main():
    stats = load_stats("outputs/per_video_stats.csv")
    free = sorted(set(stats) - FIXED_TRAIN)

    results = []
    n_checked = 0
    for test in combinations(free, N_TEST):
        rest = [v for v in free if v not in test]
        for val in combinations(rest, N_VAL):
            n_checked += 1
            if not is_valid(stats, val, test):
                continue
            train = sorted(set(stats) - set(val) - set(test))
            sh = shares(stats, train, val, test)
            results.append((proportion_error(sh), val, test, sh, 
                            weakest_class(stats, test), weakest_class(stats, val)))

    results.sort(key=lambda r: (round(r[0], 3), -r[4], -r[5]))       # smallest error first
    print(f"{n_checked} splits checked, {len(results)} pass the hard rules\n")
    print(" error   train    val   test  weak_test weak_val   val videos           test videos")
    for err, val, test, sh, wt, wv in results[:10]:
        print(f"{err:6.3f}  {sh['train']:6.1%} {sh['val']:6.1%} {sh['test']:6.1%}  "
              f"{wt:>9} {wv:>8}   {', '.join(val):<20} {', '.join(test)}")


if __name__ == "__main__":
    main()