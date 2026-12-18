import csv
from collections import defaultdict

import numpy as np

from surgseg.data.index import list_frames
from surgseg.data.masks import build_lut, load_mapping
from surgseg.data.stats import class_counts
from surgseg.config import load_config

N_CLASSES = 13


def main():
    cfg = load_config()
    frames = list_frames(cfg["data"]["root"])
    code_to_id, names, ignore, known_ignore = load_mapping(cfg["data"]["mapping"])
    lut = build_lut(code_to_id, ignore)

    # Group the frames by video
    by_video = defaultdict(list)
    for f in frames:
        by_video[f.video_id].append(f)

    total_pixels = np.zeros(256, dtype=np.int64)
    total_frames = np.zeros(256, dtype=np.int64)
    present_in = {}                          # video -> array of True/False per label
    per_video = {}                           # video -> (number of frames, frames containing each class)
    for video, vframes in sorted(by_video.items()):
        pixels, frames_with = class_counts(vframes, lut, ignore, known_ignore)
        total_pixels += pixels
        total_frames += frames_with
        present_in[video] = pixels > 0
        per_video[video] = (len(vframes), frames_with[:N_CLASSES])
        print(f"  {video}: {len(vframes)} frames counted")

    # Share of each class among labelled pixels (ignore excluded)
    class_pixels = total_pixels[:N_CLASSES]
    share = class_pixels / class_pixels.sum()
    weights = np.median(share) / share        # median-frequency weights

    print(f"\n{len(frames)} frames, {total_pixels.sum():,} pixels, "
          f"ignore = {total_pixels[ignore] / total_pixels.sum():.2%}\n")
    print(f"{'id':>3} {'class':<24} {'share':>8} {'frames':>7} {'videos':>7} {'weight':>7}")
    rows = []
    for c in np.argsort(-class_pixels):      # biggest class first
        videos = [v for v, p in present_in.items() if p[c]]
        rows.append([int(c), names[int(c)], int(class_pixels[c]), float(share[c]),
                     int(total_frames[c]), len(videos), float(weights[c])])
        print(f"{c:>3} {names[int(c)]:<24} {share[c]:8.3%} {total_frames[c]:>7} "
              f"{len(videos):>7} {weights[c]:7.2f}")

    # Rare classes: which videos contain them? (matters for the split)
    print("\nClasses present in 8 videos or fewer:")
    for c in range(N_CLASSES):
        videos = [v for v, p in present_in.items() if p[c]]
        if len(videos) <= 8:
            print(f"  {names[c]:<24} {', '.join(videos)}")

    with open("outputs/class_stats.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["class_id", "name", "pixels", "share", "frames", "videos", "weight"])
        writer.writerows(rows)
    print("\nsaved outputs/class_stats.csv")

    # Per-video table: frames per video, and frames containing each class
    n_total = len(frames)
    print("\nFrames containing each class, per video (. = never):")
    header = "video     frames   share " + "".join(f"{c:>5}" for c in range(N_CLASSES))
    print(header)
    for video, (n, counts) in sorted(per_video.items()):
        cells = "".join(f"{int(k):>5}" if k > 0 else f"{'.':>5}" for k in counts)
        print(f"{video:<9} {n:>6} {n / n_total:6.1%} {cells}")
    print("class IDs: " + ", ".join(f"{c}={names[c]}" for c in range(N_CLASSES)))

    with open("outputs/per_video_stats.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video", "frames"] + [names[c] for c in range(N_CLASSES)])
        for video, (n, counts) in sorted(per_video.items()):
            writer.writerow([video, n] + [int(k) for k in counts])
    print("saved outputs/per_video_stats.csv")


if __name__ == "__main__":
    main()