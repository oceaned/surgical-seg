from pathlib import Path
from collections import Counter

root = Path("data/raw/cholecseg8k")
if not root.exists():
    raise FileNotFoundError(f"Dataset not found at {root.resolve()}")

videos = sorted(p for p in root.iterdir() if p.is_dir())
n_clips = 0
n_files = 0
type_counter = Counter()
frames = {}

for video in videos:
    clips = sorted(p for p in video.iterdir() if p.is_dir())
    n_clips += len(clips)
    for clip in clips:
        n_files += len(list(clip.glob("*.png")))
        for file in clip.glob("*.png"):
            video_id, clip_id, type = file.name.split("_", 2)
            type_counter[type] += 1

            frame_id = video_id + "_" + clip_id
            key = (clip.name, frame_id)
            frames.setdefault(key, set()).add(type)


print("videos:", len(videos))
print("clips: ", n_clips)
print("png files:", n_files)
print("types:", type_counter)

print("frames:", len(frames))
incomplete = 0
for key, types_found in frames.items():
    if len(types_found) < len(type_counter):
        print("incomplete frame:", key, "found types:", types_found)
        incomplete += 1
print("incomplete frames:", incomplete)