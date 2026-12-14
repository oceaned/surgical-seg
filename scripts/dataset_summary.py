from collections import Counter

from surgseg.data.index import list_frames

frames = list_frames("data/raw/cholecseg8k")
print("frames:", len(frames))

per_video = Counter(f.video_id for f in frames)
print("videos:", len(per_video))
for video, n in sorted(per_video.items()):
    print(f"  {video}  {n:>5} frames")