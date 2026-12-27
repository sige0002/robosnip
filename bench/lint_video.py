from lerobot_lint.checks import check_video_alignment
from lerobot_lint.findings import Report
from lerobot_lint.loader import open_dataset

repo = "lerobot/berkeley_autolab_ur5"
v = open_dataset(repo, revision="c4e26a697fc4c04776b0558f83e563d14be0109f", sample=1000)
r = Report(repo=repo)
check_video_alignment(v, r)
print(
    "episodes, video spans, sampled",
    len(v.episodes),
    sum(len(e.video_spans) for e in v.episodes),
    len(v.sampled),
)
print("episode 40", v.episodes[40].video_spans, v.episodes[40].video_files)
print("V001/V002 findings", r.findings)
