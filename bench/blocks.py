"""Repeat the small-block PyAV control used in docs/headers.md."""

from contextlib import contextmanager
from unittest.mock import patch

from boundaries import pins

from robosnip import audit
from robosnip.source import Source

CASES = {"aloha_mobile_wash_pan", "unitreeh1_fold_clothes", "berkeley_rpt"}
video = Source.video


@contextmanager
def small_blocks(self, name, block_size=16 * 1024):
    with video(self, name, block_size=block_size) as handle:
        yield handle


if __name__ == "__main__":
    for pin in pins():
        repo = pin["repo"]
        if repo.split("/")[-1] not in CASES:
            continue
        with patch.object(Source, "video", small_blocks):
            slow = audit(repo, revision=pin["revision"], headers="pyav")
        auto = audit(repo, revision=pin["revision"])
        if slow["findings"] != auto["findings"]:
            raise ValueError(f"reader disagreement in {repo}")
        for label, report in [("16 KiB PyAV", slow), ("auto", auto)]:
            src = report["source"]
            print(repo, label, src["received_bytes"], "bytes", src["requests"], "requests")
