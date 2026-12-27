"""Feed timestamp-only samples to ROS 2's Python synchronizer, one episode per line."""

import json
import sys
from types import SimpleNamespace

from message_filters import ApproximateTimeSynchronizer, SimpleFilter
from rclpy.time import Time


def callbacks(width, streams, events):
    sources = [SimpleFilter() for _ in range(streams)]
    # Jazzy checks max(stamp) - min(stamp) < slop. Our comparison uses <= width.
    sync = ApproximateTimeSynchronizer(sources, queue_size=100, slop=(width + 1) / 1e9)
    if sync.slop.nanoseconds != width + 1:
        raise ValueError("ROS did not represent the requested integer boundary")
    emitted = []

    def record(*samples):
        emitted.append([index, [s.index for s in samples]])

    sync.registerCallback(record)
    for index, (stream, stamp) in enumerate(events):
        header = SimpleNamespace(stamp=Time(nanoseconds=stamp))
        sources[stream].signalMessage(SimpleNamespace(header=header, index=index))
    return emitted


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(callbacks(*json.loads(line))), flush=True)
