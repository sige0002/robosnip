"""Generate synthetic local folders and independent Python scan outputs."""

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from robosnip import audit
from robosnip.demo import VIEWS, fixture


def write(output: Path):
    fixture(output)
    table = next((output / "meta/episodes").rglob("*.parquet"))
    original = pq.read_table(table)
    key = f"videos/{VIEWS[0]}/"

    def save(label: str, first: float, stop: float, index: int = 1):
        rows = original.to_pylist()
        rows[1][key + "from_timestamp"] = first / 24
        rows[1][key + "to_timestamp"] = stop / 24
        rows[1]["episode_index"] = index
        pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), table)
        (output / f"{label}.parquet").write_bytes(table.read_bytes())
        if index == 1:
            data = audit(output, headers="sparse")
            (output / f"{label}.json").write_text(json.dumps(data))

    save("overrun", 103, 187)
    save("overlap", 18, 102)
    save("fraction", 19.5, 103.5)
    save("duplicate", 19, 103, 0)
    save("clean", 19, 103)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
