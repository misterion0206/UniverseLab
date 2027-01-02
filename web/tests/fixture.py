"""Isolated archive for browser tests. `python fixture.py FOLDER [advance]`"""
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab import checkpoints as cp, plans, writer  # noqa: E402
from lab.field import FieldWorld  # noqa: E402
from lab.graph import GraphWorld  # noqa: E402
from lab.volume import VolumeWorld  # noqa: E402
from lab.world_spec import WorldSpec  # noqa: E402

RUNS = {  # name: (world, planned end, committed chunks of 32)
    "a-live": (WorldSpec("B3/S23", 5), 4096, 1),
    "b-volume": (VolumeWorld("3D:B5/S4,5", 7), 64, 2),
    "c-field": (FieldWorld(160_000, 80_000, 30_000, 55_000, 3, 4, shape_yx=(48, 48), grain=8), 64, 2),
    "d-graph": (GraphWorld("G:B3/S2,3", 11, memory=1), 64, 2),
}


def main(folder, action="reset"):
    cp.retention.RESERVE = 0  # Test data only. The real reserve protects the host.
    folder = Path(folder)
    if action == "reset":
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    with closing(sqlite3.connect(folder / "runs.db")) as db:
        cp.initialize(db)
        with writer.hold(db) as lease:
            if action == "advance":
                cp.commit_chunk(db, plans.latest(db, "a-live"), lease=lease)
                return
            for name, (spec, end, chunks) in RUNS.items():
                run = plans.start(db, name, spec, plans.ObservationPlan(end))
                for _ in range(chunks):
                    run = cp.commit_chunk(db, run, lease=lease)


if __name__ == "__main__":
    main(*sys.argv[1:])
