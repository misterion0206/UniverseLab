import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lab import exp002_batch as batch


@unittest.skipUnless(sys.platform == "linux", "registered Linux batch")
class LedgerTest(unittest.TestCase):
    def test_resume(self):
        # Never open the registered panel in this test.
        rows = [{"case": "control", "rule": "B3/S23", "seed": 1}]
        with TemporaryDirectory() as tmp, patch.object(batch, "preflight", return_value=rows), \
                patch.object(os, "nice"), patch.object(batch, "measure") as measure:
            root = Path(tmp)
            stream = bytes(32 * 4097)
            measure.return_value = (dict(stream_sha256=batch.sha256(stream).hexdigest()), stream)
            (root / "pause").touch()
            with self.assertRaisesRegex(RuntimeError, "Paused"):
                batch.run(root)
            measure.assert_not_called()
            (root / "pause").unlink()
            batch.run(root)
            batch.run(root)
            measure.assert_called_once()
            db = sqlite3.connect(root / "ledger.db")
            try:
                self.assertEqual(db.execute("SELECT status FROM attempts ORDER BY id").fetchall(),
                                 [("stopped",), ("done",)])
                with db:
                    db.execute("UPDATE observations SET stream=x'FF'")
                with self.assertRaisesRegex(ValueError, "digest"):
                    batch.read_observation(db, "control")
                with db:
                    db.execute("UPDATE attempts SET status='running' WHERE status='done'")
                with self.assertRaisesRegex(RuntimeError, "Unaccounted"):
                    batch.initialize(db)
            finally:
                db.close()
