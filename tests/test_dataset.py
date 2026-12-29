import json
import shutil
import tempfile
import unittest
from pathlib import Path

from validation.dataset import check_metadata, DATASET


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "splits").mkdir()
        for name in ["manifest.json", "index.csv", "splits/train.json"]:
            shutil.copyfile(DATASET / name, self.root / name)

    def change(self, name, edit):
        path = self.root / name
        obj = json.loads(path.read_text())
        edit(obj)
        path.write_text(json.dumps(obj))

    def test_public_release(self):
        _, summary = check_metadata(self.root)
        self.assertEqual(summary["commands"], 278028)
        self.assertEqual(summary["images"], 69548)
        self.assertEqual(summary["paired_layouts"], 48)

    def test_duplicate_id(self):
        self.change("manifest.json", lambda m: m["files"].__setitem__(0, m["files"][1]))
        with self.assertRaisesRegex(ValueError, "unique"):
            check_metadata(self.root)

    def test_inconsistent_split(self):
        self.change("splits/train.json", lambda ids: ids.pop())
        with self.assertRaisesRegex(ValueError, "split"):
            check_metadata(self.root)

    def test_index_disagreement(self):
        self.change("manifest.json", lambda m: m["files"][0].update(commands=1))
        with self.assertRaisesRegex(ValueError, "commands"):
            check_metadata(self.root)

    def test_failed_replay(self):
        self.change("manifest.json", lambda m: m["files"][0].update(verified=False))
        with self.assertRaisesRegex(ValueError, "acceptance"):
            check_metadata(self.root)
