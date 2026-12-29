"""Cross-check public metadata and, when available, the original episodes."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from statistics import mean

from policy.common.paths import DATASET


def check_metadata(root=DATASET):
    manifest = json.loads((root / "manifest.json").read_text())
    rows = manifest["files"]
    ids = {row["id"] for row in rows}
    train = json.loads((root / "splits/train.json").read_text())
    if len(ids) != 96 or len(rows) != 96 or manifest["packaged_episodes"] != 96:
        raise ValueError("Expected 96 unique episodes")
    if len(train) != len(ids) or set(train) != ids:
        raise ValueError("Training split differs from manifest")
    with (root / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        index = list(csv.DictReader(stream))
    by_id = {item["id"]: item for item in index}
    if len(index) != len(ids) or set(by_id) != ids:
        raise ValueError("CSV index differs from manifest")
    pairs = defaultdict(list)
    volumes = []
    for row in rows:
        key = row["id"]
        item = by_id[key]
        for field in (
            "hand",
            "split",
            "file",
            "sha256",
            "generation",
            "commands",
            "images",
            "pair",
        ):
            if str(row[field]) != item[field]:
                raise ValueError(f"{key}: inconsistent {field}")
        for field in ("caught_ml", "spilled_ml"):
            if row[field] != float(item[field]):
                raise ValueError(f"{key}: inconsistent {field}")
        if not (
            row["verified"]
            and row["success"]
            and row["split"] == "train"
            and row["source"] == "teacher"
            and 75 <= row["caught_ml"] <= 85
        ):
            raise ValueError(f"{key}: failed teacher acceptance criteria")
        pairs[row["pair"]].append(row["hand"])
        volumes.append(row["caught_ml"])
    if (
        len(pairs) != 48
        or manifest["paired_layouts"] != 48
        or any(sorted(hands) != ["left", "right"] for hands in pairs.values())
    ):
        raise ValueError("Expected 48 complete left/right pairs")
    summary = dict(
        episodes=len(ids),
        paired_layouts=len(pairs),
        left=48,
        right=48,
        commands=sum(r["commands"] for r in rows),
        images=sum(r["images"] for r in rows),
        mean_ml=round(mean(volumes), 2),
        min_ml=round(min(volumes), 2),
        max_ml=round(max(volumes), 2),
    )
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--metadata-only", action="store_true", help="No episode files required"
    )
    group.add_argument("--hash", action="store_true", help="Hash all 96 raw episodes")
    args = parser.parse_args()
    rows, summary = check_metadata()
    if not args.metadata_only:
        for row in rows:
            path = DATASET / row["file"]
            if not path.is_file() or not (DATASET / row["metadata"]).is_file():
                parser.error(
                    f"Missing episode files for {row['id']}. Use --metadata-only for a Git checkout."
                )
            if args.hash:
                with path.open("rb") as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != row["sha256"]
                    ):
                        raise ValueError(f"Bad checksum for {row['id']}")
    print(
        json.dumps(
            dict(
                summary,
                raw_files_checked=not args.metadata_only,
                raw_hashes_checked=args.hash,
                status="PASS",
            )
        )
    )


if __name__ == "__main__":
    main()
