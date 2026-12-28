"""Make a verifiable experiment snapshot on the shared disk without modifying raw results."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile


DEFAULT = Path("/root/autodl-fs/HR-discorl-dinodrift")
DEST = {"eval_t03": "dinodrift_t03", "eval_b2d": "dinodrift_b2d", "runs": "checkpoints/runs",
        "rules": "checkpoints/rules", "reports": "reports", "logs": "logs", "jobs": "jobs",
        "buffers": "checkpoints/buffer_manifests"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(root, stage, folders, previous=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", stage):
        raise ValueError("Invalid snapshot name")
    sync = root / "sync"
    sync.mkdir(exist_ok=True)
    target = sync / f"{stage}.tgz"
    manifest = sync / f"{stage}.json"
    if manifest.exists() or target.exists():
        raise FileExistsError(f"Use a new stage name for {stage}")
    prior = json.loads(previous.read_text())["files"] if previous else {}
    files, added = {}, 0
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with tarfile.open(target.with_suffix(".tmp"), "w:gz", compresslevel=2, dereference=True) as archive:
        for folder in sorted(set(folders)):
            base = root / folder
            for path in sorted(base.rglob("*")):
                if (path.is_symlink() or not path.is_file() or path.name.startswith(".") or
                        path.suffix in (".lock", ".tmp", ".pyc", ".pid") or
                        any(p in ("__pycache__", ".hydra", "tmp") for p in path.relative_to(base).parts)):
                    continue
                if folder == "buffers" and path.suffix not in (".json", ".jsonl", ".csv"):
                    continue
                if folder == "eval_b2d" and path.suffix not in (
                        ".json", ".jsonl", ".txt", ".xml", ".csv", ".log", ".gz", ".md", ".yaml", ".yml"):
                    continue
                key = (Path(DEST[folder]) / path.relative_to(base)).as_posix()
                stamp = path.stat()
                info = {"sha256": digest(path), "size": stamp.st_size}
                files[key] = info
                if prior.get(key) != info:
                    archive.add(str(path), key, recursive=False)
                    added += 1
                if path.stat().st_mtime_ns != stamp.st_mtime_ns or path.stat().st_size != stamp.st_size:
                    raise RuntimeError(f"File changed during snapshot: {path}")
        meta = dict(stage=stage, commit=commit, previous=previous.name if previous else None,
                    included=added, files=files)
        blob = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode()
        header = tarfile.TarInfo(f"reports/integrity/{stage}.json")
        header.size = len(blob)
        archive.addfile(header, io.BytesIO(blob))
    os.replace(target.with_suffix(".tmp"), target)
    manifest.write_bytes(blob)
    sha = digest(target)
    target.with_suffix(".sha256").write_text(f"{sha}  {target.name}\n")
    print(json.dumps(dict(file=target.name, all_files=len(files), added=added,
                          sha256=sha, archive_bytes=target.stat().st_size)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--root", default=DEFAULT, type=Path)
    parser.add_argument("--folders", nargs="+", choices=list(DEST), default=list(DEST))
    parser.add_argument("--previous", type=Path, help="Prior verified snapshot index to send only changes")
    args = parser.parse_args()
    snapshot(args.root, args.stage, args.folders, args.previous)
