"""Download the original releases. Cache only completed transfers."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile


def fetch(dataset, root):
    sources = json.loads(
        Path(__file__).with_name("datasets.json").read_text(encoding="utf-8")
    )
    folder = root / dataset
    folder.mkdir(parents=True, exist_ok=True)
    digests = json.loads(Path(__file__).with_name("sha256.json").read_text())
    for url in sources[dataset].values():
        target = folder / url.rsplit("/", 1)[1]
        if target.is_file():
            with target.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == digests[target.name]:
                    continue
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            temporary = Path(f.name)
        try:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "3",
                    "--output",
                    str(temporary),
                    url,
                ],
                check=True,
            )
            with temporary.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digests[target.name]:
                    raise ValueError(f"Content changed at {url}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["pbmc", "mbc", "mbc20k", "tcga", "gtex"])
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    fetch(args.dataset, args.root)
