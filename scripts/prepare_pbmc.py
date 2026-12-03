"""Combine the nine filtered Zheng matrices in the original gene order."""

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmread


def prepare(root, output):
    sources = json.loads(
        Path(__file__).with_name("datasets.json").read_text(encoding="utf-8")
    )
    matrices, labels, cells = [], [], []
    genes = None
    for label, url in sources["pbmc"].items():
        with tarfile.open(root / url.rsplit("/", 1)[1], "r|gz") as archive:
            parts = {}
            for entry in archive:
                name = Path(entry.name).name
                if name in {"genes.tsv", "barcodes.tsv", "matrix.mtx"}:
                    parts[name] = archive.extractfile(entry).read()
        current = [
            line.split(b"\t")[0].decode() for line in parts["genes.tsv"].splitlines()
        ]
        if genes is not None and current != genes:
            raise ValueError(f"Different gene order for {label}")
        genes = current
        matrix = (
            mmread(io.BytesIO(parts.pop("matrix.mtx"))).T.tocsr().astype(np.float32)
        )
        barcodes = parts["barcodes.tsv"].decode().splitlines()
        if matrix.shape != (len(barcodes), len(genes)):
            raise ValueError(f"Invalid matrix for {label}")
        matrices.append(matrix)
        cells.extend(f"{label}:{barcode}" for barcode in barcodes)
        labels.extend([label] * len(barcodes))
    combined = sparse.vstack(matrices, format="csr")
    if combined.shape != (92043, 32738):
        raise ValueError(f"Unexpected PBMC dimensions {combined.shape}")
    output.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output / "counts.npz", combined)
    np.savez(output / "metadata.npz", labels=labels, cells=cells, genes=genes)
    print(combined.shape, combined.nnz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/pbmc"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/pbmc"))
    args = parser.parse_args()
    prepare(args.root, args.output)
