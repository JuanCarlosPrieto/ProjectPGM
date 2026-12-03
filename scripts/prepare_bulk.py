"""Map gene IDs, sum duplicate symbols, select the 5000 most variable genes before splitting (upstream convention)."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse


def prepare(dataset, root, output):
    paths = json.loads(Path(__file__).with_name("datasets.json").read_text())[dataset]
    paths = {k: root / url.rsplit("/", 1)[1] for k, url in paths.items()}
    tcga = dataset == "tcga"
    meta = pd.read_csv(
        paths["labels"], sep="\t", dtype=str, encoding="latin1", low_memory=False
    )
    names = {}
    if tcga:
        mapping = pd.read_csv(
            paths["feature mapping"],
            sep="\t",
            usecols=["id", "gene"],
            keep_default_na=False,
        )
        names = dict(zip(mapping.id, mapping.gene))
        classes = meta.set_index("sample")["_primary_site"]
    else:
        tissue = meta["SMTSD"].str.split(" - ").str[0]
        classes = meta.assign(tissue=tissue).set_index("SAMPID")["tissue"]
    output.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output) as temp,
        gzip.open(paths["values"], "rt") as source,
    ):
        if not tcga:
            next(source)
            next(source)
        skip = 1 if tcga else 2
        cells = next(source).rstrip().split("\t")[skip:]
        labels = classes.reindex(cells).fillna("No class").to_numpy(dtype=str)
        slots = {}
        # Grow a gene-major disk matrix one row at a time; revisit only duplicate symbols.
        scratch = Path(temp) / "mapped.f32"
        with scratch.open("w+b") as f:
            for line in source:
                fields = line.rstrip().split("\t", skip)
                gene = names.get(fields[0], fields[0]) if tcga else fields[1]
                row = np.fromstring(fields[-1], sep="\t", dtype=np.float64)
                if len(row) != len(cells) or not np.isfinite(row).all():
                    raise ValueError(f"Invalid expression row {fields[0]}")
                if tcga:
                    row = np.rint(np.exp2(row) - 1)
                row = row.astype("float32")
                if gene in slots:
                    offset = slots[gene] * row.nbytes
                    f.seek(offset)
                    row += np.frombuffer(f.read(row.nbytes), dtype="float32")
                    f.seek(offset)
                else:
                    slots[gene] = len(slots)
                    f.seek(0, 2)
                f.write(row.tobytes())
        matrix = np.memmap(
            scratch, mode="r", dtype="float32", shape=(len(slots), len(cells))
        )
        variance = np.concatenate(
            [
                matrix[i : i + 256].var(axis=1, dtype="float64")
                for i in range(0, len(slots), 256)
            ]
        )
        chosen = np.sort(np.argsort(variance, kind="stable")[-5000:])
        counts = sparse.csr_matrix(matrix[chosen].T)
        del matrix
    sparse.save_npz(output / "counts.npz", counts)
    np.savez(
        output / "metadata.npz",
        genes=np.array(list(slots))[chosen],
        cells=cells,
        labels=labels,
    )
    print(dataset, len(slots), counts.shape, np.unique(labels, return_counts=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["tcga", "gtex"])
    args = parser.parse_args()
    prepare(
        args.dataset,
        Path("data/raw") / args.dataset,
        Path("data/processed") / args.dataset,
    )
