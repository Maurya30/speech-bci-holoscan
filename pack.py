"""Pack what a GPU machine needs into one file: the validation recordings and the decoder's weights.

    python pack.py              # every recording day, about 1.9 GB
    python pack.py --days 8     # the last 8 days, about 0.5 GB

On the other machine, in this folder:  tar -xf bundle.tar
"""

import argparse
import io
import tarfile
import time
from pathlib import Path

import torch

import data
from model import CHECKPOINT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--out", default="bundle.tar")
    args = parser.parse_args()

    source = Path(args.data)
    days = data.sessions(source)[-args.days:] if args.days else data.sessions(source)
    saved = torch.load(source / CHECKPOINT / "best_checkpoint", map_location="cpu", weights_only=False)
    weights = io.BytesIO()
    torch.save({"model_state_dict": saved["model_state_dict"], "val_PER": float(saved["val_PER"])}, weights)

    with tarfile.open(args.out, "w") as tar:
        for day in days:
            name = Path(data.HDF5) / day / "data_val.hdf5"
            tar.add(source / name, arcname=str("data" / name))
        tar.add(source / CHECKPOINT / "args.yaml", arcname=str("data" / CHECKPOINT / "args.yaml"))
        entry = tarfile.TarInfo(str("data" / CHECKPOINT / "best_checkpoint"))
        entry.size = weights.getbuffer().nbytes
        entry.mtime = time.time()
        tar.addfile(entry, io.BytesIO(weights.getvalue()))
    print(f"{args.out}: {len(days)} days, {Path(args.out).stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
