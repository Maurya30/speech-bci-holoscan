"""Read the public UC Davis brain-to-text recordings (Dryad, doi:10.5061/dryad.dncjsxm85)."""

from pathlib import Path

import h5py
import torch

HDF5 = "hdf5_data_final"

PHONEMES = ["_", "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G",
            "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T",
            "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH", "|"]


def sessions(data_dir, split="val"):
    return sorted(p.parent.name for p in (Path(data_dir) / HDF5).glob(f"*/data_{split}.hdf5"))


def sentences(data_dir, session, split="val"):
    """Yield (rows [T, 512] float32, phoneme ids, text) for each sentence of one recording day."""
    with h5py.File(Path(data_dir) / HDF5 / session / f"data_{split}.hdf5", "r") as f:
        for name in sorted(f):
            trial = f[name]
            rows = torch.from_numpy(trial["input_features"][:])
            target = trial["seq_class_ids"][: trial.attrs["seq_len"]].tolist()
            yield rows, target, trial.attrs["sentence_label"]


def greedy(scores):
    """Best class per step, repeats merged, blanks dropped."""
    best = torch.as_tensor(scores).argmax(-1).tolist()
    return [c for i, c in enumerate(best) if c != 0 and (i == 0 or c != best[i - 1])]


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]
