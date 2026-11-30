"""The UC Davis GRU speech decoder (Card et al. 2024), with their published weights.

Rebuilt from github.com/Neuroprosthetics-Lab/nejm-brain-to-text: model_training/rnn_model.py
and the smoothing in data_augmentations.py.
"""

import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

FEATURES = 512
CLASSES = 41
UNITS = 768
LAYERS = 5
PATCH = 14
HOP = 4
TAPS = 9
PAD = TAPS // 2
WINDOW = PATCH + TAPS - 1
ROW_MS = 20

CHECKPOINT = Path("t15_pretrained_rnn_baseline") / "checkpoint"


def smoothing_taps(std=2.0, radius=8, cutoff=0.01):
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float64)
    taps = torch.exp(-0.5 * (offsets / std) ** 2)
    taps = (taps / taps.sum()).float()
    taps = taps[taps > cutoff]
    return taps / taps.sum()


class GRUDecoder(nn.Module):
    def __init__(self, sessions):
        super().__init__()
        self.sessions = list(sessions)
        self.day_weights = nn.ParameterList(nn.Parameter(torch.eye(FEATURES)) for _ in self.sessions)
        self.day_biases = nn.ParameterList(nn.Parameter(torch.zeros(1, FEATURES)) for _ in self.sessions)
        self.gru = nn.GRU(FEATURES * PATCH, UNITS, num_layers=LAYERS, batch_first=True)
        self.out = nn.Linear(UNITS, CLASSES)
        self.h0 = nn.Parameter(torch.zeros(1, 1, UNITS))
        self.register_buffer("taps", smoothing_taps(), persistent=False)

    def day_index(self, session):
        return self.sessions.index(session)

    def start_state(self):
        return self.h0.expand(LAYERS, 1, UNITS).contiguous()

    def front_end(self, rows, day):
        smoothed = rows.unfold(0, TAPS, 1) @ self.taps
        return F.softsign(smoothed @ self.day_weights[day] + self.day_biases[day])

    def forward(self, rows, day):
        """A whole sentence [T, 512] -> [steps, 41]. Zero rows are assumed before and after it."""
        x = self.front_end(F.pad(rows, (0, 0, PAD, PAD)), day)
        x = x.unfold(0, PATCH, HOP).transpose(1, 2).flatten(1)
        h, _ = self.gru(x[None], self.start_state())
        return self.out(h[0])

    def step(self, window, day, state):
        """One live step done from nothing: the newest 22 rows and the old state in."""
        x = self.front_end(window, day).flatten()
        h, state = self.gru(x[None, None], state)
        return self.out(h[0, 0]), state


def steps_in(n_rows):
    return max(0, (n_rows - PATCH) // HOP + 1)


def load(data_dir, device="cpu"):
    folder = Path(data_dir) / CHECKPOINT
    sessions = re.findall(r"^\s*-\s*(t15\.[\d.]+)\s*$", (folder / "args.yaml").read_text(), re.M)
    saved = torch.load(folder / "best_checkpoint", map_location="cpu", weights_only=False)
    state = {name.removeprefix("_orig_mod."): value for name, value in saved["model_state_dict"].items()}
    model = GRUDecoder(sessions)
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False), float(saved["val_PER"])
