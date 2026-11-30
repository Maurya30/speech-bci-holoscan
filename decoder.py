"""The CUDA decoder in cuda/decoder.cu, called from Python."""

import ctypes
from pathlib import Path

import numpy as np
import torch

from live import Live
from model import CLASSES, LAYERS

LIBRARY = Path(__file__).parent / "cuda" / "libdecoder.so"
FLOATS = ctypes.POINTER(ctypes.c_float)


def load_library():
    lib = ctypes.CDLL(str(LIBRARY))
    lib.decoder_create.restype = ctypes.c_void_p
    lib.decoder_create.argtypes = [FLOATS, ctypes.c_int, ctypes.c_int]
    lib.decoder_set_day.restype = None
    lib.decoder_set_day.argtypes = [ctypes.c_void_p, FLOATS, FLOATS]
    lib.decoder_push.restype = ctypes.c_int
    lib.decoder_push.argtypes = [ctypes.c_void_p, FLOATS, FLOATS]
    for name in ("reset", "settle", "wait", "destroy"):
        getattr(lib, f"decoder_{name}").restype = None
        getattr(lib, f"decoder_{name}").argtypes = [ctypes.c_void_p]
    return lib


def floats(values):
    return np.ascontiguousarray(torch.as_tensor(values).detach().cpu().numpy(), dtype=np.float32)


def pointer(array):
    return array.ctypes.data_as(FLOATS)


class Decoder(Live):
    def __init__(self, model, day, ahead=True, column_major=True):
        self.lib = load_library()
        self.model = model
        gru = model.gru
        parts = [model.taps]
        for l in range(LAYERS):
            parts += [getattr(gru, f"{name}_l{l}") for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
        parts += [model.out.weight, model.out.bias, model.h0]
        weights = np.concatenate([floats(part).ravel() for part in parts])
        self.handle = self.lib.decoder_create(pointer(weights), int(ahead), int(column_major))
        self.scores = np.zeros(CLASSES, np.float32)
        self.set_day(day)

    def set_day(self, day):
        weight = floats(self.model.day_weights[day].T)
        bias = floats(self.model.day_biases[day][0])
        self.lib.decoder_set_day(self.handle, pointer(weight), pointer(bias))

    def reset(self):
        self.lib.decoder_reset(self.handle)

    def push(self, row):
        row = np.ascontiguousarray(row, dtype=np.float32)
        if self.lib.decoder_push(self.handle, pointer(row), pointer(self.scores)):
            return torch.from_numpy(self.scores.copy())
        return None

    def settle(self):
        self.lib.decoder_settle(self.handle)

    def wait(self):
        self.lib.decoder_wait(self.handle)

    def close(self):
        if self.handle:
            self.lib.decoder_destroy(self.handle)
            self.handle = None
