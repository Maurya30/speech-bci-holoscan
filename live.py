"""Two ways to run the decoder one 20 ms row at a time, in PyTorch.

PlainDecoder   every step from nothing: the newest 22 rows through the whole model
AheadDecoder   the work that does not need the newest row is done before it arrives

Both have the same four calls:
  push(row)   only what the scores of this row's step need; returns 41 scores or None
  settle()    everything else: work for steps that are still to come
  wait()      block until that work has finished (timing runs only)
  finish()    end of a sentence
"""

import torch
import torch.nn.functional as F

from model import FEATURES, HOP, LAYERS, PAD, PATCH, TAPS, UNITS, WINDOW


class Live:
    def settle(self):
        pass

    def wait(self):
        pass

    def finish(self):
        out = [self.push(torch.zeros(FEATURES)) for _ in range(PAD)]
        return [scores for scores in out if scores is not None]


class PlainDecoder(Live):
    def __init__(self, model, day):
        self.model, self.day = model, day
        self.device = model.h0.device
        self.reset()

    def set_day(self, day):
        self.day = day

    def reset(self):
        self.raw = torch.zeros(WINDOW, FEATURES)
        self.seen = PAD
        self.state = self.model.start_state()

    def push(self, row):
        self.raw = torch.cat([self.raw[1:], row[None]])
        self.seen += 1
        if self.seen < WINDOW or (self.seen - WINDOW) % HOP:
            return None
        scores, self.state = self.model.step(self.raw.to(self.device), self.day, self.state)
        return scores.cpu()


class AheadDecoder(Live):
    def __init__(self, model, day):
        gru = model.gru
        self.model = model
        self.device = model.h0.device
        self.taps = model.taps
        self.blocks = gru.weight_ih_l0.view(3 * UNITS, PATCH, FEATURES).transpose(0, 1).contiguous()
        self.w_ih = [getattr(gru, f"weight_ih_l{l}") for l in range(LAYERS)]
        self.b_ih = [getattr(gru, f"bias_ih_l{l}") for l in range(LAYERS)]
        self.w_hh = torch.stack([getattr(gru, f"weight_hh_l{l}") for l in range(LAYERS)])
        self.b_hh = torch.stack([getattr(gru, f"bias_hh_l{l}") for l in range(LAYERS)])
        self.w_out, self.b_out = model.out.weight, model.out.bias
        self.h0 = model.h0[0, 0]
        self.set_day(day)
        self.reset()

    def set_day(self, day):
        self.day_w = self.model.day_weights[day]
        self.day_b = self.model.day_biases[day][0]

    def reset(self):
        self.raw = torch.zeros(TAPS, FEATURES, device=self.device)
        self.seen = PAD
        self.sums = [None] * HOP
        self.h = self.h0.repeat(LAYERS, 1)
        self.memory_side()
        self.unsettled = False

    def memory_side(self):
        self.g = torch.baddbmm(self.b_hh[:, :, None], self.w_hh, self.h[:, :, None])[:, :, 0]

    def newest_row(self):
        self.y = F.softsign(self.taps @ self.raw @ self.day_w + self.day_b)

    def add(self, s, j):
        k = s - HOP * j
        base = self.b_ih[0] if k == 0 else self.sums[j % HOP]
        self.sums[j % HOP] = base + self.blocks[k] @ self.y

    def push(self, row):
        if self.unsettled:
            self.settle()
        self.raw = torch.cat([self.raw[1:], row.to(self.device)[None]])
        self.seen += 1
        self.unsettled = True
        s = self.seen - TAPS
        if not completes_step(s):
            return None

        j = (s - PATCH + 1) // HOP
        self.newest_row()
        self.add(s, j)
        a = self.sums[j % HOP]
        new = []
        for l in range(LAYERS):
            if l > 0:
                a = self.w_ih[l] @ new[-1] + self.b_ih[l]
            g = self.g[l]
            r = torch.sigmoid(a[:UNITS] + g[:UNITS])
            z = torch.sigmoid(a[UNITS:2 * UNITS] + g[UNITS:2 * UNITS])
            n = torch.tanh(a[2 * UNITS:] + r * g[2 * UNITS:])
            new.append((1 - z) * n + z * self.h[l])
        self.h = torch.stack(new)
        return (self.w_out @ new[-1] + self.b_out).cpu()

    def settle(self):
        if not self.unsettled:
            return
        self.unsettled = False
        s = self.seen - TAPS
        if s < 0:
            return
        stepped = completes_step(s)
        if not stepped:
            self.newest_row()
        for j in steps_using(s):
            if not (stepped and s - HOP * j == PATCH - 1):
                self.add(s, j)
        if stepped:
            self.memory_side()

    def wait(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()


def completes_step(s):
    """Processed row s is the last of a patch: rows 13, 17, 21, ..."""
    return s >= PATCH - 1 and (s - PATCH + 1) % HOP == 0


def steps_using(s):
    """Step j reads processed rows 4j to 4j+13, so row s belongs to these steps."""
    first = max(0, -(-(s - PATCH + 1) // HOP))
    return range(first, s // HOP + 1)


def replay(decoder, rows):
    """Feed one sentence a row at a time. Returns scores [steps, 41]."""
    decoder.reset()
    out = [decoder.push(row) for row in rows]
    return torch.stack([scores for scores in out if scores is not None] + decoder.finish())
