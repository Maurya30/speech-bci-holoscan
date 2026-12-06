"""The decoder as a live Holoscan pipeline: a recording played at its real pace in, phonemes out.

    python app.py                                  # the CUDA kernels, work done ahead
    python app.py --decoder pytorch-plain --device cuda

  recording   one row of 512 features every 20 ms, the way an implant's link would deliver them
  decode      pushes the row into a decoder; every fourth row it sends on 41 phoneme scores
  phonemes    prints the phonemes and records how long the row took to get there
"""

import argparse
import gc
import json
import time
from pathlib import Path

import holoscan as hs
import numpy as np
import torch

import data
import model as gru
from live import AheadDecoder, PlainDecoder

QUEUE = 64   # rows that may wait for the decoder before the run is stopped: 1.28 s


def build(rows, decoder, steps, log, threads):
    n_rows = gru.WINDOW - gru.PAD + gru.HOP * (steps - 1)

    class Recording(hs.Operator):
        out = hs.Output("rows", hs.pyobject)

        def setup(self, spec):
            spec.output(self.out)
            self.played = 0

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(gru.ROW_MS))).complete_after(n_rows)

        def compute(self, context):
            now = time.perf_counter_ns()
            log["ticks"].append(now)
            self.out.emit((now, rows[self.played]))
            self.played += 1

    class Decode(hs.Operator):
        rows_in = hs.Input("rows", hs.pyobject)
        out = hs.Output("scores", hs.pyobject)

        def setup(self, spec):
            spec.input(self.rows_in, queue_depth=QUEUE)
            spec.output(self.out)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.rows_in))

        def compute(self, context):
            arrived, row = self.rows_in.receive_data()
            started = time.perf_counter_ns()
            scores = decoder.push(row)
            if scores is not None:
                self.out.emit((arrived, started, time.perf_counter_ns(), scores))
            decoder.settle()

    class Phonemes(hs.Operator):
        scores_in = hs.Input("scores", hs.pyobject)

        def setup(self, spec):
            spec.input(self.scores_in, queue_depth=QUEUE)
            self.last = 0

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.scores_in))

        def compute(self, context):
            arrived, started, decoded, scores = self.scores_in.receive_data()
            log["steps"].append((arrived, started, decoded, time.perf_counter_ns()))
            best = int(scores.argmax())
            if best != self.last and best != 0:
                log["phonemes"].append(data.PHONEMES[best])
            self.last = best

    graph = hs.Graph("speech-decoder", default_clock=hs.RealtimeClock)
    recording = graph.op(Recording, "recording")
    decode = graph.op(Decode, "decode")
    phonemes = graph.op(Phonemes, "phonemes")
    graph.add_flow(recording.rows, decode.rows, queue_depth=QUEUE)
    graph.add_flow(decode.scores, phonemes.scores, queue_depth=QUEUE)
    if threads == "each":
        for name, op in (("recording", recording), ("decode", decode), ("phonemes", phonemes)):
            graph.partition(name).add(op)
    return graph


def warm_up(decoder, rows):
    """A few steps before the clock starts, so one-off start-up costs stay out of the live loop."""
    for row in rows[:gru.WINDOW + 8 * gru.HOP]:
        decoder.push(row)
        decoder.settle()
    decoder.wait()
    decoder.reset()
    gc.collect()
    gc.freeze()   # a full collection over everything loaded so far takes tens of ms


def summarise(ns):
    ms = np.asarray(ns) / 1e6
    return {"typical": float(np.median(ms)), "p99": float(np.percentile(ms, 99)), "worst": float(ms.max())}


def make_decoder(name, model, day):
    kind, mode = name.split("-")
    if kind == "kernels":
        from decoder import Decoder
        return Decoder(model, day, ahead=mode == "ahead")
    return (AheadDecoder if mode == "ahead" else PlainDecoder)(model, day)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--decoder", default="kernels-ahead",
                        choices=["kernels-ahead", "kernels-plain", "pytorch-ahead", "pytorch-plain"])
    parser.add_argument("--device", default="cpu", help="for the PyTorch decoders: cpu or cuda")
    parser.add_argument("--threads", default="each", choices=["each", "one"],
                        help="each operator on its own thread, or all three on one")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    model, _ = gru.load(args.data, "cpu" if args.decoder.startswith("kernels") else args.device)
    session = data.sessions(args.data)[-1]
    day = model.day_index(session)
    rows = torch.cat([rows for rows, _, _ in data.sentences(args.data, session)])
    while len(rows) < gru.WINDOW + (args.steps + args.warmup) * gru.HOP:
        rows = torch.cat([rows, rows])

    log = {"ticks": [], "steps": [], "phonemes": []}
    decoder = make_decoder(args.decoder, model, day)
    warm_up(decoder, rows)
    plan = hs.compile(build(rows, decoder, args.steps + args.warmup, log, args.threads))
    if not plan:
        raise SystemExit(plan.summary())
    session_run = hs.run(plan)
    if session_run.termination is not hs.RunTermination.COMPLETED:
        raise SystemExit(session_run.summary())

    steps = np.asarray(log["steps"][args.warmup:])
    gaps = np.diff(log["ticks"][gru.HOP * args.warmup:]) / 1e6
    result = {
        "decoder": args.decoder, "device": "cuda" if args.decoder.startswith("kernels") else args.device,
        "holoscan": hs.__version__, "threads": args.threads, "steps": len(steps), "row_period_ms": gru.ROW_MS,
        "row_to_phoneme_ms": summarise(steps[:, 3] - steps[:, 0]),
        "waiting_for_decode_ms": summarise(steps[:, 1] - steps[:, 0]),
        "decode_ms": summarise(steps[:, 2] - steps[:, 1]),
        "scores_to_sink_ms": summarise(steps[:, 3] - steps[:, 2]),
        "gap_between_rows_ms": {"shortest": float(gaps.min()), "typical": float(np.median(gaps)), "longest": float(gaps.max())},
    }
    print(" ".join(log["phonemes"][:60]))
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
