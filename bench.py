"""Time every live decoder, one step at a time, rows fed back to back.

    python bench.py

Two clocks per step:
  after the last row   from the row that completes a step arriving to its 41 scores being on the CPU
  whole step           all four rows of the step, including the work done ahead for later steps

Between rows the script waits for the decoder to finish what it queued, off the first clock.
A live stream gives it 20 ms to do that.
"""

import argparse
import gc
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import data
import model as gru
from live import AheadDecoder, PlainDecoder


def usable_cpus():
    """CPUs this process may really use: a container's quota if it has one, else every CPU."""
    limits = [("/sys/fs/cgroup/cpu.max", None),
              ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")]
    for quota_file, period_file in limits:
        try:
            if period_file:
                quota, period = Path(quota_file).read_text(), Path(period_file).read_text()
            else:
                quota, period = Path(quota_file).read_text().split()
            if quota.strip() not in ("max", "-1"):
                return max(1, round(int(quota) / int(period)))
        except (OSError, ValueError):
            pass
    return os.cpu_count()


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def machine():
    info = {"cpu": cpu_name(), "cpus_usable": usable_cpus(), "pytorch_cpu_threads": torch.get_num_threads(),
            "pytorch": torch.__version__, "python": platform.python_version()}
    if torch.cuda.is_available():
        query = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True).stdout.strip()
        info.update(gpu=torch.cuda.get_device_name(0), nvidia_smi=query, cuda=torch.version.cuda,
                    cudnn_tf32_allowed=torch.backends.cudnn.allow_tf32)
    return info


def summarise(times_ns):
    ms = np.asarray(times_ns) / 1e6
    return {"typical": float(np.median(ms)), "p99": float(np.percentile(ms, 99)), "worst": float(ms.max())}


def time_decoder(decoder, rows, steps, warmup):
    decoder.reset()
    gc.collect()
    gc.freeze()   # a full collection over everything loaded so far takes tens of ms; keep it out of the loop
    after_last_row, whole_step, since_step = [], [], 0
    for row in rows:
        start = time.perf_counter_ns()
        scores = decoder.push(row)
        answered = time.perf_counter_ns()
        decoder.settle()
        decoder.wait()
        since_step += time.perf_counter_ns() - start
        if scores is not None:
            after_last_row.append(answered - start)
            whole_step.append(since_step)
            since_step = 0
            if len(whole_step) == steps + warmup:
                break
    return {"steps": len(whole_step) - warmup,
            "after_last_row_ms": summarise(after_last_row[warmup:]),
            "whole_step_ms": summarise(whole_step[warmup:])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--threads", type=int, default=None, help="PyTorch CPU threads (default: the CPUs this process may use)")
    parser.add_argument("--out", type=Path, default=Path("runs") / "bench.json")
    args = parser.parse_args()

    torch.set_num_threads(args.threads or min(torch.get_num_threads(), usable_cpus()))
    cpu_model, _ = gru.load(args.data)
    session = data.sessions(args.data)[-1]
    day = cpu_model.day_index(session)
    rows = torch.cat([rows for rows, _, _ in data.sentences(args.data, session)])
    while len(rows) < gru.WINDOW + (args.steps + args.warmup) * gru.HOP:
        rows = torch.cat([rows, rows])

    decoders = {"pytorch plain / cpu": lambda: PlainDecoder(cpu_model, day),
                "pytorch ahead / cpu": lambda: AheadDecoder(cpu_model, day)}
    if torch.cuda.is_available():
        from decoder import Decoder
        gpu_model, _ = gru.load(args.data, "cuda")
        decoders["pytorch plain / gpu"] = lambda: PlainDecoder(gpu_model, day)
        decoders["pytorch ahead / gpu"] = lambda: AheadDecoder(gpu_model, day)
        for ahead in (False, True):
            for column_major in (False, True):
                name = f"kernels {'ahead' if ahead else 'plain'} / {'column' if column_major else 'row'}-major"
                decoders[name] = lambda a=ahead, c=column_major: Decoder(cpu_model, day, ahead=a, column_major=c)

    info = machine()
    print(json.dumps(info, indent=2))
    print(f"\n{args.steps} timed steps after {args.warmup} warm-up steps, day {session}, times in ms")
    print(f"{'':34s}{'after the last row':^30s}{'whole step':^30s}")
    print(f"{'':34s}" + f"{'typical':>10s}{'p99':>10s}{'worst':>10s}" * 2)
    timing = {}
    with torch.inference_mode():
        for name, make in decoders.items():
            decoder = make()
            timing[name] = result = time_decoder(decoder, rows, args.steps, args.warmup)
            if hasattr(decoder, "close"):
                decoder.close()
            print(f"{name:34s}" + "".join(f"{result[clock][stat]:10.3f}"
                                           for clock in ("after_last_row_ms", "whole_step_ms")
                                           for stat in ("typical", "p99", "worst")), flush=True)

    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"machine": info, "day": session, "warmup": args.warmup, "timing": timing}, indent=2))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
