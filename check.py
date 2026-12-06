"""Every live decoder against the whole-sentence PyTorch model, on every validation step.

    python check.py                  # all 41 recording days
    python check.py --days 2         # the last two days only

The reference is model.forward on the CPU in float32. A decoder passes if no score is further
than --tolerance from the reference. Steps where the best phoneme differs are counted too.
"""

import argparse
import json
import time
from pathlib import Path

import torch

import data
import model as gru
from bench import usable_cpus
from live import AheadDecoder, PlainDecoder, replay



def candidates(cpu_model, gpu_model):
    made = {"pytorch plain / cpu": PlainDecoder(cpu_model, 0),
            "pytorch ahead / cpu": AheadDecoder(cpu_model, 0)}
    if gpu_model is not None:
        from decoder import Decoder
        made["pytorch plain / gpu"] = PlainDecoder(gpu_model, 0)
        made["pytorch ahead / gpu"] = AheadDecoder(gpu_model, 0)
        for ahead in (False, True):
            for column_major in (False, True):
                name = f"kernels {'ahead' if ahead else 'plain'} / {'column' if column_major else 'row'}-major"
                made[name] = Decoder(cpu_model, 0, ahead=ahead, column_major=column_major)
    return made


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--days", type=int, default=None, help="only the last N recording days")
    parser.add_argument("--only", default="", help="only the decoders with this in their name, e.g. kernels")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=None, help="PyTorch CPU threads")
    parser.add_argument("--out", type=Path, default=Path("runs") / "check.json")
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False   # compare float32 with float32
    torch.set_num_threads(args.threads or min(torch.get_num_threads(), usable_cpus()))
    cpu_model, published_per = gru.load(args.data)
    gpu_model = gru.load(args.data, "cuda")[0] if torch.cuda.is_available() else None
    days = data.sessions(args.data)[-args.days:] if args.days else data.sessions(args.data)

    decoders = {name: decoder for name, decoder in candidates(cpu_model, gpu_model).items() if args.only in name}
    stats, sentences, steps, edits, phonemes, largest_score = {}, 0, 0, 0, 0, 0.0
    start = time.time()
    with torch.inference_mode():
        for session in days:
            day = cpu_model.day_index(session)
            for decoder in decoders.values():
                decoder.set_day(day)
            for rows, target, _ in data.sentences(args.data, session):
                reference = cpu_model(rows, day)
                sentences += 1
                steps += len(reference)
                edits += data.edit_distance(data.greedy(reference), target)
                phonemes += len(target)
                largest_score = max(largest_score, reference.abs().max().item())
                for name, decoder in decoders.items():
                    scores = replay(decoder, rows)
                    if scores.shape != reference.shape:
                        raise SystemExit(f"{name}: {len(scores)} steps, reference has {len(reference)}")
                    entry = stats.setdefault(name, {"largest_difference": 0.0, "steps_with_other_best_phoneme": 0})
                    entry["largest_difference"] = max(entry["largest_difference"],
                                                      (scores - reference).abs().max().item())
                    entry["steps_with_other_best_phoneme"] += int(
                        (scores.argmax(-1) != reference.argmax(-1)).sum())
            print(f"{session}: {sentences} sentences, {steps} steps so far, {time.time() - start:.0f} s", flush=True)

    for entry in stats.values():
        entry["passed"] = entry["largest_difference"] <= args.tolerance
    result = {
        "reference": "model.forward, PyTorch, CPU, float32, one whole sentence at a time",
        "days": len(days), "sentences": sentences, "steps": steps,
        "tolerance": args.tolerance, "largest_reference_score": largest_score,
        "phoneme_error_rate": edits / phonemes, "published_phoneme_error_rate": published_per,
        "decoders": stats,
    }
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    print(f"\n{sentences} sentences, {steps} steps, scores up to {largest_score:.1f} in size")
    print(f"phoneme error rate {100 * edits / phonemes:.2f}% (the checkpoint records {100 * published_per:.2f}%)")
    for name, entry in stats.items():
        print(f"  {name:32s} largest difference {entry['largest_difference']:.2e}   "
              f"other best phoneme on {entry['steps_with_other_best_phoneme']} steps   "
              f"{'ok' if entry['passed'] else 'FAILED'}")
    if not all(entry["passed"] for entry in stats.values()):
        raise SystemExit(f"a decoder is further than {args.tolerance} from the reference")


if __name__ == "__main__":
    main()
