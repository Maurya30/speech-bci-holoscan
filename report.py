"""Gather the runs into runs/results.json and print them as the tables the README uses."""

import json
from pathlib import Path

RUNS = Path("runs")


def row(*cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def ms(stats, keys=("typical", "p99", "worst")):
    return [f"{stats[key]:.3f}" for key in keys]


def main():
    results = {}
    for name in ("check", "bench"):
        path = RUNS / f"{name}.json"
        if path.exists():
            results[name] = json.loads(path.read_text())
    results["app"] = {path.stem.removeprefix("app_"): json.loads(path.read_text())
                      for path in sorted(RUNS.glob("app_*.json"))}
    (RUNS / "results.json").write_text(json.dumps(results, indent=2))

    if "bench" in results:
        machine = results["bench"]["machine"]
        print(f"\n{machine.get('gpu', 'no GPU')}, {machine['cpu']}, {machine['pytorch_cpu_threads']} PyTorch CPU threads\n")
    if "check" in results:
        check = results["check"]
        print(f"{check['sentences']} sentences, {check['steps']} steps, tolerance {check['tolerance']}, "
              f"phoneme error rate {100 * check['phoneme_error_rate']:.2f}%\n")
        print(row("Decoder", "Largest difference", "Steps with another best phoneme"))
        print(row("---", "---", "---"))
        for name, entry in check["decoders"].items():
            print(row(name, f"{entry['largest_difference']:.1e}", entry["steps_with_other_best_phoneme"]))
    if "bench" in results:
        print("\n" + row("Decoder", "After the last row: typical", "p99", "worst", "Whole step: typical", "p99", "worst"))
        print(row(*["---"] * 7))
        for name, entry in results["bench"]["timing"].items():
            print(row(name, *ms(entry["after_last_row_ms"]), *ms(entry["whole_step_ms"])))
    if results["app"]:
        print("\n" + row("Decoder in the pipeline", "Threads", "Row to phoneme: typical", "p99", "worst",
                         "Decode call: typical", "Longest gap between rows"))
        print(row(*["---"] * 7))
        for entry in results["app"].values():
            print(row(entry["decoder"], entry["threads"], *ms(entry["row_to_phoneme_ms"]),
                      f"{entry['decode_ms']['typical']:.3f}", f"{entry['gap_between_rows_ms']['longest']:.3f}"))
    print(f"\nsaved {RUNS / 'results.json'}")


if __name__ == "__main__":
    main()
