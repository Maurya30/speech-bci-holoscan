# speech-bci-holoscan

A speech brain-computer interface decoder running as a live NVIDIA Holoscan pipeline, with the decoder step written as CUDA kernels.

Rows of brain data from a public recording arrive every 20 ms. Every 80 ms the pipeline puts out one phoneme. The decoder is the UC Davis lab's published 5-layer GRU with their weights ([Card et al. 2024](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132), [code](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text), [data](https://doi.org/10.5061/dryad.dncjsxm85)). The model and the recordings are theirs. What is mine is how it runs:

- the decoder as a streaming step in hand-written CUDA (`cuda/decoder.cu`, three kernels);
- a way of ordering that step so that most of the work is done before the newest row arrives;
- a Holoscan 5.0 application around it that plays a recording at its real pace and times every stage (`app.py`);
- a check of every validation step against the published model (`check.py`).

The GPU side is one command, `bash run.sh`, and `RUNPOD.md` has the steps for a rented datacenter GPU. It has not been on a Jetson.

## The model, and where its work is

A row is 512 numbers: two features for each of 256 electrodes, every 20 ms. Before the GRU, each row is smoothed with its 4 neighbours on each side and passed through a 512 x 512 layer that is specific to the recording day. The newest 14 processed rows, laid end to end, are the input to a GRU with 5 layers of 768 units. A new step is taken every 4 rows, and a last layer turns the top layer's memory into 41 phoneme scores.

Done the plain way, one step is 36.1 million multiplications:

| Part | Size | Multiplications |
| --- | --- | --- |
| Day layer, redone for all 14 rows | 512 x 512, 14 times | 3,670,016 |
| Layer 1, input side | 2,304 x 7,168 | 16,515,072 |
| Layer 1, memory side | 2,304 x 768 | 1,769,472 |
| Layers 2 to 5, input side | 2,304 x 768, 4 times | 7,077,888 |
| Layers 2 to 5, memory side | 2,304 x 768, 4 times | 7,077,888 |
| Output layer | 41 x 768 | 31,488 |
| Total | | 36,141,824 |

## Doing the work before the last row arrives

A step is due when its last row arrives. Most of the step does not need that row:

- A GRU layer's memory side uses only its memory from the step before. All five can be worked out 80 ms early.
- Layer 1's input side is a sum over the 14 rows of the patch. Each row's part can be added to a running sum as soon as that row exists. A row belongs to 3 or 4 steps, at a different position in each, so there are 4 running sums.
- The day layer's result for a row does not depend on which step uses it, so it is worked out once.

What is left between the last row arriving and the scores coming out:

| Part | Multiplications |
| --- | --- |
| Day layer for the newest row | 262,144 |
| Layer 1, the newest row's 512 columns | 1,179,648 |
| Layers 2 to 5, input side | 7,077,888 |
| Output layer | 31,488 |
| Total | 8,551,168 |

That is 24% of the plain step. The total work per step hardly changes (33.5 million instead of 36.1 million): it moves into the 20 ms gaps between rows. So this buys latency, not power.

The answer is the same sum taken in a different order, so the scores agree to rounding, not bit for bit.

## The kernels

`cuda/decoder.cu` has three kernels. In each, one GPU thread works out one output number.

- `matvec`: a matrix times a vector, added to a starting value. It does the running sums, the input and memory sides of every layer, and the output layer.
- `day_layer`: the day's 512 x 512 layer followed by softsign, for one row or for 14.
- `gates`: the GRU's reset, update and candidate equations for one layer.

The weights can sit in GPU memory row by row or column by column, chosen when the decoder is created. With one thread per output, neighbouring threads read the same column of neighbouring rows, so column by column puts what they read at the same moment side by side. `bench.py` times both.

Memory, running sums and weights stay on the GPU. A step uploads 512 numbers and downloads 41.

## The pipeline

`app.py` is a Holoscan 5.0 graph of three operators:

```
recording  ->  decode  ->  phonemes
every 20 ms    each row    each set of scores
```

`recording` plays the public recording one row per clock tick. `decode` pushes the row into a decoder and sends on the scores when a step completes. `phonemes` prints the phonemes and records how long each row took to get there, split into waiting, decoding and hand-off.

The app has been run end to end in a Linux container, with the PyTorch decoder on the CPU.

## Results on a laptop CPU

These are for the two decoders in their PyTorch form (`live.py`), on an Apple M5 laptop's CPU. The CUDA decoder needs an NVIDIA GPU: `run.sh` runs the same check and the same timing for it, in both modes and both layouts, and writes `runs/results.json`.

### Same answers as the published model

All 1,426 validation sentences of the 41 recording days that have them, 324,625 steps. The reference is the model run on each whole sentence in PyTorch on the CPU. A decoder passes if no score is further than 0.001 from the reference; the scores themselves are up to 58.6 in size. From `runs/check_mac.json`:

| Decoder | Largest difference | Steps with another best phoneme |
| --- | --- | --- |
| PyTorch, plain live loop, CPU | 0.00016 | 0 |
| PyTorch, work done ahead, CPU | 0.00016 | 0 |

Greedy decoding of the reference gives a phoneme error rate of 10.11% on these sentences. The published checkpoint records 10.10% for itself.

### Time per step

2,000 steps fed back to back, after 50 warm-up steps. "After the last row" runs from the row that completes a step arriving to its 41 scores being ready. "Whole step" is all four rows, including the work done ahead. Times in milliseconds, from `runs/bench_mac.json`: PyTorch 2.15 on 4 CPU threads.

| Decoder | After the last row: typical | p99 | worst | Whole step: typical |
| --- | --- | --- | --- | --- |
| PyTorch, plain, CPU | 1.834 | 3.300 | 4.197 | 1.844 |
| PyTorch, work done ahead, CPU | 0.514 | 1.009 | 2.530 | 1.911 |

Doing the work ahead brings the typical time after the last row from 1.83 ms to 0.51 ms. The whole step takes about as long as before.

## What this does not show

- **No Jetson.** `RUNPOD.md` is for a rented datacenter GPU. Holoscan 5.0 lists the Jetson Orin Nano as a tested platform and the same code should build there, but I have not done it, and timings from a datacenter card do not carry over.
- **No power measurement.**
- **Only the decoder.** A speech BCI also needs a language model to turn phonemes into words and, for a voice, speech synthesis. Neither is here. Nor is anything before the features: spike detection from raw voltages.
- **Phonemes, not words.** The 10.11% is a phoneme error rate.
- **One participant, public data.**
- **Simple kernels.** One thread adds up a whole row of products, up to 7,168 of them, one after another. Splitting each sum across a warp is the obvious next thing to try.
- **Python operators.** The Holoscan operators are Python around a C++ library. A device would use Holoscan's C++ API.
- **The latency budget is not tight here.** A step is due every 80 ms and the plain version already takes about 2 ms on a laptop CPU. The time saved is headroom for a smaller board or a larger model.

## Run it

Get the recordings and the pretrained baseline from [Dryad](https://doi.org/10.5061/dryad.dncjsxm85) (`t15_copyTask_neuralData.zip` and `t15_pretrained_rnn_baseline.zip`) and unzip both into `data/`.

Without an NVIDIA GPU, the PyTorch decoders still run:

```bash
pip install numpy h5py torch
python check.py
python bench.py
```

With one (CUDA 13, Ubuntu 24.04, Python 3.12):

```bash
bash run.sh
```

That builds the kernels, runs the check and the timing for every decoder, runs the Holoscan pipeline, and writes `runs/results.json`. `RUNPOD.md` has the steps for a rented GPU.

## Files

| File | What it is |
| --- | --- |
| `model.py` | The published GRU in PyTorch and how its checkpoint is loaded |
| `live.py` | The plain live loop and the work-ahead one, in PyTorch |
| `cuda/decoder.cu` | The kernels and the code that queues them |
| `decoder.py` | The CUDA decoder as a Python class |
| `check.py` | Every live decoder against the whole-sentence model |
| `bench.py` | Time per step for every decoder |
| `app.py` | The Holoscan pipeline |
| `run.sh`, `report.py` | Everything in one command, and the tables from its results |
| `pack.py`, `RUNPOD.md` | Getting the data onto a rented GPU, and the steps there |
