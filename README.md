# speech-bci-holoscan

A speech brain-computer interface decoder running live on a GPU. Brain data goes in, phonemes come out. It runs inside NVIDIA Holoscan, and the decoder is written as CUDA kernels.

## Results

Measured on a rented NVIDIA RTX 4000 Ada (a datacenter GPU, not a Jetson).

- **Same answers as the published model.** On all 324,625 validation steps, the kernels pick the same phoneme as the published model.
- **The answer is ready 2.7 times sooner than with PyTorch on the same GPU.** 0.26 ms after the data arrives, against 0.68 ms.
- **Live in Holoscan, a row of brain data becomes a phoneme in 0.45 ms.**

## What it does

A speech BCI turns brain activity into speech while the person is trying to talk, so the decoder has to keep up with the data as it arrives.

- Brain data arrives as one row of 512 numbers every 20 ms: two readings from each of 256 electrodes.
- Every 4 rows, so every 80 ms, the decoder takes one step and puts out 41 scores, one for each phoneme it knows. The highest score is the phoneme.

The decoder is the UC Davis lab's published model, a 5-layer GRU, with their weights ([Card et al. 2024](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132), [code](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text), [data](https://doi.org/10.5061/dryad.dncjsxm85)). The model and the recordings are theirs. What is mine is how it runs:

- the decoder as a live, row-by-row step in hand-written CUDA (`cuda/decoder.cu`, three kernels);
- a way of ordering that step so most of it is done before the newest row arrives;
- a Holoscan 5.0 application around it that plays a recording at its real pace and times every stage (`app.py`);
- a check of every validation step against the published model (`check.py`).

## The idea: do the work before the data arrives

A step looks at the newest 14 rows, and its answer is due when the last of them arrives. The plain way is to wait for that row and then do everything: 36.1 million multiplications.

Most of that work does not need the last row.

- **13 of the 14 rows are already here.** Each row's share of the work can be done when that row arrives.
- **Part of every GRU layer only looks back.** A GRU layer combines its input with its memory, which is its own result from the step before. The memory part is known 80 ms early.
- **Each row is prepared once.** A row is used by 3 or 4 steps. Its preparation is done once and kept.

So the decoder does that work in the 20 ms gaps between rows, when the GPU has nothing else to do. When the last row arrives, only a quarter of the step is left.

```
                  row 1     row 2     row 3     row 4 arrives
plain             .         .         .         [=========== the whole step ===========] answer
work done ahead   [==]      [==]      [==]      [===] answer
```

What is left to do once the last row is here:

| Part of the step | Plain | Work done ahead |
| --- | --- | --- |
| Preparing rows (the day layer) | all 14 rows | the newest row |
| Layer 1, input part | all 14 rows | the newest row |
| Layers 1 to 5, memory part | all five | none |
| Layers 2 to 5, input part | all four | all four |
| Output layer | yes | yes |
| Multiplications | 36.1 million | 8.6 million |

## The kernels

`cuda/decoder.cu` has three kernels. In each one, a GPU thread works out one output number.

- `matvec`: a matrix times a vector, added to a starting value. It does every layer's input part and memory part, the running sums that hold the work done ahead, and the output layer.
- `day_layer`: prepares a row. Each recording day has its own 512 x 512 layer, followed by a squashing function.
- `gates`: the GRU's own equations for one layer.

The weights are stored column by column, so that GPU threads working side by side read memory that sits side by side. That alone makes a step about twice as fast as storing them row by row.

The model's memory, the running sums and the weights all stay on the GPU. A step uploads 512 numbers and downloads 41.

## The pipeline

`app.py` is a Holoscan 5.0 graph of three operators:

```
recording  ->  decode  ->  phonemes
every 20 ms    each row    each set of scores
```

`recording` plays the public recording one row per clock tick. `decode` pushes the row into the decoder and sends on the scores when a step completes. `phonemes` prints the phonemes and records how long each row took to get there.

## Results in detail

Everything here was measured on 6 December 2026 on a RunPod pod: NVIDIA RTX 4000 Ada (20 GB), CUDA 13.0, PyTorch 2.15, Holoscan 5.0.0, Ubuntu 24.04. Every number is in `runs/rtx4000ada/results.json`.

### Same answers as the published model

The check runs all 1,426 validation sentences, from 41 recording days, through the kernels: 324,625 steps. Each step's 41 scores are compared with the published model run on the whole sentence in PyTorch.

| Kernels | Largest difference in any score | Steps with a different phoneme |
| --- | --- | --- |
| Plain, weights row by row | 0.00020 | 0 |
| Plain, weights column by column | 0.00020 | 0 |
| Work done ahead, weights row by row | 0.00010 | 0 |
| Work done ahead, weights column by column | 0.00010 | 0 |

The scores are up to 58.6 in size, so 0.0002 is rounding: the same sums added up in a different order.

The phoneme error rate on these sentences is 10.11%. The published checkpoint records 10.10% for itself, so this is the published model, rebuilt.

### Ready sooner

The time that matters is from the last row of a step arriving to the 41 scores being ready. These are typical times over 2,000 steps.

| What changed | Before | After | Times sooner |
| --- | --- | --- | --- |
| PyTorch's GRU, replaced by the kernels with the work done ahead | 0.68 ms | 0.26 ms | 2.7 |
| The kernels, plain, then with the work done ahead | 0.76 ms | 0.26 ms | 3.0 |
| The work done ahead, written in PyTorch, then in kernels | 1.04 ms | 0.26 ms | 4.1 |
| Weights row by row, then column by column | 0.48 ms | 0.26 ms | 1.9 |

All eight decoders. "Typical" is the middle step. "99 in 100" means 99 steps out of 100 were at least this fast. Times in milliseconds.

| Decoder | Typical | 99 in 100 |
| --- | --- | --- |
| PyTorch, plain, CPU | 8.656 | 26.673 |
| PyTorch, work done ahead, CPU | 3.128 | 20.468 |
| PyTorch, plain, GPU | 0.683 | 0.781 |
| PyTorch, work done ahead, GPU | 1.044 | 1.302 |
| Kernels, plain, weights row by row | 1.708 | 1.734 |
| Kernels, plain, weights column by column | 0.761 | 0.788 |
| Kernels, work done ahead, weights row by row | 0.484 | 0.500 |
| Kernels, work done ahead, weights column by column | 0.256 | 0.271 |

### Live in the Holoscan pipeline

`app.py` plays the recording at its real pace, one row every 20 ms, for 500 steps. The time is from the `recording` operator sending the last row of a step to the `phonemes` operator receiving its scores. Times in milliseconds.

| Decoder | Typical | 99 in 100 |
| --- | --- | --- |
| Kernels, work done ahead, all operators on one thread | 0.450 | 0.724 |
| Kernels, work done ahead | 0.499 | 1.127 |
| Kernels, plain | 1.079 | 2.836 |
| PyTorch, plain, GPU | 1.426 | 4.006 |
| PyTorch, work done ahead, GPU | 2.414 | 4.589 |

With the work done ahead, a row becomes a phoneme 2.9 times sooner than with PyTorch in the same pipeline: 0.50 ms against 1.43 ms. Passing a message from one operator to the next typically costs 0.04 to 0.08 ms.

### On a laptop CPU

The idea does not need a GPU. The same two orderings written in PyTorch (`live.py`), on an Apple M5 laptop's CPU with 4 threads:

| Decoder | Typical | 99 in 100 |
| --- | --- | --- |
| PyTorch, plain, CPU | 1.834 | 3.300 |
| PyTorch, work done ahead, CPU | 0.514 | 1.009 |

That is 3.6 times sooner. Both were checked on the same 324,625 steps and pick the same phoneme as the published model on every one. The files are `runs/check_mac.json` and `runs/bench_mac.json`.

## Next

- Run it on a Jetson Orin Nano. Holoscan 5.0 lists it as a tested platform.
- Write the three operators in Holoscan's C++ API.
- Split each sum across a group of GPU threads, to make the kernels themselves faster.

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

That builds the kernels, checks every decoder on one recording day, times them, runs the Holoscan pipeline, checks the kernels on every day, and writes `runs/results.json`. `RUNPOD.md` has the steps for a rented GPU.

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
| `runs/` | The result files: `rtx4000ada/` from the rented GPU, `*_mac.json` from the laptop |
