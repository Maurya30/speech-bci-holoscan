# Running it on a rented GPU

One command on a rented NVIDIA GPU builds the kernels, checks them against the published model, times every decoder, runs the Holoscan pipeline and writes `runs/results.json`. These are the steps on RunPod, as I ran them on 2026-12-06 for the results in the README.

## 1. On the Mac: pack the data

The pod needs the validation recordings and the decoder's weights. Dryad does not allow scripted downloads, so they go up from a machine that already has them.

```bash
python pack.py
```

That writes `bundle.tar` with every recording day, about 1.9 GB. With a slow upload, `python pack.py --days 8` packs the last 8 days, about 0.5 GB; the check then covers those days only and says so.

## 2. Deploy a pod

In the RunPod console: **Pods → + New → Pod**.

1. **GPU:** count 1. I used an **RTX 4000 Ada** (20 GB) at $0.29 an hour, because the RTX A5000 and A4500 were out of capacity that day. Any NVIDIA GPU from the Ampere generation on works; the results file records which one it was.
2. **Template:** the official **Runpod PyTorch** template. It opens on a CUDA 12 version, so pick a CUDA 13.0 one from its version list: I used **2.15.0 · CUDA 13.0.0**, image `runpod/pytorch:2.2.0-cu1300-torch2150-ubuntu2404`. Holoscan 5.0 needs CUDA 13, so the 12.x images do not work.
3. If the pod fails to start with "OCI runtime create failed", the host's driver is too old for CUDA 13: under **Additional filters → CUDA Versions** pick 13.0 and deploy again.
4. Keep the default disks. **Deploy**.

## 3. Open a terminal

When the pod shows *Running*: **Connect → Open Web Terminal** (press *Start* first if it is stopped). Then:

```bash
tmux new -s run
```

`tmux` keeps the run going if the browser tab closes. After a disconnect: `tmux attach -t run`.

## 4. Get the code and the data onto the pod

```bash
cd /workspace
git clone https://github.com/Maurya30/speech-bci-holoscan.git
cd speech-bci-holoscan
```

Send the bundle with `runpodctl`, which is already installed on the pod. On the Mac (install it once from docs.runpod.io/runpodctl/overview):

```bash
runpodctl send bundle.tar
```

It prints a line starting `runpodctl receive`. Paste that line into the pod's terminal, inside the `speech-bci-holoscan` folder. When the file has arrived:

```bash
tar -xf bundle.tar
```

The other way, with nothing to install: **Connect → Jupyter Lab**, open `/workspace/speech-bci-holoscan` in the file browser and drag `bundle.tar` into it. Slower, but it works for the 0.5 GB bundle.

## 5. Run

```bash
bash run.sh
```

Each step prints a header, and the script stops at the first failure. It checks every decoder on one recording day first, so a broken kernel is caught before anything long starts. Then come the timing, the Holoscan pipeline and the check of the kernels over every day in the bundle. Everything it prints is also in `runs/run.log`. A good run ends with the result tables and `ALL STEPS PASSED`.

The script reads the pod's CPU limit to choose PyTorch's CPU thread count. If the machine section of the timing shows the wrong count, give it: `THREADS=9 bash run.sh`. Steps can be run on their own, for example `bash run.sh bench pipeline`; the names are `build`, `quick`, `bench`, `pipeline` and `check`.

## 6. Bring the results back

```bash
tar -czf results.tgz runs && runpodctl send results.tgz
```

Paste the `runpodctl receive` line it prints into a terminal on the Mac and unpack `results.tgz` there. `runs/results.json` has the numbers and `runs/run.log` has everything that was printed, including the reason if a step failed.

## 7. Stop paying

On the Pods page, **Terminate** the pod (the trash icon). *Stop* is not enough: a stopped pod still bills for its volume.

## How long it takes

On the RTX 4000 Ada pod: the check of all eight decoders on one day took 6 minutes, the timing about 2, the five pipeline runs about 4 (each plays 525 steps at real pace, 42 seconds), and the check of the kernels over all 41 days took 35 minutes. With the install that is under an hour, so about 30 cents at that price.
