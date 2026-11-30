# Running it on a rented GPU

One command on a rented NVIDIA GPU builds the kernels, checks them against the published model, times every decoder, runs the Holoscan pipeline and writes `runs/results.json`. These are the steps on RunPod. Prices are from runpod.io/pricing as updated on 2026-11-26.

## 1. On the Mac: pack the data

The pod needs the validation recordings and the decoder's weights. Dryad does not allow scripted downloads, so they go up from a machine that already has them.

```bash
python pack.py
```

That writes `bundle.tar` with every recording day, about 1.9 GB. With a slow upload, `python pack.py --days 8` packs the last 8 days, about 0.5 GB; the check then covers those days only and says so.

## 2. Deploy a pod

In the RunPod console: **Pods → + New → Pod**.

1. **GPU:** an **RTX A5000** (24 GB), count 1. It is listed at $0.27 an hour on Secure Cloud and $0.16 on Community Cloud. Any NVIDIA GPU from the Ampere generation on works; the results file records which one it was.
2. **Template:** the official **Runpod PyTorch** template. In its CUDA dropdown pick **13.0**, Ubuntu 24.04. The image name should read `runpod/pytorch:2.2.0-cu1300-torch2130-ubuntu2404` or the same with a newer torch. Holoscan 5.0 needs CUDA 13, so the 12.x images do not work.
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

Each step prints a header, and the script stops at the first failure. It checks one recording day first, so a broken kernel is caught before anything long starts. Then come the timing, the Holoscan pipeline and the check over every day in the bundle. Everything it prints is also in `runs/run.log`. A good run ends with the result tables and `ALL STEPS PASSED`.

## 6. Bring the results back

```bash
cat runs/results.json
```

Copy what it prints, or on the pod run `runpodctl send runs/results.json` and paste the `runpodctl receive` line into a terminal on the Mac, inside this folder's `runs/`.

If a step failed, `runs/run.log` has the reason. Send that back instead.

## 7. Stop paying

On the Pods page, **Terminate** the pod (the trash icon). *Stop* is not enough: a stopped pod still bills for its volume.

## How long it takes

The check over all 41 days is the long part. On an Apple M5 the reference and the two PyTorch live decoders took 24 minutes over those sentences; the pod runs eight decoders, six of them on the GPU. The five pipeline runs play 525 steps each at real pace, 42 seconds apiece.
