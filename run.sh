#!/usr/bin/env bash
# Build, check, time and run the pipeline on a machine with an NVIDIA GPU.
# Everything it measures ends up in runs/results.json.
#
#   bash run.sh                    every step
#   bash run.sh pipeline check     only the steps named: build, quick, bench, pipeline, check
#   THREADS=9 bash run.sh          PyTorch CPU threads, if the machine's CPU limit is not detected
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
exec > >(tee -a runs/run.log) 2>&1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
trap 'echo "FAILED in the step above (run.sh line $LINENO)"' ERR

steps="${*:-build quick bench pipeline check}"
threads=${THREADS:+--threads $THREADS}
step() { printf '\n== %s ==\n' "$1"; }
want() { [[ " $steps " == *" $1 "* ]]; }

if [ ! -d data/hdf5_data_final ]; then
    echo "no data/ folder: unpack bundle.tar here first (see RUNPOD.md)"
    exit 1
fi

step "machine"
nvidia-smi
nvcc --version | tail -1
command -v make
command -v g++
python --version

step "install"
python -m pip install -q -r requirements.txt || python -m pip install -q --break-system-packages -r requirements.txt
for dir in /usr/local/cuda/lib64 "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia/cu13/lib"; do
    [ -d "$dir" ] && export LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}"
done
python -c "
import holoscan, torch
assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'
print('holoscan', holoscan.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"

if want build; then
    step "build the kernels"
    make -C cuda
fi

if want quick; then
    step "quick check: every decoder on one recording day"
    python check.py --days 1 --out runs/check_one_day.json $threads
fi

if want bench; then
    step "time each decoder"
    python bench.py $threads
fi

if want pipeline; then
    step "run the Holoscan pipeline"
    for decoder in kernels-ahead kernels-plain pytorch-ahead pytorch-plain; do
        python app.py --decoder "$decoder" --device cuda --out "runs/app_$decoder.json"
    done
    python app.py --decoder kernels-ahead --threads one --out runs/app_kernels-ahead_one-thread.json
fi

if want check; then
    step "full check: the kernels on every recording day in data/"
    python check.py --only kernels $threads
fi

step "results"
python report.py
echo "ALL STEPS PASSED"
