# RECURSOR

Execution-grounded CUDA kernel engineering. RECURSOR generates CUDA source through Backboard, compiles and evaluates kernels on private Kaggle T4 workers, and persists verified outcomes in SQLite.

The evaluation harness pins an adapted NVIDIA ComputeEval suite of 20 challenges (12 development, 8 held out). Correctness is checked before CUDA-event timing, with 30 timing samples per verified kernel. Independent compiler-error and mathematical-error controls validate the evaluation path. The initial compatibility run verified all 20 references and a generated kernel on CUDA 13.0 / NVIDIA Tesla T4.

## Architecture

- `recursor/benchmarks.py` — pinned task manifest, contract prompts and trusted test adaptation.
- `recursor/inference.py` — model generation with fresh threads and memory disabled.
- `recursor/kaggle_worker.py` and `worker/runner.py` — private GPU batches, compilation, correctness, timing and result integrity checks.
- `recursor/storage.py` — transactional run traces and GPU budget accounting.
- `recursor/cli.py` — orchestration and recovery commands.

## Quick start

Install Python 3.12 or newer, then:

```bash
python -m pip install -e '.[kaggle]'
cp .env.example .env
```

Configure a Backboard API key and your Kaggle credentials locally. Never commit either file. Then run:

```bash
recursor doctor
recursor benchmark prepare
recursor worker probe
recursor run smoke
recursor run validate
recursor report
```

Kaggle supplies the GPU execution environment; a local CUDA GPU is not required.

```bash
python -m unittest discover -s tests -v
```

## Results

The completed compatibility record is available in [the execution report](artifacts/day1-report.html) and [technical summary](artifacts/day1-share.png). The report includes measured latency, FP32 throughput, and expected failure controls.

Benchmarks are adapted from [NVIDIA ComputeEval](https://github.com/NVIDIA/compute-eval); the upstream license is retained in `benchmarks/LICENSE.ComputeEval`.
