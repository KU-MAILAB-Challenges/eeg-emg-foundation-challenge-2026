# Environments

| File | What it is |
|---|---|
| `requirements_train_frozen.txt` | `pip freeze` of the conda environment that trained the six submitted members (Python 3.12.15, Ubuntu 22.04.3, NVIDIA driver 580.82.07, CUDA 12.6 wheels, cuDNN 9.10.2) |
| `requirements_train_minimal.txt` | The packages the training code actually imports, with the same pins |
| `requirements_inference_frozen.txt` | `pip freeze` of the environment used to build the ZIP and to run `test_submission.py` and the official benchopt replay (Python 3.12.14) |

`submission.py` itself imports only `numpy`, `torch` and the kit's `benchmark_utils.base_solver`; the REVE encoder is re-implemented in
the file, so `braindecode` is not needed at inference. On Codabench it ran in the organisers' container.

Create the training environment with:

```bash
conda create -n t1_train python=3.12 && conda activate t1_train
pip install -r environment/requirements_train_minimal.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

`dump_arrays.py` additionally needs the competition kit's own requirements (`neuralbench` / `neuralset` 0.4.0).
