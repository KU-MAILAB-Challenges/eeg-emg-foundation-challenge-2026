# Track 1 · Environment

From the track folder, install the training requirements and the competition kit’s data-loading dependencies.

```bash
conda create -n t1_train python=3.12
conda activate t1_train
python -m pip install -r environment/requirements_train_minimal.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

The kit’s NeuralBench and NeuralSet versions are 0.4.0. The recorded package lists are available for [training](requirements_train_frozen.txt) and [inference](requirements_inference_frozen.txt).
