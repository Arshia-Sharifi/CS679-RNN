# minRNN Foundations

A notebook implementing minGRU and minLSTM from [Were RNNs All We Needed?](https://arxiv.org/abs/2410.01201) (Feng et al., 2024). It compares sequential, parallel log-space, and chunked parallel scans, with correctness tests and a numerical-stability comparison.

Open [`minRNN_Foundations.ipynb`](minRNN_Foundations.ipynb) in Google Colab and run the cells. This is the core notebook: it defines the `minGRU`/`minLSTM` classes and the scan functions that every task notebook below imports and builds on.

## Task notebooks

- [`SelectiveCopyingTask.ipynb`](SelectiveCopyingTask.ipynb): trains minGRU, minLSTM, and Mamba on the selective copying benchmark. Results in [`SelectiveCopyingTask - Results.txt`](SelectiveCopyingTask%20-%20Results.txt).
- [`LocomotionTask.ipynb`](LocomotionTask.ipynb): swaps minGRU/minLSTM into a Decision Transformer for the MuJoCo locomotion task. Results in [`LocomotionTask - Results.txt`](LocomotionTask%20-%20Results.txt).
- [`ShakespeareModelling.ipynb`](ShakespeareModelling.ipynb): character-level language modelling to compare minGRU and minLSTM against Mamba and a Transformer baseline. Results and graphs are in the notebook!
- [`AMDPortabilityBenchmark.ipynb`](AMDPortabilityBenchmark.ipynb): benchmarks minGRU, minLSTM, and Mamba on AMD ROCm against NVIDIA CUDA to measure training step time across sequence lengths. Results and graphs are in the notebook!

```mermaid
flowchart LR
    core["minRNN_Foundations.ipynb<br/>core minGRU / minLSTM + scans"]
    core --> copy["SelectiveCopyingTask.ipynb"]
    core --> loco["LocomotionTask.ipynb"]
    core --> shake["ShakespeareModelling.ipynb"]
    core --> amd["AMDPortabilityBenchmark.ipynb"]
```

## Generative AI declaration

See [`GenAI_Declaration - Arshia.txt`](<GenAI_Declaration - Arshia.txt>) and [`GenAI_Declaration - Evan.txt`](<GenAI_Declaration - Evan.txt>).
