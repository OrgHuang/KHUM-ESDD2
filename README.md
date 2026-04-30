# ESDD2 Project

This repository contains a custom ESDD2 audio spoofing detection project built around a three-head classification design.

The current system uses:
- `BEATs` features for environmental representation
- `XLSR` features for speech representation
- two component classifiers for `speech` and `env`
- one fusion-based `original` classifier
- a final 5-class decision derived from the three binary heads

## Overview

The model predicts:
- whether the speech component is `bonafide` or `spoof`
- whether the environmental component is `bonafide` or `spoof`
- whether the sample is `original` or `non_original`

These outputs are combined into the final ESDD2 5-class label space:
- `original`
- `bonafide_bonafide`
- `spoof_bonafide`
- `bonafide_spoof`
- `spoof_spoof`

## Project Structure

```text
.
├── conf.py                  # paths and training configuration
├── main.py                  # training / eval entry point
├── trainer.py               # trainer and evaluation logic
├── analyze_validation.py    # confusion matrix and t-SNE analysis
├── libs/
│   ├── dataset.py           # CSV-driven dataset and augmentation
│   ├── audio.py             # waveform loading helpers
│   └── utils.py
├── model/
│   ├── model.py             # main model definition
│   ├── XLSR2_AASIST.py      # backend classifier blocks
│   └── ...
├── weight/                  # checkpoints
├── submission/              # submission outputs
└── pretrained_sepformer_whamr16k/ / fairseq_dir/ / model/*.pt
```

## Environment

Recommended Python version:

```bash
python=3.10
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Configuration

Before running anything, edit [conf.py](/home/esdd2/ESDD2-HUANG-V6/conf.py) and fill in:

- `data_root`
- `train_data`
- `dev_data`
- `eval_data`
- `test_data`
- `xlsr2_300m_path`

Example:

```python
data_root = "/path/to/dataset"

train_data = "/path/to/train.csv"
dev_data = "/path/to/val.csv"
eval_data = "/path/to/eval.csv"
test_data = "/path/to/test.csv"

xlsr2_300m_path = "/path/to/xlsr2_300m.pt"
```

The dataset loader expects CSV metadata with fields used in [libs/dataset.py](/home/esdd2/ESDD2-HUANG-V6/libs/dataset.py), including:

- `audio_path`
- `speech_path`
- `env_path`
- `label`

## Training

Run training with:

```bash
python main.py --gpus 0
```

Multi-GPU example:

```bash
python main.py --gpus 0,1
```

Resume training:

```bash
python main.py --gpus 0 --resume /path/to/checkpoint.pt.tar
```

## Evaluation

Evaluate a checkpoint on the configured eval split:

```bash
python main.py --gpus 0 --eval /path/to/checkpoint.pt.tar
```

Run test-time inference:

```bash
python main.py --gpus 0 --test /path/to/checkpoint.pt.tar
```
