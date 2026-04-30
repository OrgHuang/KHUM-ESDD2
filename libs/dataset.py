import os
import csv
import math
import random
from collections import Counter

import numpy as np
import torch.utils.data as dat

from conf import data_root
from .audio import WaveReader


# =========================
# 基础工具函数
# =========================

def _crop_or_pad(x: np.ndarray, L: int) -> np.ndarray:
    x = x.astype(np.float32)
    n = len(x)

    if n == L:
        return x

    if n > L:
        st = random.randint(0, n - L)
        return x[st:st + L]

    y = np.zeros(L, dtype=np.float32)
    y[:n] = x
    return y


def _random_crop_4s(x: np.ndarray, L: int) -> np.ndarray:
    return _crop_or_pad(x, L)


def _add_noise_snr(x: np.ndarray, snr_db: float) -> np.ndarray:
    sig_pow = np.mean(x ** 2) + 1e-12
    n = np.random.randn(*x.shape).astype(np.float32)
    n_pow = np.mean(n ** 2) + 1e-12
    k = np.sqrt(sig_pow / (n_pow * (10 ** (snr_db / 10))))
    return x + k * n


# =========================
# 数据增强核心
# =========================

def build_mix_4s_selected(
    speech: np.ndarray,
    env: np.ndarray,
    sr: int = 16000,
    mode: str | None = None,
    alpha_range=(0.1, 0.9),
    beta_range=(0.1, 1.0),
    max_offset_sec=0.5,
    snr_range=(20, 40),
    p_d1=0.3,
) -> np.ndarray:

    L = int(4 * sr)

    s4 = _random_crop_4s(speech, L)
    e4 = _random_crop_4s(env, L)

    allowed = ["A1", "B1", "B2", "BC1", "C2", "C3"]

    if mode is None:
        mode = random.choice(allowed)

    if mode == "A1":
        mix = s4.copy()

    elif mode == "B1":
        alpha = random.uniform(*alpha_range)
        ls = int(alpha * L)
        le = L - ls
        s_seg = _crop_or_pad(speech, ls)
        e_seg = _crop_or_pad(env, le)
        mix = np.concatenate([s_seg, e_seg], axis=0).astype(np.float32)

    elif mode == "B2":
        alpha = random.uniform(*alpha_range)
        le = int(alpha * L)
        ls = L - le
        e_seg = _crop_or_pad(env, le)
        s_seg = _crop_or_pad(speech, ls)
        mix = np.concatenate([e_seg, s_seg], axis=0).astype(np.float32)

    elif mode == "BC1":
        beta = random.uniform(*beta_range)
        mix = s4 + beta * e4

    elif mode == "C2":
        beta = random.uniform(*beta_range)
        cut = random.randint(int(0.5 * sr), int(3.5 * sr))

        mix = s4.copy()
        mix[cut:] = s4[cut:] + beta * e4[cut:]

        if random.random() < 0.5:
            mix2 = s4.copy()
            mix2[:cut] = s4[:cut] + beta * e4[:cut]
            mix = mix2

    elif mode == "C3":
        beta = random.uniform(*beta_range)
        max_shift = int(max_offset_sec * sr)
        shift = random.randint(-max_shift, max_shift)

        e_shift = np.zeros_like(e4)
        if shift >= 0:
            e_shift[shift:] = e4[:L - shift]
        else:
            e_shift[:L + shift] = e4[-shift:]

        mix = s4 + beta * e_shift

    else:
        mix = s4.copy()

    if random.random() < p_d1:
        snr = random.uniform(*snr_range)
        mix = _add_noise_snr(mix, snr)

    mix = _crop_or_pad(mix, L)
    mix = np.clip(mix, -1.0, 1.0).astype(np.float32)

    return mix


# =========================
# DataLoader
# =========================

def make_dataloader(train=True, data_kwargs=None, num_workers=8, batch_size=16):

    audio = {}
    ref_speech = {}
    ref_env = {}
    labels = {}
    label_names = {}

    label_map = {
        "spoof_spoof": [0, 0, 0],
        "bonafide_spoof": [1, 0, 0],
        "spoof_bonafide": [0, 1, 0],
        "bonafide_bonafide": [1, 1, 0],
        "original": [1, 1, 1],
        "-": [-1, -1, -1],
    }

    rows = []
    with open(data_kwargs, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    for i, row in enumerate(rows):
        audio[i] = os.path.join(data_root, row["audio_path"])
        labels[i] = label_map[row["label"]]
        label_names[i] = row["label"]
        ref_speech[i] = os.path.join(data_root, row["speech_path"])
        ref_env[i] = os.path.join(data_root, row["env_path"])

    ref_data = [ref_speech, ref_env]

    dataset = Dataset_(
        audio,
        ref_data,
        labels,
        label_names=label_names,
        train=train,
    )

    return dat.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=train,
    )


# =========================
# Dataset
# =========================

class Dataset_(object):

    def __init__(
        self,
        mix_scp="",
        ref_scp=None,
        labels=None,
        label_names=None,
        train=True,
        sample_rate=16000,
        max_aug_factor=5,
    ):
        self.mix = WaveReader(mix_scp, sample_rate=sample_rate)
        self.ref = [WaveReader(ref, sample_rate=sample_rate) for ref in ref_scp]

        self.labels = labels
        self.label_names = label_names
        self.train = train
        self.sr = sample_rate
        self.base_seed = 0

        self.aug_modes = ["A1", "B1", "B2", "BC1", "C2", "C3"]
        self.max_aug_factor = max_aug_factor

        self.base_len = len(self.mix)

        if self.train:
            class_counts = Counter(label_names[i] for i in range(self.base_len))
            max_count = max(class_counts.values())

            self.repeat_factors = {}
            for i in range(self.base_len):
                cls = label_names[i]
                count = class_counts[cls]

                repeat = math.ceil(max_count / count)
                repeat = min(repeat, self.max_aug_factor)

                self.repeat_factors[i] = repeat

            self.index_map = []
            for base_index in range(self.base_len):
                repeat = self.repeat_factors[base_index]
                for copy_id in range(repeat):
                    self.index_map.append((base_index, copy_id))
        else:
            self.index_map = [(i, 0) for i in range(self.base_len)]

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, index):

        base_index, copy_id = self.index_map[index]

        key = self.mix.index_keys[base_index]

        speech = self.ref[0][key][0]
        env = self.ref[1][key][0]

        if self.train and copy_id > 0:
            seed = (
                self.base_seed
                + base_index * 10007
                + copy_id * 9973
            ) & 0xFFFFFFFF

            random.seed(seed)
            np.random.seed(seed)

            mode = random.choice(self.aug_modes)
            mix = build_mix_4s_selected(
                speech,
                env,
                sr=self.sr,
                mode=mode,
            )
        else:
            mix = self.mix[key][0]

        label = np.array(self.labels[base_index], dtype=np.float32)
        path = self.mix[key][1]

        return {
            "mix": mix,
            "ref": [speech, env],
            "label": label,
            "file": path,
        }