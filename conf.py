import os
import urllib.request

fs = 16000
epochs = 12
batch_size = 64
num_workers = 10

joint = True

repo_root = os.path.dirname(os.path.abspath(__file__))
work_root = os.environ.get('ESDD2_WORK_ROOT', repo_root)
data_root = ''

train_data = ''
dev_data = ''
eval_data = ''
test_data = ''

checkpoint_root = f'{work_root}/weight'
os.makedirs(checkpoint_root, exist_ok=True)

xlsr2_300m_path = ""

if joint:
    start_joint = 5
    checkpoint = f'{checkpoint_root}/epoch_{epochs}_joint_{start_joint}'
else:
    checkpoint = f'{checkpoint_root}/epoch_{epochs}_no_joint'
    start_joint = epochs

aasist_conf = {
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}

unet_conf = {
    'in_ch': 1,
    'unet_base_ch': 48,
    'unet_layers': 4,
    'out_ch': 2,
}

adam_kwargs = {
    "lr_spr": 1e-3,
    "lr_anti": 1e-5,
    "weight_decay": 1e-5,
}

trainer_conf = {
    "optimizer_kwargs": adam_kwargs,
    "min_lr": 1e-8,
    "no_impr": 10,
    "factor": 0.5,
}
