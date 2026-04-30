import json
from pathlib import Path
from typing import Iterable, Optional, Tuple

import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence


DEFAULT_STEPAUDIO2_REPO_ID = "stepfun-ai/Step-Audio-2-mini"


def _mel_filters(n_mels: int) -> torch.Tensor:
    assert n_mels in {80, 128}, f"Unsupported n_mels: {n_mels}"
    if n_mels == 128:
        return torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=128))
    return torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=80))


def log_mel_spectrogram(audio: Tensor, n_mels: int = 128, padding: int = 479) -> Tensor:
    if padding > 0:
        audio = F.pad(audio, (0, padding))
    window = torch.hann_window(400, device=audio.device)
    stft = torch.stft(audio, 400, 160, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2
    filters = _mel_filters(n_mels).to(audio.device)
    mel_spec = filters @ magnitudes

    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0


def make_non_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    max_len = max_len if max_len > 0 else lengths.max().item()
    seq_range = torch.arange(0, max_len, dtype=torch.int64, device=lengths.device)
    seq_range_expand = seq_range.unsqueeze(0).expand(lengths.size(0), max_len)
    return seq_range_expand < lengths.unsqueeze(-1)


def mask_to_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    assert mask.dtype == torch.bool
    return (1.0 - mask.to(dtype)) * -1.0e10


class LayerNorm(nn.LayerNorm):
    def forward(self, input: Tensor) -> Tensor:
        return super().forward(input).type(input.dtype)


class Linear(nn.Linear):
    def forward(self, input: Tensor) -> Tensor:
        return F.linear(
            input,
            self.weight.to(input.dtype),
            None if self.bias is None else self.bias.to(input.dtype),
        )


class Conv1d(nn.Conv1d):
    def _conv_forward(self, input: Tensor, weight: Tensor, bias: Optional[Tensor]) -> Tensor:
        return super()._conv_forward(
            input,
            weight.to(input.dtype),
            None if bias is None else bias.to(input.dtype),
        )


class MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.query = Linear(n_state, n_state)
        self.key = Linear(n_state, n_state, bias=False)
        self.value = Linear(n_state, n_state)
        self.out = Linear(n_state, n_state)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        wv, _ = self.qkv_attention(q, k, v, mask)
        return self.out(wv)

    def qkv_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor] = None):
        _, _, dim = q.shape
        scale = (dim // self.n_head) ** -0.25
        q = q.view(*q.shape[:2], self.n_head, -1).permute(0, 2, 1, 3) * scale
        k = k.view(*k.shape[:2], self.n_head, -1).permute(0, 2, 3, 1) * scale
        v = v.view(*v.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)

        qk = q @ k
        if mask is not None:
            qk = qk + mask
        weights = F.softmax(qk.float(), dim=-1).to(q.dtype)
        return (weights @ v).permute(0, 2, 1, 3).flatten(start_dim=2), qk.detach()


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = LayerNorm(n_state)
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(
            Linear(n_state, n_mlp),
            nn.GELU(),
            Linear(n_mlp, n_state),
        )
        self.mlp_ln = LayerNorm(n_state)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None):
        x = x + self.attn(self.attn_ln(x.contiguous()), mask=mask)
        x = x + self.mlp(self.mlp_ln(x.contiguous()))
        return x


class StepAudio2AudioEncoder(nn.Module):
    def __init__(self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()
        self.conv1 = Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.positional_embedding = nn.Embedding(n_ctx, n_state)
        self.positional_embedding.requires_grad_(False)
        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.avg_pooler = nn.AvgPool1d(2, stride=2)
        self.after_norm = LayerNorm(n_state)

    def forward(self, x: Tensor, x_len: Tensor) -> Tuple[Tensor, Tensor]:
        time_steps = x.size(-1)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)

        mask = make_non_pad_mask(x_len, time_steps).unsqueeze(1)
        mask = mask_to_bias(mask[:, :, (time_steps + 1) % 2::2], x.dtype)
        x = (x + self.positional_embedding.weight[:x.shape[1], :]).to(x.dtype)

        for block in self.blocks:
            x = block(x, mask.unsqueeze(1))

        x = x.permute(0, 2, 1)
        x = self.avg_pooler(x)
        x = x.permute(0, 2, 1)
        x_len = (x_len + 1) // 2 // 2
        return self.after_norm(x.contiguous()), x_len


def _find_hf_cached_file(repo_id: str, filename: str) -> Optional[Path]:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    repo_cache = hub_root / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not repo_cache.exists():
        return None

    candidates = sorted(
        (snap / filename for snap in repo_cache.iterdir() if snap.is_dir() and (snap / filename).exists()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _load_json_from_ref(model_ref: str, filename: str):
    ref_path = Path(model_ref).expanduser()
    if ref_path.exists():
        return json.loads((ref_path.resolve() / filename).read_text()), "local", ref_path.resolve()

    repo_id = model_ref if "/" in model_ref and not model_ref.startswith("/") else DEFAULT_STEPAUDIO2_REPO_ID
    cached_file = _find_hf_cached_file(repo_id, filename)
    if cached_file is not None:
        return json.loads(cached_file.read_text()), "hub", repo_id
    try:
        file_path = hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
    except Exception:
        file_path = hf_hub_download(repo_id=repo_id, filename=filename)
    return json.loads(Path(file_path).read_text()), "hub", repo_id


def load_stepaudio2_audio_encoder(model_path: str, freeze_encoder: bool = False):
    try:
        config, source_kind, source_ref = _load_json_from_ref(model_path, "config.json")
        index, _, _ = _load_json_from_ref(model_path, "model.safetensors.index.json")
    except Exception as exc:
        raise FileNotFoundError(
            "Unable to locate StepAudio2-mini weights. "
            f"Tried local path/repo '{model_path}' and fallback repo '{DEFAULT_STEPAUDIO2_REPO_ID}'. "
            "Set STEPAUDIO2_MINI_PATH to a valid local directory or a reachable Hugging Face repo id."
        ) from exc

    audio_cfg = config["audio_encoder_config"]

    encoder = StepAudio2AudioEncoder(
        n_mels=audio_cfg["n_mels"],
        n_ctx=audio_cfg["n_audio_ctx"],
        n_state=audio_cfg["n_audio_state"],
        n_head=audio_cfg["n_audio_head"],
        n_layer=audio_cfg["n_audio_layer"],
    )
    weight_map = index["weight_map"]

    encoder_weights = {}
    shards = {}
    for full_key, filename in weight_map.items():
        if not full_key.startswith("encoder."):
            continue
        shards.setdefault(filename, []).append(full_key)

    for filename, keys in shards.items():
        if source_kind == "local":
            shard_path = source_ref / filename
        else:
            shard_path = _find_hf_cached_file(source_ref, filename)
            if shard_path is None:
                try:
                    shard_path = Path(hf_hub_download(repo_id=source_ref, filename=filename, local_files_only=True))
                except Exception:
                    shard_path = Path(hf_hub_download(repo_id=source_ref, filename=filename))
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for full_key in keys:
                encoder_weights[full_key[len("encoder."):]] = handle.get_tensor(full_key)

    incompatible = encoder.load_state_dict(encoder_weights, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Failed to load StepAudio2-mini audio encoder cleanly: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )

    if freeze_encoder:
        for param in encoder.parameters():
            param.requires_grad = False

    return encoder, audio_cfg["n_mels"], audio_cfg["n_audio_state"]


def extract_stepaudio2_audio_features(audio_encoder: nn.Module, input_data: Tensor, n_mels: int) -> Tensor:
    if input_data.ndim == 3:
        if input_data.size(-1) == 1:
            input_data = input_data.squeeze(-1)
        elif input_data.size(1) == 1:
            input_data = input_data.squeeze(1)
        else:
            input_data = input_data[:, :, 0]

    input_data = input_data.float()
    device = input_data.device

    mels = [log_mel_spectrogram(wav, n_mels=n_mels).to(device) for wav in input_data]
    feat_lens = torch.tensor([mel.size(1) - 2 for mel in mels], dtype=torch.int32, device=device)
    padded = pad_sequence([mel.t() for mel in mels], batch_first=True, padding_value=0.0)
    padded = padded.transpose(1, 2)

    feats, _ = audio_encoder(padded, feat_lens)
    return feats.float()


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = self._init_new_params(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = kwargs.get("temperature", 1.0)

    def forward(self, x):
        x = self.input_drop(x)
        att_map = self._derive_att_map(x)
        x = self._project(x, att_map)
        x = self._apply_bn(x)
        return self.act(x)

    def _pairwise_mul_nodes(self, x):
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        return x * x.transpose(1, 2)

    def _derive_att_map(self, x):
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))
        att_map = torch.matmul(att_map, self.att_weight) / self.temp
        return F.softmax(att_map, dim=-2)

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _apply_bn(self, x):
        org_size = x.size()
        x = self.bn(x.view(-1, org_size[-1]))
        return x.view(org_size)

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)

        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_proj_m = nn.Linear(in_dim, out_dim)

        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weight_m = self._init_new_params(out_dim, 1)

        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_att_m = nn.Linear(in_dim, out_dim)
        self.proj_without_att_m = nn.Linear(in_dim, out_dim)

        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = kwargs.get("temperature", 1.0)

    def forward(self, x1, x2, master=None):
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)
        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)
        x = torch.cat([x1, x2], dim=1)

        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)

        x = self.input_drop(x)
        att_map = self._derive_att_map(x, num_type1, num_type2)
        master = self._update_master(x, master)
        x = self._project(x, att_map)
        x = self._apply_bn(x)
        x = self.act(x)

        x1 = x.narrow(1, 0, num_type1)
        x2 = x.narrow(1, num_type1, num_type2)
        return x1, x2, master

    def _update_master(self, x, master):
        att_map = self._derive_att_map_master(x, master)
        return self._project_master(x, master, att_map)

    def _pairwise_mul_nodes(self, x):
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        return x * x.transpose(1, 2)

    def _derive_att_map_master(self, x, master):
        att_map = x * master
        att_map = torch.tanh(self.att_proj_m(att_map))
        att_map = torch.matmul(att_map, self.att_weight_m) / self.temp
        return F.softmax(att_map, dim=-2)

    def _derive_att_map(self, x, num_type1, num_type2):
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))

        att_board = torch.zeros_like(att_map[..., 0]).unsqueeze(-1)
        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11
        )
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22
        )
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12
        )
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12
        )

        return F.softmax(att_board / self.temp, dim=-2)

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _project_master(self, x, master, att_map):
        x1 = self.proj_with_att_m(torch.matmul(att_map.squeeze(-1).unsqueeze(1), x))
        x2 = self.proj_without_att_m(master)
        return x1 + x2

    def _apply_bn(self, x):
        org_size = x.size()
        x = self.bn(x.view(-1, org_size[-1]))
        return x.view(org_size)

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: float):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()

    def forward(self, h):
        z = self.drop(h)
        scores = self.sigmoid(self.proj(z))
        return self.top_k_graph(scores, h, self.k)

    def top_k_graph(self, scores, h, k):
        _, n_nodes, n_feat = h.size()
        n_nodes = max(int(n_nodes * k), 1)
        _, idx = torch.topk(scores, n_nodes, dim=1)
        idx = idx.expand(-1, -1, n_feat)
        return torch.gather(h, 1, idx)


class ResidualBlock(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first

        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.lrelu = nn.LeakyReLU(negative_slope=0.3)

        self.conv1 = nn.Conv2d(
            in_channels=nb_filts[0],
            out_channels=nb_filts[1],
            kernel_size=(2, 3),
            padding=(1, 1),
            stride=1,
        )

        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(
            in_channels=nb_filts[1],
            out_channels=nb_filts[1],
            kernel_size=(2, 3),
            padding=(0, 1),
            stride=1,
        )

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(
                in_channels=nb_filts[0],
                out_channels=nb_filts[1],
                kernel_size=(1, 3),
                padding=(0, 1),
                stride=1,
            )
        else:
            self.downsample = False
        self.mp = nn.MaxPool2d((1, 3))

    def forward(self, x):
        identity = x
        if not self.first:
            x = self.bn1(x)
            x = self.lrelu(x)
        x = self.conv1(x)
        x = self.bn2(x)
        x = self.lrelu(x)
        x = self.conv2(x)
        if self.downsample:
            identity = self.conv_downsample(identity)
        x += identity
        if x.size(-1) >= 3:
            return self.mp(x)
        return x


class StepAudio2AASIST(nn.Module):
    def __init__(self, audio_encoder: nn.Module, n_mels: int, encoder_out_dim: int):
        super().__init__()
        filts = [128, [1, 32], [32, 32], [32, 64], [64, 64]]
        gat_dims = [64, 32]
        temperatures = [2.0, 2.0, 100.0, 100.0]

        self.audio_encoder = audio_encoder
        self.n_mels = n_mels
        self.LL = nn.Linear(encoder_out_dim, 128)

        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.first_bn1 = nn.BatchNorm2d(num_features=64)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)

        self.encoder = nn.Sequential(
            ResidualBlock(nb_filts=filts[1], first=True),
            ResidualBlock(nb_filts=filts[2]),
            ResidualBlock(nb_filts=filts[3]),
            ResidualBlock(nb_filts=filts[4]),
            ResidualBlock(nb_filts=filts[4]),
            ResidualBlock(nb_filts=filts[4]),
        )

        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1, 1)),
        )

        self.pos_s = nn.Parameter(torch.randn(1, 42, filts[-1][-1]))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))

        self.gat_layer_s = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temperatures[0])
        self.gat_layer_t = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temperatures[1])

        self.htrg_gat_layer_st11 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.htrg_gat_layer_st12 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temperatures[2])
        self.htrg_gat_layer_st21 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.htrg_gat_layer_st22 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temperatures[2])

        self.pool_s = GraphPool(0.5, gat_dims[0], 0.3)
        self.pool_t = GraphPool(0.5, gat_dims[0], 0.3)
        self.pool_hs1 = GraphPool(0.5, gat_dims[1], 0.3)
        self.pool_ht1 = GraphPool(0.5, gat_dims[1], 0.3)
        self.pool_hs2 = GraphPool(0.5, gat_dims[1], 0.3)
        self.pool_ht2 = GraphPool(0.5, gat_dims[1], 0.3)

        self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, x):
        x_ssl_feat = extract_stepaudio2_audio_features(self.audio_encoder, x, self.n_mels)
        x = self.LL(x_ssl_feat)

        x = x.transpose(1, 2)
        x = x.unsqueeze(dim=1)
        x = F.max_pool2d(x, (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        x = self.encoder(x)
        x = self.first_bn1(x)
        x = self.selu(x)

        w = self.attention(x)

        w1 = F.softmax(w, dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_s = m.transpose(1, 2) + self.pos_s
        gat_s = self.gat_layer_s(e_s)
        out_s = self.pool_s(gat_s)

        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)
        e_t = m1.transpose(1, 2)
        gat_t = self.gat_layer_t(e_t)
        out_t = self.pool_t(gat_t)

        out_t1, out_s1, master1 = self.htrg_gat_layer_st11(out_t, out_s, master=self.master1)
        out_s1 = self.pool_hs1(out_s1)
        out_t1 = self.pool_ht1(out_t1)

        out_t_aug, out_s_aug, master_aug = self.htrg_gat_layer_st12(out_t1, out_s1, master=master1)
        out_t1 = out_t1 + out_t_aug
        out_s1 = out_s1 + out_s_aug
        master1 = master1 + master_aug

        out_t2, out_s2, master2 = self.htrg_gat_layer_st21(out_t, out_s, master=self.master2)
        out_s2 = self.pool_hs2(out_s2)
        out_t2 = self.pool_ht2(out_t2)

        out_t_aug, out_s_aug, master_aug = self.htrg_gat_layer_st22(out_t2, out_s2, master=master2)
        out_t2 = out_t2 + out_t_aug
        out_s2 = out_s2 + out_s_aug
        master2 = master2 + master_aug

        out_t1 = self.drop_way(out_t1)
        out_t2 = self.drop_way(out_t2)
        out_s1 = self.drop_way(out_s1)
        out_s2 = self.drop_way(out_s2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_t = torch.max(out_t1, out_t2)
        out_s = torch.max(out_s1, out_s2)
        master = torch.max(master1, master2)

        t_max, _ = torch.max(torch.abs(out_t), dim=1)
        t_avg = torch.mean(out_t, dim=1)
        s_max, _ = torch.max(torch.abs(out_s), dim=1)
        s_avg = torch.mean(out_s, dim=1)

        last_hidden = torch.cat([t_max, t_avg, s_max, s_avg, master.squeeze(1)], dim=1)
        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)
        return last_hidden, output
