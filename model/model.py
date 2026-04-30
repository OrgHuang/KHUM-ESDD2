


import torch
import torch.nn as nn
import torchaudio.transforms as T
from conf import xlsr2_300m_path
# from conf import stepaudio2_mini_path, unet_conf
from .Unet_mask import UNetSTFTComplexRefine
from .stepaudio2_aasist import StepAudio2AASIST, load_stepaudio2_audio_encoder
from transformers import WhisperModel, WhisperFeatureExtractor
import fairseq
from conf import aasist_conf
class AttentiveStatsPooling(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = None):
        super().__init__()
        hidden_dim = hidden_dim or max(dim // 2, 32)
        self.attn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        w = self.attn(x).squeeze(-1)
        w = torch.softmax(w, dim=-1).unsqueeze(-1)

        mu = torch.sum(w * x, dim=1)
        var = torch.sum(w * (x - mu.unsqueeze(1)) ** 2, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mu, std], dim=-1)


class LightAudioTransformer(nn.Module):
    def __init__(
        self,
        n_mels=80,
        d_model=256,
        nhead=4,
        num_layers=4,
        num_classes=2,
        specaug=True,
        freq_mask_F=12,
        time_mask_T=32,
        num_freq_masks=2,
        num_time_masks=2,
        dropout=0.1,
    ):
        super().__init__()

        self.melspec = T.MelSpectrogram(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
            power=2.0,
        )
        self.db = T.AmplitudeToDB(stype="power")

        self.proj = nn.Linear(n_mels, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            batch_first=True,
            dropout=dropout,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.specaug = specaug
        self.freq_mask_F = freq_mask_F
        self.time_mask_T = time_mask_T
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

        self.pool = AttentiveStatsPooling(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _specaugment(self, x):
        if not self.training or not self.specaug:
            return x

        _, t_frames, f_bins = x.shape

        for _ in range(self.num_freq_masks):
            f = torch.randint(0, self.freq_mask_F + 1, (1,), device=x.device).item()
            if f > 0 and f_bins - f > 0:
                f0 = torch.randint(0, f_bins - f + 1, (1,), device=x.device).item()
                x[:, :, f0:f0 + f] = 0.0

        for _ in range(self.num_time_masks):
            t = torch.randint(0, self.time_mask_T + 1, (1,), device=x.device).item()
            if t > 0 and t_frames - t > 0:
                t0 = torch.randint(0, t_frames - t + 1, (1,), device=x.device).item()
                x[:, t0:t0 + t, :] = 0.0

        return x

    def forward(self, wav, return_seq=False):
        if wav.dim() == 3:
            wav = wav.squeeze(1)

        mel = self.melspec(wav)
        mel = self.db(mel)
        x = mel.transpose(1, 2)

        x = self._specaugment(x)
        x = self.proj(x)

        h_seq = self.encoder(x)
        h = self.pool(h_seq)
        logits = self.classifier(h)

        if return_seq:
            return h_seq, h, logits
        return h, logits


class WhisperClassifier(nn.Module):
    def __init__(
        self,
        model_name="openai/whisper-tiny",
        num_classes=2,
        device="cuda",
        freeze_encoder=False,
        dropout=0.1,
    ):
        super().__init__()
        self.device_name = device

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
        self.model = WhisperModel.from_pretrained(model_name)
        self.encoder = self.model.encoder

        d_model = self.model.config.d_model
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, wav, return_seq=False):
        if wav.dim() == 3:
            wav = wav.squeeze(1)

        wav_cpu = wav.detach().float().cpu().numpy()

        feats = self.feature_extractor(
            wav_cpu,
            sampling_rate=16000,
            return_tensors="pt",
        )
        input_features = feats.input_features.to(self.encoder.device)

        enc_out = self.encoder(input_features=input_features)
        h_seq = enc_out.last_hidden_state
        h = h_seq.mean(dim=1)
        logits = self.classifier(h)

        if return_seq:
            return h_seq, h, logits
        return h, logits


class MatchingHead(nn.Module):
    def __init__(self, dim, hidden_dim=None, out_dim=2, dropout=0.1):
        super().__init__()
        hidden_dim = hidden_dim or dim
        out_dim = out_dim or dim

        self.proj_s = nn.Linear(dim, dim)
        self.proj_e = nn.Linear(dim, dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, h_speech, h_env):
        hs = self.proj_s(h_speech)
        he = self.proj_e(h_env)

        fused = torch.cat([
            hs,
            he,
            torch.abs(hs - he),
            hs * he
        ], dim=-1)

        return self.mlp(fused)


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, query_seq, kv_seq):
        attn_out, _ = self.cross_attn(query_seq, kv_seq, kv_seq)
        x = self.norm1(query_seq + attn_out)
        y = self.ffn(x)
        out = self.norm2(x + y)
        return out
    
from .BEATs import BEATs, BEATsConfig

 

############################
## FOR fine-tuned SSL MODEL
############################
import torch
import torch.nn as nn


class SSLModel(nn.Module):
    def __init__(self):
        super().__init__()
        cp_path = ""
        checkpoint = torch.load(cp_path, map_location="cpu")
        cfg = BEATsConfig(checkpoint["cfg"])

        self.model = BEATs(cfg)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        for p in self.model.parameters():
            p.requires_grad = False

        for layer in self.model.encoder.layers[-2:]:
            for p in layer.parameters():
                p.requires_grad = True
        self.out_dim = 768  # 768

    def extract_feat(self, input_data):
        # 这里建议 eval()：作为特征提取器别开 dropout
        self.model.eval()

        if input_data.ndim == 3:
            input_tmp = input_data[:, :, 0]
        else:
            input_tmp = input_data

        padding_mask = torch.zeros_like(input_tmp).bool()

        # 返回 encoder features: (B, T, 768)
        feats = self.model.extract_features(
            input_tmp, padding_mask=padding_mask
        )[0]  # (B, T, D)
        # print(feats)
        return feats
    

class XLSR(nn.Module):
    def __init__(self):
        super(XLSR, self).__init__()
        
        cp_path = xlsr2_300m_path   # Change the pre-trained XLSR model path.
        model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([cp_path], arg_overrides={"device_id": -1})

        self.model = model[0]
        self.out_dim = 1024
        for p in self.model.parameters():
            p.requires_grad = False

        for layer in self.model.encoder.layers[-2:]:
            for p in layer.parameters():
                p.requires_grad = True

    def extract_feat(self, input_data):
        

        self.model.train()
        
        if True:
            # input should be in shape (batch, length)
            if input_data.ndim == 3:
                input_tmp = input_data[:, :, 0]
            else:
                input_tmp = input_data
                
            # [batch, length, dim]
            emb = self.model(input_tmp, mask=False, features_only=True)['x']
        return emb

from typing import Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from conf import xlsr2_300m_path
import fairseq
from .BEATs import BEATs, BEATsConfig


#---------AASIST back-end------------------------#
''' Jee-weon Jung, Hee-Soo Heo, Hemlata Tak, Hye-jin Shim, Joon Son Chung, Bong-Jin Lee, Ha-Jin Yu and Nicholas Evans. 
    AASIST: Audio Anti-Spoofing Using Integrated Spectro-Temporal Graph Attention Networks. 
    In Proc. ICASSP 2022, pp: 6367--6371.'''


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()

        # attention map
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = self._init_new_params(out_dim, 1)

        # project
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        # batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # activate
        self.act = nn.SELU(inplace=True)

        # temperature
        self.temp = 1.
        if "temperature" in kwargs:
            self.temp = kwargs["temperature"]

    def forward(self, x):
        '''
        x   :(#bs, #node, #dim)
        '''
        # apply input dropout
        x = self.input_drop(x)

        # derive attention map
        att_map = self._derive_att_map(x)

        # projection
        x = self._project(x, att_map)

        # apply batch norm
        x = self._apply_BN(x)
        x = self.act(x)
        return x

    def _pairwise_mul_nodes(self, x):
        '''
        Calculates pairwise multiplication of nodes.
        - for attention map
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, #dim)
        '''

        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)

        return x * x_mirror

    def _derive_att_map(self, x):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = self._pairwise_mul_nodes(x)
        # size: (#bs, #node, #node, #dim_out)
        att_map = torch.tanh(self.att_proj(att_map))
        # size: (#bs, #node, #node, 1)
        att_map = torch.matmul(att_map, self.att_weight)

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)

        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)

        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()

        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)

        # attention map
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)

        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weightM = self._init_new_params(out_dim, 1)

        # project
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)

        # batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # activate
        self.act = nn.SELU(inplace=True)

        # temperature
        self.temp = 1.
        if "temperature" in kwargs:
            self.temp = kwargs["temperature"]

    def forward(self, x1, x2, master=None):
        '''
        x1  :(#bs, #node, #dim)
        x2  :(#bs, #node, #dim)
        '''
        #print('x1',x1.shape)
        #print('x2',x2.shape)
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)
        #print('num_type1',num_type1)
        #print('num_type2',num_type2)
        x1 = self.proj_type1(x1)
        #print('proj_type1',x1.shape)
        x2 = self.proj_type2(x2)
        #print('proj_type2',x2.shape)
        x = torch.cat([x1, x2], dim=1)
        #print('Concat x1 and x2',x.shape)
        
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
            #print('master',master.shape)
        # apply input dropout
        x = self.input_drop(x)

        # derive attention map
        att_map = self._derive_att_map(x, num_type1, num_type2)
        #print('master',master.shape)
        # directional edge for master node
        master = self._update_master(x, master)
        #print('master',master.shape)
        # projection
        x = self._project(x, att_map)
        #print('proj x',x.shape)
        # apply batch norm
        x = self._apply_BN(x)
        x = self.act(x)

        x1 = x.narrow(1, 0, num_type1)
        #print('x1',x1.shape)
        x2 = x.narrow(1, num_type1, num_type2)
        #print('x2',x2.shape)
        return x1, x2, master

    def _update_master(self, x, master):

        att_map = self._derive_att_map_master(x, master)
        master = self._project_master(x, master, att_map)

        return master

    def _pairwise_mul_nodes(self, x):
        '''
        Calculates pairwise multiplication of nodes.
        - for attention map
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, #dim)
        '''

        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)

        return x * x_mirror

    def _derive_att_map_master(self, x, master):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = x * master
        att_map = torch.tanh(self.att_projM(att_map))

        att_map = torch.matmul(att_map, self.att_weightM)

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _derive_att_map(self, x, num_type1, num_type2):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = self._pairwise_mul_nodes(x)
        # size: (#bs, #node, #node, #dim_out)
        att_map = torch.tanh(self.att_proj(att_map))
        # size: (#bs, #node, #node, 1)

        att_board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)

        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11)
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22)
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12)
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12)

        att_map = att_board

        

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)

        return x1 + x2

    def _project_master(self, x, master, att_map):

        x1 = self.proj_with_attM(torch.matmul(
            att_map.squeeze(-1).unsqueeze(1), x))
        x2 = self.proj_without_attM(master)

        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)

        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: Union[float, int]):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()
        self.in_dim = in_dim

    def forward(self, h):
        Z = self.drop(h)
        weights = self.proj(Z)
        scores = self.sigmoid(weights)
        new_h = self.top_k_graph(scores, h, self.k)

        return new_h

    def top_k_graph(self, scores, h, k):
        """
        args
        =====
        scores: attention-based weights (#bs, #node, 1)
        h: graph data (#bs, #node, #dim)
        k: ratio of remaining nodes, (float)
        returns
        =====
        h: graph pool applied data (#bs, #node', #dim)
        """
        _, n_nodes, n_feat = h.size()
        n_nodes = max(int(n_nodes * k), 1)
        _, idx = torch.topk(scores, n_nodes, dim=1)
        idx = idx.expand(-1, -1, n_feat)

        h = h * scores
        h = torch.gather(h, 1, idx)

        return h




class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first

        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(in_channels=nb_filts[0],
                               out_channels=nb_filts[1],
                               kernel_size=(2, 3),
                               padding=(1, 1),
                               stride=1)
        self.selu = nn.SELU(inplace=True)

        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(in_channels=nb_filts[1],
                               out_channels=nb_filts[1],
                               kernel_size=(2, 3),
                               padding=(0, 1),
                               stride=1)

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0],
                                             out_channels=nb_filts[1],
                                             padding=(0, 1),
                                             kernel_size=(1, 3),
                                             stride=1)

        else:
            self.downsample = False
        

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x

        #print('out',out.shape)
        out = self.conv1(x)

        #print('aft conv1 out',out.shape)
        out = self.bn2(out)
        out = self.selu(out)
        # print('out',out.shape)
        out = self.conv2(out)
        #print('conv2 out',out.shape)
        
        if self.downsample:
            identity = self.conv_downsample(identity)

        out += identity
        #out = self.mp(out)
        return out


class XLSR2_AASIST(nn.Module):
    def __init__(self, args, device='cuda'):
        super().__init__()

        
        # AASIST parameters
        filts = [128, [1, 32], [32, 32], [32, 64], [64, 64]]
        gat_dims = [64, 32]
        self.gat_dims = gat_dims
        pool_ratios = [0.5, 0.5, 0.5, 0.5]
        temperatures =  [2.0, 2.0, 10.0, 20.0]


        ####
        # create network wav2vec 2.0
        ####

        self.LL = nn.Linear(768, 128)

        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.first_bn1 = nn.BatchNorm2d(num_features=64)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)

        # RawNet2 encoder
        self.encoder = nn.Sequential(
            nn.Sequential(Residual_block(nb_filts=filts[1], first=True)),
            nn.Sequential(Residual_block(nb_filts=filts[2])),
            nn.Sequential(Residual_block(nb_filts=filts[3])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])))

        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1,1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1,1)),
            
        )
        # position encoding
        self.pos_S = nn.Parameter(torch.randn(1, 42, filts[-1][-1]))
        
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        
        # Graph module
        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[0])
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[1])
        # HS-GAL layer 
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2])

        # Graph pooling layers
        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)

        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        
        self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, x, Freq_aug=False):
        #-------pre-trained Wav2vec model fine tunning ------------------------##
        x_ssl_feat = x
        x = self.LL(x_ssl_feat) #(bs,frame_number,feat_out_dim)
        
        # post-processing on front-end features
        x = x.transpose(1, 2)   #(bs,feat_out_dim,frame_number)
        x = x.unsqueeze(dim=1) # add channel 
        x = F.max_pool2d(x, (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        # RawNet2-based encoder
        x = self.encoder(x)
        x = self.first_bn1(x)
        x = self.selu(x)
        
        w = self.attention(x)
        
        #------------SA for spectral feature-------------#
        w1 = F.softmax(w,dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S 
        
        # graph module layer
        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)  # (#bs, #node, #dim)
        
        #------------SA for temporal feature-------------#
        w2 = F.softmax(w,dim=-2)
        m1 = torch.sum(x * w2, dim=-2)
     
        e_T = m1.transpose(1, 2)
       
        # graph module layer
        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)
        
        # learnable master node
        master1 = self.master1.expand(x.size(0), -1, -1)
        master2 = self.master2.expand(x.size(0), -1, -1)

        # inference 1
        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(
            out_T, out_S, master=self.master1)

        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(
            out_T1, out_S1, master=master1)
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        # inference 2
        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(
            out_T, out_S, master=self.master2)
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(
            out_T2, out_S2, master=master2)
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_T = torch.max(out_T1, out_T2)
        out_S = torch.max(out_S1, out_S2)
        master = torch.max(master1, master2)

        # Readout operation
        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)

        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)
        
        last_hidden = torch.cat(
            [T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
        
        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)
        
        return last_hidden, output

class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        q_dim=768,
        kv_dim=768,
        embed_dim=768,
        num_heads=4,
        dropout=0.1,
    ):
        super().__init__()

        self.q_proj = nn.Linear(q_dim, embed_dim)
        self.k_proj = nn.Linear(kv_dim, embed_dim)
        self.v_proj = nn.Linear(kv_dim, embed_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.out_proj = nn.Linear(embed_dim, q_dim)

        # self.norm1 = nn.LayerNorm(q_dim)
        self.norm2 = nn.LayerNorm(q_dim)

        self.ffn = nn.Sequential(
            nn.Linear(q_dim, q_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(q_dim * 4, q_dim),
            nn.Dropout(dropout),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, q, kv, key_padding_mask=None):
        """
        q:  [B, Tq, q_dim]
        kv: [B, Tk, kv_dim]
        """

        residual = q

        q_proj = self.q_proj(q)
        k_proj = self.k_proj(kv)
        v_proj = self.v_proj(kv)

        attn_out, attn_weights = self.cross_attn(
            query=q_proj,
            key=k_proj,
            value=v_proj,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        attn_out = self.out_proj(attn_out)

        x = residual + self.dropout(attn_out)

        # ffn_out = self.ffn(x)
        x = self.norm2(x)

        return x

class Model(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device 
        self.beats_extractor = SSLModel()
        self.xlsr_extractor = XLSR()
        self.ll = nn.Linear(1024, 768)
        self.proj_s = nn.Linear(1024, 128) 
        self.proj_e = nn.Linear(768, 128) 
        self.aasist_speech = XLSR2_AASIST(aasist_conf, 1024) 
        self.aasist_env = XLSR2_AASIST(aasist_conf, 768)
        self.match_head = MatchingHead(384)
        self.cross_xlsr_from_beats = CrossAttentionBlock( q_dim=768, kv_dim=768, embed_dim=768, num_heads=4, dropout=0.1 ) 
        self.cross_beats_from_xlsr = CrossAttentionBlock( q_dim=768, kv_dim=768, embed_dim=768, num_heads=4, dropout=0.1 )
    
    def forward(self, egs):
        beats_feature = self.beats_extractor.extract_feat(egs['mix'])
        xlsr_feature = self.xlsr_extractor.extract_feat(egs['mix'])
        xlsr_768 = self.ll(xlsr_feature)
        
        beats_feature_fused = self.cross_beats_from_xlsr(beats_feature, xlsr_768)
        xlsr_feature_fused = self.cross_xlsr_from_beats(xlsr_768, beats_feature)
        
        h_speech_, res_speech_ = self.aasist_speech(xlsr_feature_fused)
        h_env_, res_env_ = self.aasist_env(beats_feature_fused)
        
        h_s = self.proj_s(xlsr_feature) # [B, 256] 
        h_e = self.proj_e(beats_feature) # [B, 256]
        
        h_s_mean = h_s.mean(dim=1) 
        h_s_max = h_s.max(dim=1).values 
        h_s_std = h_s.std(dim=1) 
        
        h_e_mean = h_e.mean(dim=1) 
        h_e_max = h_e.max(dim=1).values 
        h_e_std = h_e.std(dim=1)
        
        # h_s_norm = torch.norm(h_s, p=2, dim=1)
        # h_e_norm = torch.norm(h_e, p=2, dim=1)
        
        h_s_fu = torch.cat([h_s_mean, h_s_max, h_s_std], dim=-1) 
        h_e_fu = torch.cat([h_e_mean, h_e_max, h_e_std], dim=-1)
        
        res_original = self.match_head(h_s_fu, h_e_fu) # [B,1]
        
        return res_speech_, res_env_, res_original, h_speech_, h_env_