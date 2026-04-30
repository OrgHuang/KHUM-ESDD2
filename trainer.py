# # trainer.py
# import time
# import os
# import math
# import numpy as np

# import torch
# import torch as th
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim

# from tqdm import tqdm
# from torch.optim.lr_scheduler import ReduceLROnPlateau
# from sklearn.metrics import recall_score, f1_score, precision_score

# from conf import work_root
# from libs.eval_metrics import compute_eers
# from libs.utils import get_logger


# def load_obj(obj, device):
#     """
#     Offload tensor object in obj to cuda device
#     """
#     def cuda(o):
#         return o.to(device) if isinstance(o, th.Tensor) else o

#     if isinstance(obj, dict):
#         return {key: load_obj(obj[key], device) for key in obj}
#     elif isinstance(obj, list):
#         return [load_obj(val, device) for val in obj]
#     else:
#         return cuda(obj)


# def focal_loss_logits(logits, target, gamma=2.0, alpha=None, reduction="mean"):
#     """
#     logits: [B,2]
#     target: [B] with 0/1 labels
#     """
#     if logits.numel() == 0:
#         return logits.new_tensor(0.0)

#     logp = F.log_softmax(logits, dim=-1)
#     p = logp.exp()
#     tgt = target.long()

#     idx = torch.arange(tgt.numel(), device=tgt.device)
#     logpt = logp[idx, tgt]
#     pt = p[idx, tgt]

#     if alpha is None:
#         at = torch.ones_like(pt)
#     elif isinstance(alpha, float):
#         alpha_t = torch.tensor(alpha, device=tgt.device, dtype=pt.dtype)
#         at = torch.where(tgt == 1, alpha_t, 1.0 - alpha_t)
#     else:
#         at = alpha[tgt]

#     loss = -at * (1.0 - pt).pow(gamma) * logpt

#     if reduction == "mean":
#         return loss.mean()
#     elif reduction == "sum":
#         return loss.sum()
#     return loss


# def si_sdr_loss(estimate, target, eps=1e-8):
#     """
#     Negative SI-SDR (minimize).
#     estimate, target: [B,T]
#     """
#     estimate = estimate - estimate.mean(dim=-1, keepdim=True)
#     target = target - target.mean(dim=-1, keepdim=True)

#     s_target = (
#         torch.sum(estimate * target, dim=-1, keepdim=True) * target
#     ) / (torch.sum(target ** 2, dim=-1, keepdim=True) + eps)

#     e_noise = estimate - s_target

#     ratio = (torch.sum(s_target ** 2, dim=-1) + eps) / (torch.sum(e_noise ** 2, dim=-1) + eps)
#     si_sdr = 10.0 * torch.log10(ratio + eps)
#     return -si_sdr.mean()


# def mrstft_loss(
#     x,
#     y,
#     fft_sizes=(512, 1024, 2048),
#     hop_sizes=(50, 120, 240),
#     win_lengths=(240, 600, 1200),
# ):
#     """
#     Multi-resolution STFT loss:
#     spectral convergence + log magnitude loss
#     x, y: [B,T]
#     """
#     total_sc = 0.0
#     total_mag = 0.0

#     for n_fft, hop, win in zip(fft_sizes, hop_sizes, win_lengths):
#         window = torch.hann_window(win, device=x.device)

#         X = torch.stft(
#             x, n_fft=n_fft, hop_length=hop, win_length=win,
#             window=window, return_complex=True
#         )
#         Y = torch.stft(
#             y, n_fft=n_fft, hop_length=hop, win_length=win,
#             window=window, return_complex=True
#         )

#         X_mag = X.abs()
#         Y_mag = Y.abs()

#         sc = torch.norm(Y_mag - X_mag, p="fro") / (torch.norm(Y_mag, p="fro") + 1e-8)
#         mag = F.l1_loss(torch.log(X_mag + 1e-7), torch.log(Y_mag + 1e-7))

#         total_sc = total_sc + sc
#         total_mag = total_mag + mag

#     return total_sc + total_mag


# class SimpleTimer(object):
#     """
#     A simple timer
#     """
#     def __init__(self):
#         self.reset()

#     def reset(self):
#         self.start = time.time()

#     def elapsed(self):
#         return (time.time() - self.start) / 60


# class Trainer(object):
#     def __init__(
#         self,
#         nnet,
#         checkpoint="checkpoint",
#         gpuid=0,
#         optimizer_kwargs=None,
#         min_lr=0,
#         patience=0,
#         factor=0.5,
#         resume=None,
#         eval=None,
#         test=None,
#         no_impr=5,
#         start_joint=3,
#         decode_mode="final",      # "final" | "aux" | "avg"
#         use_amp=False,
#     ):
#         if not th.cuda.is_available():
#             raise RuntimeError("CUDA device unavailable...exit")
#         if not isinstance(gpuid, tuple):
#             gpuid = (gpuid,)

#         self.device = f"cuda:{gpuid[0]}"
#         self.eval = eval
#         self.test = test
#         self.optimizer_kwargs = optimizer_kwargs or {}
#         self.gpuid = gpuid

#         if checkpoint and not os.path.exists(checkpoint):
#             os.makedirs(checkpoint)
#         self.checkpoint = checkpoint
#         self.logger = get_logger(os.path.join(checkpoint, "trainer.log"), file=True)

#         self.cur_epoch = 0
#         self.no_impr = no_impr
#         self.start_joint = start_joint
#         self.decode_mode = decode_mode

#         if resume:
#             if not os.path.exists(resume):
#                 raise FileNotFoundError(f"Could not find resume checkpoint: {resume}")

#             self.logger.info(f"Loading checkpoint from {resume}")
#             cpt = th.load(resume, map_location="cpu")
#             self.cur_epoch = cpt["epoch"] + 1
#             self.logger.info(f"Resume training from epoch {self.cur_epoch}")

#             nnet.load_state_dict(cpt["model_state_dict"])
#             self.nnet = nnet.to(self.device)

#             self.optimizer = self.make_optimizer(self.nnet)
#             if "optim_state_dict" in cpt:
#                 self.optimizer.load_state_dict(cpt["optim_state_dict"])
#                 self.logger.info("Optimizer state resumed.")
#             else:
#                 self.logger.warning("No optimizer state found in checkpoint.")
#         else:
#             self.nnet = nnet.to(self.device)
#             self.optimizer = self.make_optimizer(self.nnet)

#         self.scheduler = ReduceLROnPlateau(
#             self.optimizer,
#             mode="max",
#             factor=factor,
#             patience=patience,
#             min_lr=min_lr,
#         )

#         self.num_params = sum([param.nelement() for param in nnet.parameters()]) / 10.0 ** 6
#         self.logger.info("Model summary:\n{}".format(nnet))
#         self.logger.info("Loading model to GPUs:{}, #param: {:.2f}M".format(gpuid, self.num_params))

#         self.use_amp = use_amp
#         self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

#     def make_optimizer(self, model):
#         lr_spr = self.optimizer_kwargs.get("lr_spr", 1e-4)
#         lr_anti = self.optimizer_kwargs.get("lr_anti", 1e-4)
#         weight_decay = self.optimizer_kwargs.get("weight_decay", 0.0)

#         optimizer = optim.Adam(
#             [
#                 {"params": model.spar.parameters(), "lr": lr_spr},
#                 {"params": model.aasist_original.parameters(), "lr": lr_anti},
#                 {"params": model.aasist_speech.parameters(), "lr": lr_anti},
#                 {"params": model.aasist_env.parameters(), "lr": lr_anti},
#                 {"params": model.matching_head.parameters(), "lr": lr_anti},
#                 {"params": model.original_proj.parameters(), "lr": lr_anti},
#                 {"params": model.cross_attn_speech.parameters(), "lr": lr_anti},
#                 {"params": model.cross_attn_env.parameters(), "lr": lr_anti},
#                 {"params": model.speech_refine.parameters(), "lr": lr_anti},
#                 {"params": model.env_refine.parameters(), "lr": lr_anti},
#                 {"params": model.speech_classifier_fused.parameters(), "lr": lr_anti},
#                 {"params": model.env_classifier_fused.parameters(), "lr": lr_anti},
#             ],
#             weight_decay=weight_decay,
#         )
#         return optimizer

#     def save_checkpoint(self, best=True):
#         cpt = {
#             "epoch": self.cur_epoch,
#             "model_state_dict": self.nnet.state_dict(),
#             "optim_state_dict": self.optimizer.state_dict(),
#         }
#         th.save(
#             cpt,
#             os.path.join(
#                 self.checkpoint,
#                 "{}.pt.tar".format("best_epoch" + str(self.cur_epoch) if best else "last"),
#             ),
#         )

#     def sep_weights(self, epoch: int):
#         """
#         Scheduled separation weights:
#         - early: stronger MSE to stabilize separator
#         - mid: decay MSE
#         - late: keep low MSE + MRSTFT + small SI-SDR
#         """
#         if epoch <= 3:
#             return 10.0, 1.0, 0.0
#         elif epoch <= 10:
#             lam_mse = 10.0 - (epoch - 3) * (8.0 / 7.0)  # 10 -> 2
#             return float(lam_mse), 1.0, 0.0
#         else:
#             return 1.0, 1.0, 0.1

#     def compute_loss(self, egs, jointed=False):
#         raise NotImplementedError

#     def only_eval(self, model_path, eval_loader):
#         if not os.path.exists(model_path):
#             raise FileNotFoundError(f"Eval mode: model {model_path} not found")
#         cpt = th.load(model_path, map_location="cpu")
#         self.nnet.load_state_dict(cpt["model_state_dict"])
#         self.logger.info(f"Loaded model from {model_path}, epoch {cpt['epoch']}")
#         print(f"Loaded model from {model_path}, epoch {cpt['epoch']}")
#         self.nnet.to(self.device)
#         self.eval_fn(eval_loader, mode="eval")

#     def train(self, data_loader, jointed, epoch):
#         self.logger.info("Set train mode...")
#         print(f"\n========== TRAIN EPOCH {epoch} ==========")
#         self.nnet.train()

#         i = 0
#         all_sep = 0.0
#         all_loss = 0.0

#         for egs in tqdm(data_loader, desc=f"Train: {epoch}"):
#             egs = load_obj(egs, self.device)

#             self.optimizer.zero_grad(set_to_none=True)

#             with torch.cuda.amp.autocast(enabled=self.use_amp):
#                 loss, sep_loss = self.compute_loss(egs, jointed)

#             self.scaler.scale(loss).backward()
#             self.scaler.step(self.optimizer)
#             self.scaler.update()

#             all_loss += float(loss.detach().cpu().item())
#             all_sep += float(sep_loss.detach().cpu().item())
#             i += 1

#         avg_loss = all_loss / max(i, 1)
#         avg_sep = all_sep / max(i, 1)

#         print(f"[Epoch {epoch}] Train Loss: {avg_loss:.6f} | Train SepLoss: {avg_sep:.6f}")
#         self.logger.info(f"[Epoch {epoch}] Train Loss: {avg_loss:.6f} | Train SepLoss: {avg_sep:.6f}")

#         return avg_loss, avg_sep

#     def _decode_head_logits(self, aux_logits, final_logits):
#         """
#         Select which speech/env head logits to decode with.
#         """
#         if self.decode_mode == "aux":
#             return aux_logits
#         elif self.decode_mode == "avg":
#             return 0.5 * (aux_logits + final_logits)
#         else:
#             return final_logits  # default

#     def eval_fn(self, data_loader, mode):
#         self.logger.info(f"Set {mode} mode...")
#         print(f"\n========== {mode.upper()} ==========")
#         self.nnet.eval()

#         label_map = {
#             (-1, -1, -1): -1,
#             (0, 0, 1): 0,
#             (0, 1, 1): 0,
#             (1, 0, 1): 0,
#             (1, 1, 1): 0,
#             (1, 1, 0): 1,
#             (0, 1, 0): 2,
#             (1, 0, 0): 3,
#             (0, 0, 0): 4,
#         }

#         inv_map = {
#             0: (1, 1, 1),
#             1: (1, 1, 0),
#             2: (0, 1, 0),
#             3: (1, 0, 0),
#             4: (0, 0, 0),
#         }

#         def softmax_np(x):
#             x = x - np.max(x, axis=1, keepdims=True)
#             e = np.exp(x)
#             return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)

#         def p1_from_logits(logits_2col):
#             return softmax_np(logits_2col)[:, 1]

#         all_labels, file_list = [], []
#         all_labels_list = []
#         speech_logits_list, env_logits_list, original_logits_list = [], [], []

#         with th.no_grad():
#             for egs in tqdm(data_loader, desc=f"{mode}:"):
#                 egs = load_obj(egs, self.device)

#                 labels = egs["label"].cpu().numpy().tolist()
#                 true_labels = [label_map[tuple(lbl)] for lbl in labels]

#                 if len(self.gpuid) <= 1:
#                     res = self.nnet(egs)
#                 else:
#                     res = th.nn.parallel.data_parallel(self.nnet, egs, device_ids=self.gpuid)

#                 (
#                     speech_, env_,
#                     res_speech_aux, res_env_aux,
#                     res_speech_final, res_env_final,
#                     res_original_score,
#                     h_original, h_speech_aux, h_env_aux, h_speech_final, h_env_final
#                 ) = res

#                 # IMPORTANT FIX:
#                 # decode with the same family of heads we optimize/deploy
#                 speech_logits = self._decode_head_logits(res_speech_aux, res_speech_final)
#                 env_logits = self._decode_head_logits(res_env_aux, res_env_final)

#                 speech_logits_list.append(speech_logits.detach().cpu().numpy())
#                 env_logits_list.append(env_logits.detach().cpu().numpy())
#                 original_logits_list.append(res_original_score.detach().cpu().numpy())

#                 all_labels_list.extend(labels)
#                 file_list.extend(egs["file"])
#                 all_labels.extend(true_labels)

#         speech_logits = np.vstack(speech_logits_list)
#         env_logits = np.vstack(env_logits_list)
#         original_logits = np.vstack(original_logits_list)

#         speech_scores = p1_from_logits(speech_logits)
#         env_scores = p1_from_logits(env_logits)
#         original_scores = p1_from_logits(original_logits)

#         # Soft 5-class decoding
#         ws, we, wo = 1.0, 1.0, 1.0
#         all_preds = []
#         for ps, pe, po in zip(speech_scores, env_scores, original_scores):
#             best_k, best_score = None, -1e18
#             for k, (bs, be, bo) in inv_map.items():
#                 ss = ps if bs == 1 else (1.0 - ps)
#                 se = pe if be == 1 else (1.0 - pe)
#                 so = po if bo == 1 else (1.0 - po)

#                 score = (
#                     ws * np.log(ss + 1e-8)
#                     + we * np.log(se + 1e-8)
#                     + wo * np.log(so + 1e-8)
#                 )
#                 if score > best_score:
#                     best_score, best_k = score, k
#             all_preds.append(best_k)

#         # Submission mode
#         if all_labels and all_labels[0] == -1:
#             self.logger.info("==========Evaluation==========")
#             print("==========Evaluation==========")
#             res_path = f"{work_root}submission/"
#             os.makedirs(res_path, exist_ok=True)
#             with open(f"{res_path}prediction.txt", "w", encoding="utf-8") as f:
#                 for fname, speech_score, env_score, original_score, pred in zip(
#                     file_list, speech_scores, env_scores, original_scores, all_preds
#                 ):
#                     fname_only = os.path.basename(fname)
#                     f.write(f"{fname_only}|{pred}|{original_score}|{speech_score}|{env_score}\n")

#             import zipfile
#             with zipfile.ZipFile(f"{res_path}prediction.txt.zip", "w", zipfile.ZIP_DEFLATED) as zf:
#                 zf.write(f"{res_path}prediction.txt", arcname="prediction.txt")

#             msg = (
#                 f"{res_path}prediction.txt and prediction.txt.zip saved, "
#                 "please upload prediction.txt.zip to codabench for scoring!"
#             )
#             self.logger.info(msg)
#             print(msg)
#             return None

#         eer_results = compute_eers(
#             speech_scores,
#             env_scores,
#             original_scores,
#             all_labels_list,
#         )

#         precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
#         recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
#         f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

#         eer_msg = (
#             f"{mode} Results - "
#             f"original_eer: {eer_results['EER_original']:.4f}, "
#             f"speech_eer: {eer_results['EER_speech']:.4f}, "
#             f"env_eer: {eer_results['EER_env']:.4f}"
#         )
#         score_msg = (
#             f"{mode} Results - "
#             f"Precision: {precision:.4f}, "
#             f"Recall: {recall:.4f}, "
#             f"F1: {f1:.4f}"
#         )

#         self.logger.info(eer_msg)
#         self.logger.info(score_msg)

#         print(eer_msg)
#         print(score_msg)

#         return {
#             "precision": precision,
#             "recall": recall,
#             "f1": f1,
#             "eer_original": eer_results["EER_original"],
#             "eer_speech": eer_results["EER_speech"],
#             "eer_env": eer_results["EER_env"],
#         }

#     def run(self, train_loader, dev_loader, eval_loader, test_loader, num_epochs=50):
#         if self.eval is not None:
#             self.only_eval(self.eval, eval_loader)
#             return
#         if self.test is not None:
#             self.only_eval(self.test, test_loader)
#             return

#         no_impr = 0
#         best_dev_f1 = 0.0
#         self.scheduler.best = best_dev_f1

#         while self.cur_epoch < num_epochs:
#             self.cur_epoch += 1
#             cur_lr = self.optimizer.param_groups[0]["lr"]

#             msg = "Loss(time/N, lr={:.3e}) - Epoch {:2d}:".format(cur_lr, self.cur_epoch)
#             self.logger.info(msg)
#             print("\n" + msg)

#             loss, sep_loss = self.train(
#                 train_loader,
#                 self.cur_epoch >= self.start_joint,
#                 epoch=self.cur_epoch,
#             )

#             self.logger.info(f"train epoch:{self.cur_epoch}, loss: {loss}, SepLoss:{sep_loss}")
#             print(f"train epoch:{self.cur_epoch}, loss: {loss:.6f}, SepLoss:{sep_loss:.6f}")

#             dev_res = self.eval_fn(dev_loader, mode="dev")

#             if dev_res is None:
#                 print("Warning: dev_res is None")
#                 break

#             self.scheduler.step(dev_res["f1"])

#             print(
#                 f"[Epoch {self.cur_epoch}] DEV => "
#                 f"P: {dev_res['precision']:.4f}, "
#                 f"R: {dev_res['recall']:.4f}, "
#                 f"F1: {dev_res['f1']:.4f}, "
#                 f"EER(O/S/E): {dev_res['eer_original']:.4f} / "
#                 f"{dev_res['eer_speech']:.4f} / {dev_res['eer_env']:.4f}"
#             )

#             if dev_res["f1"] < best_dev_f1:
#                 no_impr += 1
#                 self.logger.info("| no impr, best = {:.4f}".format(best_dev_f1))
#                 print("| no impr, best = {:.4f}".format(best_dev_f1))
#             else:
#                 best_dev_f1 = dev_res["f1"]
#                 no_impr = 0
#                 self.save_checkpoint(best=True)
#                 self.logger.info(f"New best model saved at epoch {self.cur_epoch}, best dev F1 = {best_dev_f1:.4f}")
#                 print(f"New best model saved at epoch {self.cur_epoch}, best dev F1 = {best_dev_f1:.4f}")

#             self.save_checkpoint(best=False)

#             if no_impr == self.no_impr:
#                 msg = "Stop training cause no impr for {:d} epochs".format(no_impr)
#                 self.logger.info(msg)
#                 print(msg)
#                 break

#         self.logger.info("Training for {:d}/{:d} epoches done!".format(self.cur_epoch, num_epochs))
#         print("Training for {:d}/{:d} epoches done!".format(self.cur_epoch, num_epochs))

#         eval_res = self.eval_fn(eval_loader, mode="eval")
#         if eval_res is not None:
#             print(
#                 f"[FINAL EVAL] "
#                 f"P: {eval_res['precision']:.4f}, "
#                 f"R: {eval_res['recall']:.4f}, "
#                 f"F1: {eval_res['f1']:.4f}, "
#                 f"EER(O/S/E): {eval_res['eer_original']:.4f} / "
#                 f"{eval_res['eer_speech']:.4f} / {eval_res['eer_env']:.4f}"
#             )


# class Trainer_All(Trainer):
#     def __init__(self, *args, **kwargs):
#         super(Trainer_All, self).__init__(*args, **kwargs)
#         self.criterion = nn.MSELoss()

#     def compute_loss(self, egs, jointed=False):
#         if len(self.gpuid) <= 1:
#             res = self.nnet(egs)
#         else:
#             res = th.nn.parallel.data_parallel(self.nnet, egs, device_ids=self.gpuid)

#         (
#             speech_, env_,
#             res_speech_aux, res_env_aux,
#             res_speech_final, res_env_final,
#             res_original,
#             h_original, h_speech_aux, h_env_aux, h_speech_final, h_env_final
#         ) = res

#         label_speech = egs["label"].T[0]
#         label_env = egs["label"].T[1]
#         label_original = egs["label"].T[2]

#         # original branch remains weighted CE
#         weights = th.tensor([0.2, 0.8], device=res_original.device, dtype=th.float32)
#         L_cls_original = F.cross_entropy(res_original, label_original.long(), weight=weights)

#         # only mixture samples have meaningful speech/env component labels
#         mask = (label_original == 0)
#         mask_count = mask.sum().item()

#         # separation losses
#         speech_est = speech_.squeeze(1) if speech_.dim() == 3 else speech_
#         env_est = env_.squeeze(1) if env_.dim() == 3 else env_
#         speech_ref = egs["ref"][0].squeeze(1) if egs["ref"][0].dim() == 3 else egs["ref"][0]
#         env_ref = egs["ref"][1].squeeze(1) if egs["ref"][1].dim() == 3 else egs["ref"][1]

#         mse = self.criterion(speech_est, speech_ref) + self.criterion(env_est, env_ref)
#         mrstft = mrstft_loss(speech_est, speech_ref) + mrstft_loss(env_est, env_ref)
#         sisdr = si_sdr_loss(speech_est, speech_ref) + si_sdr_loss(env_est, env_ref)

#         lam_mse, lam_stft, lam_sisdr = self.sep_weights(self.cur_epoch)
#         L_sep = lam_mse * mse + lam_stft * mrstft + lam_sisdr * sisdr

#         if jointed:
#             L_cls_speech_aux = res_original.new_tensor(0.0)
#             L_cls_env_aux = res_original.new_tensor(0.0)
#             L_cls_speech_final = res_original.new_tensor(0.0)
#             L_cls_env_final = res_original.new_tensor(0.0)
#             L_cons = res_original.new_tensor(0.0)

#             if mask_count > 0:
#                 # auxiliary losses
#                 L_cls_speech_aux = focal_loss_logits(
#                     res_speech_aux[mask], label_speech[mask], gamma=2.0, alpha=0.25
#                 )
#                 L_cls_env_aux = focal_loss_logits(
#                     res_env_aux[mask], label_env[mask], gamma=2.0, alpha=0.25
#                 )

#                 # final losses
#                 L_cls_speech_final = focal_loss_logits(
#                     res_speech_final[mask], label_speech[mask], gamma=2.0, alpha=0.25
#                 )
#                 L_cls_env_final = focal_loss_logits(
#                     res_env_final[mask], label_env[mask], gamma=2.0, alpha=0.25
#                 )

#                 # consistency: auxiliary follows final
#                 log_p_speech_aux = F.log_softmax(res_speech_aux[mask], dim=-1)
#                 p_speech_final = F.softmax(res_speech_final.detach()[mask], dim=-1)
#                 L_cons_speech = F.kl_div(log_p_speech_aux, p_speech_final, reduction="batchmean")

#                 log_p_env_aux = F.log_softmax(res_env_aux[mask], dim=-1)
#                 p_env_final = F.softmax(res_env_final.detach()[mask], dim=-1)
#                 L_cons_env = F.kl_div(log_p_env_aux, p_env_final, reduction="batchmean")

#                 L_cons = L_cons_speech + L_cons_env

#             total_loss = (
#                 L_cls_original
#                 + L_sep
#                 + L_cls_speech_aux + L_cls_env_aux
#                 + L_cls_speech_final + L_cls_env_final
#                 + 0.5 * L_cons
#             )
#             return total_loss, L_sep.detach()

#         else:
#             L_cls_speech = res_original.new_tensor(0.0)
#             L_cls_env = res_original.new_tensor(0.0)

#             if mask_count > 0:
#                 L_cls_speech = focal_loss_logits(
#                     res_speech_final[mask], label_speech[mask], gamma=2.0, alpha=0.25
#                 )
#                 L_cls_env = focal_loss_logits(
#                     res_env_final[mask], label_env[mask], gamma=2.0, alpha=0.25
#                 )

#             total_loss = L_cls_original + L_sep + L_cls_speech + L_cls_env
#             return total_loss, L_sep.detach()

import time
import numpy as np
import torch.optim as optim
import torch as th
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch
from conf import work_root
from libs.eval_metrics import compute_eers
from libs.utils import get_logger
import torch.nn as nn
import os
from tqdm import tqdm
from sklearn.metrics import recall_score, f1_score, precision_score


def load_obj(obj, device):
    """
    Offload tensor object in obj to cuda device
    """

    def cuda(obj):
        return obj.to(device) if isinstance(obj, th.Tensor) else obj

    if isinstance(obj, dict):
        return {key: load_obj(obj[key], device) for key in obj}
    elif isinstance(obj, list):
        return [load_obj(val, device) for val in obj]
    else:
        return cuda(obj)


class SimpleTimer(object):
    """
    A simple timer
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.start = time.time()

    def elapsed(self):
        return (time.time() - self.start) / 60


class Trainer(object):
    def __init__(
        self,
        nnet,
        checkpoint="checkpoint",
        gpuid=0,
        optimizer_kwargs=None,
        min_lr=0,
        patience=0,
        factor=0.5,
        resume=None,
        eval=None,
        test=None,
        no_impr=5,
        start_joint=3,
    ):
        if not th.cuda.is_available():
            raise RuntimeError("CUDA device unavailable...exist")
        if not isinstance(gpuid, tuple):
            gpuid = (gpuid,)

        self.device = f"cuda:{gpuid[0]}"
        self.eval = eval
        self.test = test
        self.optimizer_kwargs = optimizer_kwargs
        self.gpuid = gpuid
        if checkpoint and not os.path.exists(checkpoint):
            os.makedirs(checkpoint)
        self.checkpoint = checkpoint
        self.logger = get_logger(os.path.join(checkpoint, "trainer.log"), file=True)

        self.cur_epoch = 0  # zero based
        self.no_impr = no_impr
        self.start_joint = start_joint
        if resume:
            if not os.path.exists(resume):
                raise FileNotFoundError(f"Could not find resume checkpoint: {resume}")

            self.logger.info(f"Loading checkpoint from {resume}")
            cpt = th.load(resume, map_location="cpu")
            self.cur_epoch = cpt["epoch"] + 1
            self.logger.info(f"Resume training from epoch {self.cur_epoch}")

            nnet.load_state_dict(cpt["model_state_dict"])
            self.nnet = nnet.to(self.device)

            # ===== optimizer =====
            self.optimizer = self.make_optimizer(self.nnet)
            if "optim_state_dict" in cpt:
                self.optimizer.load_state_dict(cpt["optim_state_dict"])
                self.logger.info("Optimizer state resumed.")
            else:
                self.logger.warning("No optimizer state found in checkpoint.")

        else:
            self.nnet = nnet.to(self.device)
            self.optimizer = self.make_optimizer(self.nnet)

        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode="max", factor=factor, patience=patience, min_lr=min_lr
        )
        self.num_params = (
            sum([param.nelement() for param in nnet.parameters()]) / 10.0**6
        )

        # logging
        self.logger.info("Model summary:\n{}".format(nnet))
        self.logger.info(
            "Loading model to GPUs:{}, #param: {:.2f}M".format(gpuid, self.num_params)
        )

        self.use_amp = True
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def make_optimizer(self, model):
        seen = set()

        def uniq(params):
            out = []
            for p in params:
                if not p.requires_grad:
                    continue
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                out.append(p)
            return out

        optimizer = optim.AdamW(
            [
                # ✅ 先把共享 encoder 加进去一次（从 model.feature_extractor 拿）
                # {
                #     "params": uniq(model.feature_extractor.parameters()),
                #     "lr": self.optimizer_kwargs["lr_anti"],
                # },
                # ✅ 再加三套 AASIST 的“剩余参数”，重复的会被 uniq 自动剔除
                {
                    "params": uniq(model.parameters()),
                    "lr": self.optimizer_kwargs["lr_anti"],
                }
            ]
        )
        return optimizer

    def save_checkpoint(self, best=True):
        cpt = {
            "epoch": self.cur_epoch,
            "model_state_dict": self.nnet.state_dict(),
            "optim_state_dict": self.optimizer.state_dict(),
        }
        th.save(
            cpt,
            os.path.join(
                self.checkpoint,
                "{0}.pt.tar".format(
                    "best_epoch" + str(self.cur_epoch) if best else "last"
                ),
            ),
        )

    def compute_loss(self, egs, jointed=False):
        raise NotImplementedError

    def only_eval(self, model_path, eval_loader):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Eval mode: model {model_path} not found")
        cpt = th.load(model_path, map_location="cpu")
        self.nnet.load_state_dict(cpt["model_state_dict"])
        self.logger.info(f"Loaded model from {model_path}, epoch {cpt['epoch']}")
        self.nnet.to(self.device)
        self.eval_fn(eval_loader, mode="eval")


    def train(self, data_loader, jointed, epoch):
        self.logger.info("Set train mode...")
        self.nnet.train()

        i = 0
        all_MSE = 0
        all_loss = 0

        for egs in tqdm(data_loader, desc=f"Train: {epoch}"):
            # load to gpu
            egs = load_obj(egs, self.device)

            self.optimizer.zero_grad()
            # loss = self.compute_loss(egs, jointed)
            loss = self.compute_loss(egs, jointed)

            loss.backward()

            self.optimizer.step()
            # all_MSE = all_MSE + MSE
            # all_loss = all_loss + loss
            all_loss += float(loss.detach().cpu().item())

            i = i + 1
            # if i > 200:
            #     break
        avg_loss = all_loss / i
        # return avg_loss

        return avg_loss

    def eval_fn(self, data_loader, mode):
        self.logger.info(f"Set {mode} mode...")
        self.nnet.eval()

        label_map = {
            # (speech score, env score, original score)
            (-1, -1, -1): -1,
            (0, 0, 1): 0,
            (0, 1, 1): 0,
            (1, 0, 1): 0,
            (1, 1, 1): 0,
            (1, 1, 0): 1,
            (0, 1, 0): 2,
            (1, 0, 0): 3,
            (0, 0, 0): 4,
        }

        all_labels, all_preds, file = [], [], []
        original_scores, speech_scores, env_scores, all_labels_list = [], [], [], []

        with th.no_grad():
            for egs in tqdm(data_loader, desc=f"{mode}:"):
                egs = load_obj(egs, self.device)

                labels = egs["label"].cpu().numpy().tolist()
                true_labels = [label_map[tuple(lbl)] for lbl in labels]

                if len(self.gpuid) <= 1:
                    res = self.nnet(egs)
                else:
                    res = th.nn.parallel.data_parallel(
                        self.nnet, egs, device_ids=self.gpuid
                    )
                res_speech_score, res_env_score, res_original_score, h_speech_, h_env_ = res

                speech_scores.append(res_speech_score.detach().cpu().numpy())
                env_scores.append(res_env_score.detach().cpu().numpy())
                original_scores.append(res_original_score.detach().cpu().numpy())
                all_labels_list.extend(labels)

                # res_original = res_original_score.argmax(dim=1).cpu().numpy()
                # res_speech_ = res_speech_score.argmax(dim=1).cpu().numpy()
                # res_env_ = res_env_score.argmax(dim=1).cpu().numpy()

                speech_prob = th.softmax(res_speech_score, dim=1)[:, 1].cpu().numpy()
                env_prob = th.softmax(res_env_score, dim=1)[:, 1].cpu().numpy()
                original_prob = th.softmax(res_original_score, dim=1)[:, 1].cpu().numpy()

                speech_thr = 0.50
                env_thr = 0.50
                original_thr = 0.50

                res_speech_ = (speech_prob >= speech_thr).astype(int)
                res_env_ = (env_prob >= env_thr).astype(int)
                res_original = (original_prob >= original_thr).astype(int)

                pred_labels = [
                    label_map[(int(s), int(e), int(o))]
                    for s, e, o in zip(res_speech_, res_env_, res_original)
                ]
                file.extend(egs["file"])
                all_labels.extend(true_labels)
                all_preds.extend(pred_labels)

        speech_scores = np.vstack(speech_scores)
        env_scores = np.vstack(env_scores)
        original_scores = np.vstack(original_scores)
        speech_scores = speech_scores[:, 1]
        env_scores = env_scores[:, 1]
        original_scores = original_scores[:, 1]

        if all_labels[0] == -1:
            self.logger.info("==========Evaluation==========")
            res_path = f"{work_root}submission/"
            os.makedirs(res_path, exist_ok=True)
            with open(f"{res_path}prediction.txt", "w", encoding="utf-8") as f:
                for fname, speech_score, env_score, original_score, pred in zip(
                    file, speech_scores, env_scores, original_scores, all_preds
                ):
                    fname_only = os.path.basename(fname)
                    f.write(
                        f"{fname_only}|{pred}|{original_score}|{speech_score}|{env_score}\n"
                    )
            import zipfile

            with zipfile.ZipFile(
                f"{res_path}prediction.txt.zip", "w", zipfile.ZIP_DEFLATED
            ) as zf:
                zf.write(f"{res_path}prediction.txt", arcname="prediction.txt")

            self.logger.info(
                f"{res_path}prediction.txt and prediction.txt.zip saved, please upload prediction.txt.zip to codabench for scoring!"
            )
            return

        eer_results = compute_eers(
            speech_scores, env_scores, original_scores, all_labels_list
        )
        self.logger.info(
            f"{mode} Results - original_eer: {eer_results['EER_original']:.4f}, speech_eer: {eer_results['EER_speech']:.4f}, env_eer: {eer_results['EER_env']:.4f}"
        )

        precision = precision_score(all_labels, all_preds, average="macro")
        recall = recall_score(all_labels, all_preds, average="macro")
        f1 = f1_score(all_labels, all_preds, average="macro")

        recall_per_class = recall_score(all_labels, all_preds, average=None)
        f1_per_class = f1_score(all_labels, all_preds, average=None)

        all_labels_arr = np.array(all_labels)
        all_preds_arr = np.array(all_preds)

        precision_per_class = []
        for cls in np.unique(all_labels_arr):
            pred_mask = all_preds_arr == cls
            if pred_mask.sum() == 0:
                precision_cls = 0.0
            else:
                precision_cls = (all_labels_arr[pred_mask] == cls).mean()
            precision_per_class.append(precision_cls)

        self.logger.info(
            f"{mode} Results - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}"
        )
        for i, (p, r, f) in enumerate(
            zip(precision_per_class, recall_per_class, f1_per_class)
        ):
            self.logger.info(
                f"Class {i}: Precision={p:.4f}, Recall={r:.4f}, F1={f:.4f}"
            )
        return precision, recall, f1

    def run(self, train_loader, dev_loader, eval_loader, test_loader, num_epochs=50):
        # check if save is OK
        if self.eval is not None:
            self.only_eval(self.eval, eval_loader)
            return
        if self.test is not None:
            self.only_eval(self.test, test_loader)
            return
        # no_impr_MSE = 0
        no_impr = 0
        # best_MSE = 10000000.
        best_dev_f1 = 0.0
        # make sure not inf
        self.scheduler.best = best_dev_f1
        while self.cur_epoch < num_epochs:
            self.cur_epoch += 1
            cur_lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(
                "Loss(time/N, lr={:.3e}) - Epoch {:2d}:".format(cur_lr, self.cur_epoch)
            )
            loss = self.train(train_loader,self.cur_epoch >= self.start_joint, epoch = self.cur_epoch)

            # loss = self.train(
            #     train_loader, self.cur_epoch >= self.start_joint, epoch=self.cur_epoch
            # )
            # self.logger.info(f"train epoch:{self.cur_epoch}, loss: {loss}")
            self.logger.info(f"train epoch:{self.cur_epoch}, loss: {loss}")

            dev_res = self.eval_fn(dev_loader, mode="dev")

            self.scheduler.step(dev_res[2])
            if dev_res[2] < best_dev_f1:
                no_impr += 1
                self.logger.info("| no impr, best = {:.4f}".format(best_dev_f1))
            else:
                best_dev_f1 = dev_res[2]
                no_impr = 0
            
            self.save_checkpoint(best=True)

            # save last checkpoint
            self.save_checkpoint(best=False)
            if no_impr == self.no_impr:
                self.logger.info(
                    "Stop training cause no impr for {:d} epochs".format(no_impr)
                )
                break
        self.logger.info(
            "Training for {:d}/{:d} epoches done!".format(self.cur_epoch, num_epochs)
        )

        self.eval_fn(eval_loader, mode="eval")

class Trainer_All(Trainer):
    def __init__(self, *args, **kwargs):
        super(Trainer_All, self).__init__(*args, **kwargs)

        self.criterion = nn.MSELoss()

    def compute_loss(self, egs, jointed=False):
        if len(self.gpuid) <= 1:
            res = self.nnet(egs)
        else:
            res = th.nn.parallel.data_parallel(self.nnet, egs, device_ids=self.gpuid)

        res_speech_, res_env_, res_original, h_speech_, h_env_ = res

        label_speech = egs['label'].T[0]
        label_env = egs['label'].T[1]
        label_original = egs['label'].T[2]

        mask = (label_original == 0)
        mask_count = mask.sum().item()

        L_cls_speech_ = torch.tensor(0.0, device=res_original.device)
        L_cls_env_ = torch.tensor(0.0, device=res_original.device)

        if mask_count > 0:
            L_cls_speech_ = F.cross_entropy(res_speech_[mask], label_speech[mask].long())
            L_cls_env_ = F.cross_entropy(res_env_[mask], label_env[mask].long())

        weights = th.tensor([0.5, 0.5], device=res_original.device, dtype=th.float32)
        L_cls_original = F.cross_entropy(res_original, label_original.long(), weight=weights)

        p_s = F.softmax(res_speech_, dim=1)[:, 1]
        p_e = F.softmax(res_env_, dim=1)[:, 1]

        mask_s1e0 = (label_speech == 1) & (label_env == 0) & mask
        mask_s0e1 = (label_speech == 0) & (label_env == 1) & mask

        L_rank = torch.tensor(0.0, device=res_original.device)

        if mask_s1e0.any():
            L_rank = L_rank + F.relu(0.2 - (p_s[mask_s1e0] - p_e[mask_s1e0])).mean()

        if mask_s0e1.any():
            L_rank = L_rank + F.relu(0.2 - (p_e[mask_s0e1] - p_s[mask_s0e1])).mean()

        loss = 0.2 * L_cls_original + L_cls_speech_ + L_cls_env_ + 0.5 * L_rank
        # loss = L_cls_original + L_cls_speech_ + L_cls_env_ + 0.5 * L_rank

        return loss
    # def compute_loss(self, egs, jointed=False):
    #     # spks x n x S
    #     if len(self.gpuid) <= 1:
    #         res = self.nnet(egs)
    #     else:
    #         res = th.nn.parallel.data_parallel(self.nnet, egs, device_ids=self.gpuid)
    #     # res = th.nn.parallel.data_parallel(self.nnet, egs, device_ids=self.gpuid)
    #     res_speech_, res_env_,  res_original, h_original, h_speech_, h_env_ = res

    #     label_speech = egs['label'].T[0]
    #     label_env = egs['label'].T[1]
    #     label_original = egs['label'].T[2]

    #     mask = (label_original == 0)
    #     mask_count = mask.sum().item()
        
    #     L_cls_speech_, L_cls_env_ = torch.zeros((),  requires_grad=True) , torch.zeros((),  requires_grad=True) 
        
    #     if mask_count > 0:
    #             # if mask_count > 0:
    #         L_cls_speech_ = F.cross_entropy(res_speech_[mask], label_speech[mask].long())
    #         L_cls_env_ = F.cross_entropy(res_env_[mask], label_env[mask].long())
        
    #     weights = th.tensor([0.5, 0.5], device=res_original.device, dtype=th.float32)
    #     L_cls_original = F.cross_entropy(res_original, label_original.long(), weight=weights)
    #         # L_ori = F.cross_entropy(res_original, label_original)
    #     loss = 0.2 * L_cls_original + L_cls_speech_ + 2 * L_cls_env_
        
    #     return loss
