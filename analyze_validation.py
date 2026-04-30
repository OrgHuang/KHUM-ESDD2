import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from tqdm import tqdm

from conf import batch_size as default_batch_size
from conf import checkpoint as default_checkpoint_dir
from conf import dev_data, eval_data, num_workers as default_num_workers, test_data
from libs.dataset import make_dataloader
from model.model import Model

TITLE_FONTSIZE = 21
AXIS_TITLE_FONTSIZE = 17
TICK_FONTSIZE = 15
LEGEND_FONTSIZE = 16
TSNE_TITLE_FONTSIZE = TITLE_FONTSIZE + 2
TSNE_AXIS_TITLE_FONTSIZE = AXIS_TITLE_FONTSIZE + 2
TSNE_TICK_FONTSIZE = TICK_FONTSIZE + 2
TSNE_LEGEND_FONTSIZE = LEGEND_FONTSIZE + 2
CM_COLORBAR_TITLE_FONTSIZE = 18
CM_COLORBAR_TICK_FONTSIZE = 16
CM_ANNOT_FONTSIZE = 17


TRIPLE_TO_CLASS_ID = {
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

CLASS_ID_TO_NAME = {
    0: "Original",
    1: "Bonafide_bonafide",
    2: "Spoof_bonafide",
    3: "Bonafide_spoof",
    4: "Spoof_spoof",
}

BINARY_LABEL_NAMES = {
    "speech": {0: "spoof", 1: "bonafide"},
    "env": {0: "spoof", 1: "bonafide"},
    "original": {0: "non_original", 1: "original"},
}

SPLIT_TO_CSV = {
    "dev": dev_data,
    "eval": eval_data,
    "test": test_data,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run validation-style analysis for a checkpoint and save confusion matrix + t-SNE plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(default_checkpoint_dir, "last.pt.tar"),
        help="Checkpoint path to analyze.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        choices=sorted(SPLIT_TO_CSV.keys()),
        help="Dataset split to analyze.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for plots and analysis artifacts.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=default_batch_size,
        help="Batch size for analysis.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_num_workers,
        help="DataLoader workers.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Torch device, e.g. cuda:0 or cpu.",
    )
    parser.add_argument(
        "--tsne-perplexity",
        type=float,
        default=30.0,
        help="Base t-SNE perplexity. Will be clipped to a valid range.",
    )
    parser.add_argument(
        "--tsne-max-samples",
        type=int,
        default=2000,
        help="Max samples used to draw t-SNE.",
    )
    parser.add_argument(
        "--tsne-feature",
        type=str,
        default="hidden",
        choices=["hidden", "logits"],
        help="Which representation to use for t-SNE.",
    )
    return parser.parse_args()


def resolve_output_dir(args):
    if args.output_dir:
        return Path(args.output_dir)

    ckpt_name = Path(args.checkpoint).stem.replace(".pt", "")
    return Path(args.checkpoint).resolve().parent / f"analysis_{args.split}_{ckpt_name}"


def split_display_name(split):
    if split == "dev":
        return "validation set"
    if split == "eval":
        return "evaluation set"
    if split == "test":
        return "test set"
    return split


def style_axis(ax, xlabel, ylabel, title):
    ax.set_title(title, fontsize=TITLE_FONTSIZE, pad=14)
    ax.set_xlabel(xlabel, fontsize=AXIS_TITLE_FONTSIZE, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=AXIS_TITLE_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)


def style_tsne_axis(ax, xlabel, ylabel, title):
    ax.set_title(title, fontsize=TSNE_TITLE_FONTSIZE, pad=14)
    ax.set_xlabel(xlabel, fontsize=TSNE_AXIS_TITLE_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=TSNE_AXIS_TITLE_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TSNE_TICK_FONTSIZE)


def build_loader(args):
    return make_dataloader(
        train=False,
        data_kwargs=SPLIT_TO_CSV[args.split],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


def load_checkpoint(model, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return checkpoint


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        elif isinstance(value, list):
            moved[key] = [
                item.to(device) if isinstance(item, torch.Tensor) else item
                for item in value
            ]
        else:
            moved[key] = value
    return moved


def decode_predictions(res_speech, res_env, res_original):
    speech_prob = torch.softmax(res_speech, dim=1)[:, 1].detach().cpu().numpy()
    env_prob = torch.softmax(res_env, dim=1)[:, 1].detach().cpu().numpy()
    original_prob = torch.softmax(res_original, dim=1)[:, 1].detach().cpu().numpy()

    speech_pred = (speech_prob >= 0.5).astype(int)
    env_pred = (env_prob >= 0.5).astype(int)
    original_pred = (original_prob >= 0.5).astype(int)

    class_pred = [
        TRIPLE_TO_CLASS_ID[(int(s), int(e), int(o))]
        for s, e, o in zip(speech_pred, env_pred, original_pred)
    ]
    return class_pred, speech_prob, env_prob, original_prob


def forward_with_analysis(model, batch):
    beats_feature = model.beats_extractor.extract_feat(batch["mix"])
    xlsr_feature = model.xlsr_extractor.extract_feat(batch["mix"])
    xlsr_768 = model.ll(xlsr_feature)

    beats_feature_fused = model.cross_beats_from_xlsr(beats_feature, xlsr_768)
    xlsr_feature_fused = model.cross_xlsr_from_beats(xlsr_768, beats_feature)

    h_speech, res_speech = model.aasist_speech(xlsr_feature_fused)
    h_env, res_env = model.aasist_env(beats_feature_fused)

    h_s = model.proj_s(xlsr_feature)
    h_e = model.proj_e(beats_feature)

    h_s_mean = h_s.mean(dim=1)
    h_s_max = h_s.max(dim=1).values
    h_s_std = h_s.std(dim=1)

    h_e_mean = h_e.mean(dim=1)
    h_e_max = h_e.max(dim=1).values
    h_e_std = h_e.std(dim=1)

    h_s_fu = torch.cat([h_s_mean, h_s_max, h_s_std], dim=-1)
    h_e_fu = torch.cat([h_e_mean, h_e_max, h_e_std], dim=-1)
    original_embedding = torch.cat([h_s_fu, h_e_fu], dim=-1)

    hs = model.match_head.proj_s(h_s_fu)
    he = model.match_head.proj_e(h_e_fu)
    fused_original = torch.cat([hs, he, torch.abs(hs - he), hs * he], dim=-1)
    original_hidden = model.match_head.mlp(fused_original)
    res_original = model.match_head(h_s_fu, h_e_fu)

    return {
        "res_speech": res_speech,
        "res_env": res_env,
        "res_original": res_original,
        "emb_speech": h_speech,
        "emb_env": h_env,
        "emb_original_hidden": original_hidden,
        "logits_speech": res_speech,
        "logits_env": res_env,
        "logits_original": res_original,
    }


def collect_outputs(model, loader, device):
    all_true = []
    all_pred = []
    all_files = []
    all_hidden_speech = []
    all_hidden_env = []
    all_hidden_original = []
    all_logits_speech = []
    all_logits_env = []
    all_logits_original = []
    all_rows = []
    all_true_speech = []
    all_pred_speech = []
    all_true_env = []
    all_pred_env = []
    all_true_original = []
    all_pred_original = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Analyzing"):
            batch = move_batch_to_device(batch, device)
            outputs = forward_with_analysis(model, batch)
            res_speech = outputs["res_speech"]
            res_env = outputs["res_env"]
            res_original = outputs["res_original"]

            labels = batch["label"].detach().cpu().numpy().tolist()
            true_classes = [TRIPLE_TO_CLASS_ID[tuple(label)] for label in labels]
            pred_classes, speech_prob, env_prob, original_prob = decode_predictions(
                res_speech, res_env, res_original
            )

            speech_pred_bin = (speech_prob >= 0.5).astype(int)
            env_pred_bin = (env_prob >= 0.5).astype(int)
            original_pred_bin = (original_prob >= 0.5).astype(int)

            labels_np = np.asarray(labels, dtype=np.int64)
            speech_true_bin = labels_np[:, 0]
            env_true_bin = labels_np[:, 1]
            original_true_bin = labels_np[:, 2]
            valid_component_mask = original_true_bin == 0

            all_true_original.extend(original_true_bin.tolist())
            all_pred_original.extend(original_pred_bin.tolist())

            if np.any(valid_component_mask):
                all_true_speech.extend(speech_true_bin[valid_component_mask].tolist())
                all_pred_speech.extend(speech_pred_bin[valid_component_mask].tolist())
                all_true_env.extend(env_true_bin[valid_component_mask].tolist())
                all_pred_env.extend(env_pred_bin[valid_component_mask].tolist())

            all_hidden_speech.append(outputs["emb_speech"].detach().cpu().numpy())
            all_hidden_env.append(outputs["emb_env"].detach().cpu().numpy())
            all_hidden_original.append(outputs["emb_original_hidden"].detach().cpu().numpy())
            all_logits_speech.append(outputs["logits_speech"].detach().cpu().numpy())
            all_logits_env.append(outputs["logits_env"].detach().cpu().numpy())
            all_logits_original.append(outputs["logits_original"].detach().cpu().numpy())

            all_true.extend(true_classes)
            all_pred.extend(pred_classes)
            all_files.extend(batch["file"])

            for row_idx, (file_path, true_cls, pred_cls, s_prob, e_prob, o_prob) in enumerate(zip(
                batch["file"],
                true_classes,
                pred_classes,
                speech_prob,
                env_prob,
                original_prob,
            )):
                all_rows.append(
                    {
                        "file": file_path,
                        "true_class_id": true_cls,
                        "true_class_name": CLASS_ID_TO_NAME.get(true_cls, "unknown"),
                        "pred_class_id": pred_cls,
                        "pred_class_name": CLASS_ID_TO_NAME.get(pred_cls, "unknown"),
                        "speech_prob": float(s_prob),
                        "env_prob": float(e_prob),
                        "original_prob": float(o_prob),
                        "speech_true": int(speech_true_bin[row_idx]),
                        "speech_pred": int(speech_pred_bin[row_idx]),
                        "env_true": int(env_true_bin[row_idx]),
                        "env_pred": int(env_pred_bin[row_idx]),
                        "original_true": int(original_true_bin[row_idx]),
                        "original_pred": int(original_pred_bin[row_idx]),
                        "is_component_sample": int(valid_component_mask[row_idx]),
                        "correct": int(true_cls == pred_cls),
                    }
                )

    return {
        "true": np.asarray(all_true, dtype=np.int64),
        "pred": np.asarray(all_pred, dtype=np.int64),
        "files": all_files,
        "hidden_speech": np.concatenate(all_hidden_speech, axis=0),
        "hidden_env": np.concatenate(all_hidden_env, axis=0),
        "hidden_original": np.concatenate(all_hidden_original, axis=0),
        "logits_speech": np.concatenate(all_logits_speech, axis=0),
        "logits_env": np.concatenate(all_logits_env, axis=0),
        "logits_original": np.concatenate(all_logits_original, axis=0),
        "true_speech": np.asarray(all_true_speech, dtype=np.int64),
        "pred_speech": np.asarray(all_pred_speech, dtype=np.int64),
        "true_env": np.asarray(all_true_env, dtype=np.int64),
        "pred_env": np.asarray(all_pred_env, dtype=np.int64),
        "true_original": np.asarray(all_true_original, dtype=np.int64),
        "pred_original": np.asarray(all_pred_original, dtype=np.int64),
        "component_mask": np.asarray([row["is_component_sample"] for row in all_rows], dtype=bool),
        "rows": all_rows,
    }


def compute_metrics(y_true, y_pred):
    labels = sorted(CLASS_ID_TO_NAME.keys())
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=[CLASS_ID_TO_NAME[i] for i in labels],
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "num_samples": int(len(y_true)),
        "classification_report": report,
    }
    return metrics


def save_predictions_csv(rows, output_path):
    if not rows:
        return

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion(y_true, y_pred, output_dir, split_name):
    labels = sorted(CLASS_ID_TO_NAME.keys())
    names = [CLASS_ID_TO_NAME[i] for i in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    plt.figure(figsize=(9, 7))
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        cbar_kws={},
        annot_kws={"size": CM_ANNOT_FONTSIZE},
    )
    ax.collections[0].colorbar.ax.tick_params(labelsize=CM_COLORBAR_TICK_FONTSIZE)
    style_axis(ax, "Predicted", "True", "Confusion Matrix")
    plt.xticks(rotation=30, ha="right", fontsize=TICK_FONTSIZE)
    plt.yticks(rotation=0, fontsize=TICK_FONTSIZE)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=220)
    plt.close()

    plt.figure(figsize=(9, 7))
    ax = sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Oranges",
        xticklabels=names,
        yticklabels=names,
        cbar_kws={"label": "Ratio"},
        annot_kws={"size": CM_ANNOT_FONTSIZE},
    )
    ax.collections[0].colorbar.ax.tick_params(labelsize=CM_COLORBAR_TICK_FONTSIZE)
    ax.collections[0].colorbar.set_label("Ratio", fontsize=CM_COLORBAR_TITLE_FONTSIZE)
    style_axis(ax, "Predicted", "True", f"Normalized Confusion Matrix for {split_name}")
    plt.xticks(rotation=30, ha="right", fontsize=TICK_FONTSIZE)
    plt.yticks(rotation=0, fontsize=TICK_FONTSIZE)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_normalized.png", dpi=220)
    plt.close()

    np.save(output_dir / "confusion_matrix.npy", cm)
    np.save(output_dir / "confusion_matrix_normalized.npy", cm_norm)


def plot_binary_confusion(y_true, y_pred, output_dir, head_name, split_name):
    if len(y_true) == 0:
        return

    label_names = BINARY_LABEL_NAMES[head_name]
    labels = [0, 1]
    names = [label_names[i] for i in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        cbar_kws={},
        annot_kws={"size": CM_ANNOT_FONTSIZE},
    )
    ax.collections[0].colorbar.ax.tick_params(labelsize=CM_COLORBAR_TICK_FONTSIZE)
    style_axis(ax, "Predicted", "True", f"{head_name.capitalize()} Confusion Matrix for {split_name}")
    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix_{head_name}.png", dpi=220)
    plt.close()

    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Oranges",
        xticklabels=names,
        yticklabels=names,
        cbar_kws={"label": "Ratio"},
        annot_kws={"size": CM_ANNOT_FONTSIZE},
    )
    ax.collections[0].colorbar.ax.tick_params(labelsize=CM_COLORBAR_TICK_FONTSIZE)
    ax.collections[0].colorbar.set_label("Ratio", fontsize=CM_COLORBAR_TITLE_FONTSIZE)
    style_axis(ax, "Predicted", "True", f"{head_name.capitalize()} Confusion Matrix for {split_name} (Normalized)")
    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix_{head_name}_normalized.png", dpi=220)
    plt.close()

    np.save(output_dir / f"confusion_matrix_{head_name}.npy", cm)
    np.save(output_dir / f"confusion_matrix_{head_name}_normalized.npy", cm_norm)


def choose_tsne_subset(embeddings, y_true, y_pred, files, max_samples):
    n = len(embeddings)
    if n <= max_samples:
        return embeddings, y_true, y_pred, files

    rng = np.random.default_rng(0)
    indices = np.sort(rng.choice(n, size=max_samples, replace=False))
    file_subset = [files[i] for i in indices]
    return embeddings[indices], y_true[indices], y_pred[indices], file_subset


def plot_tsne(embeddings, y_true, y_pred, output_dir, perplexity, plot_prefix, label_names, split_name):
    n = len(embeddings)
    if n < 3:
        return None

    clipped_perplexity = max(2.0, min(perplexity, float(n - 1) / 3.0))
    n_components = min(50, embeddings.shape[1], n)
    reduced = PCA(n_components=n_components, random_state=0).fit_transform(embeddings)

    tsne = TSNE(
        n_components=2,
        perplexity=clipped_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=0,
    )
    tsne_xy = tsne.fit_transform(reduced)

    plt.figure(figsize=(10, 8))
    palette = sns.color_palette("tab10", n_colors=len(label_names))
    for color_idx, class_id in enumerate(sorted(label_names.keys())):
        mask = y_true == class_id
        if not np.any(mask):
            continue
        plt.scatter(
            tsne_xy[mask, 0],
            tsne_xy[mask, 1],
            s=18,
            alpha=0.75,
            color=palette[color_idx],
            label=label_names[class_id],
        )
    ax = plt.gca()
    style_tsne_axis(ax, "t-SNE 1", "t-SNE 2", "t-SNE visualization for validation set")
    plt.legend(loc="best", fontsize=TSNE_LEGEND_FONTSIZE)
    plt.tight_layout()
    plt.savefig(output_dir / f"tsne_{plot_prefix}_true_labels.png", dpi=220)
    plt.close()

    plt.figure(figsize=(10, 8))
    correct_mask = y_true == y_pred
    plt.scatter(tsne_xy[correct_mask, 0], tsne_xy[correct_mask, 1], s=18, alpha=0.65, label="correct")
    plt.scatter(tsne_xy[~correct_mask, 0], tsne_xy[~correct_mask, 1], s=24, alpha=0.85, label="incorrect")
    ax = plt.gca()
    style_tsne_axis(ax, "t-SNE 1", "t-SNE 2", "t-SNE visualization for validation set")
    plt.legend(loc="best", fontsize=TSNE_LEGEND_FONTSIZE)
    plt.tight_layout()
    plt.savefig(output_dir / f"tsne_{plot_prefix}_correct_vs_incorrect.png", dpi=220)
    plt.close()

    np.save(output_dir / f"tsne_{plot_prefix}_coordinates.npy", tsne_xy)
    return clipped_perplexity


def compute_binary_metrics(y_true, y_pred, head_name):
    if len(y_true) == 0:
        return {
            "precision_macro": None,
            "recall_macro": None,
            "f1_macro": None,
            "num_samples": 0,
            "classification_report": {},
        }

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[BINARY_LABEL_NAMES[head_name][0], BINARY_LABEL_NAMES[head_name][1]],
        output_dict=True,
        zero_division=0,
    )
    return {
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "num_samples": int(len(y_true)),
        "classification_report": report,
    }


def select_tsne_features(outputs, feature_type):
    if feature_type == "logits":
        return {
            "speech": outputs["logits_speech"],
            "env": outputs["logits_env"],
            "original": outputs["logits_original"],
            "overall": np.concatenate(
                [
                    outputs["logits_speech"],
                    outputs["logits_env"],
                    outputs["logits_original"],
                ],
                axis=1,
            ),
        }

    return {
        "speech": outputs["hidden_speech"],
        "env": outputs["hidden_env"],
        "original": outputs["hidden_original"],
        "overall": np.concatenate(
            [
                outputs["hidden_speech"],
                outputs["hidden_env"],
                outputs["hidden_original"],
            ],
            axis=1,
        ),
    }


def main():
    args = parse_args()
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_name = split_display_name(args.split)

    loader = build_loader(args)
    model = Model(device=args.device)
    checkpoint = load_checkpoint(model, args.checkpoint, args.device)

    outputs = collect_outputs(model, loader, args.device)
    y_true = outputs["true"]
    y_pred = outputs["pred"]

    if np.any(y_true < 0):
        raise RuntimeError(
            f"Split '{args.split}' contains unlabeled samples, so confusion matrix and t-SNE by class are not available."
        )

    metrics = compute_metrics(y_true, y_pred)
    plot_confusion(y_true, y_pred, output_dir, split_name)
    plot_binary_confusion(outputs["true_original"], outputs["pred_original"], output_dir, "original", split_name)
    plot_binary_confusion(outputs["true_speech"], outputs["pred_speech"], output_dir, "speech", split_name)
    plot_binary_confusion(outputs["true_env"], outputs["pred_env"], output_dir, "env", split_name)

    tsne_features = select_tsne_features(outputs, args.tsne_feature)

    component_files = [
        file_path for file_path, is_component in zip(outputs["files"], outputs["component_mask"]) if is_component
    ]
    component_emb_speech = tsne_features["speech"][outputs["component_mask"]]
    component_emb_env = tsne_features["env"][outputs["component_mask"]]

    speech_subset = choose_tsne_subset(
        component_emb_speech,
        outputs["true_speech"],
        outputs["pred_speech"],
        component_files,
        args.tsne_max_samples,
    )
    env_subset = choose_tsne_subset(
        component_emb_env,
        outputs["true_env"],
        outputs["pred_env"],
        component_files,
        args.tsne_max_samples,
    )
    original_subset = choose_tsne_subset(
        tsne_features["original"],
        outputs["true_original"],
        outputs["pred_original"],
        outputs["files"],
        args.tsne_max_samples,
    )
    overall_subset = choose_tsne_subset(
        tsne_features["overall"],
        y_true,
        y_pred,
        outputs["files"],
        args.tsne_max_samples,
    )

    speech_perplexity = plot_tsne(
        speech_subset[0], speech_subset[1], speech_subset[2], output_dir, args.tsne_perplexity, f"speech_{args.tsne_feature}", BINARY_LABEL_NAMES["speech"], split_name
    )
    env_perplexity = plot_tsne(
        env_subset[0], env_subset[1], env_subset[2], output_dir, args.tsne_perplexity, f"env_{args.tsne_feature}", BINARY_LABEL_NAMES["env"], split_name
    )
    original_perplexity = plot_tsne(
        original_subset[0], original_subset[1], original_subset[2], output_dir, args.tsne_perplexity, f"original_{args.tsne_feature}", BINARY_LABEL_NAMES["original"], split_name
    )
    overall_perplexity = plot_tsne(
        overall_subset[0], overall_subset[1], overall_subset[2], output_dir, args.tsne_perplexity, f"overall_5class_{args.tsne_feature}", CLASS_ID_TO_NAME, split_name
    )

    save_predictions_csv(outputs["rows"], output_dir / "predictions.csv")
    np.save(output_dir / "hidden_speech.npy", outputs["hidden_speech"])
    np.save(output_dir / "hidden_env.npy", outputs["hidden_env"])
    np.save(output_dir / "hidden_original.npy", outputs["hidden_original"])
    np.save(output_dir / "hidden_overall.npy", np.concatenate(
        [outputs["hidden_speech"], outputs["hidden_env"], outputs["hidden_original"]],
        axis=1,
    ))
    np.save(output_dir / "logits_speech.npy", outputs["logits_speech"])
    np.save(output_dir / "logits_env.npy", outputs["logits_env"])
    np.save(output_dir / "logits_original.npy", outputs["logits_original"])
    np.save(output_dir / "logits_overall.npy", np.concatenate(
        [outputs["logits_speech"], outputs["logits_env"], outputs["logits_original"]],
        axis=1,
    ))
    np.save(output_dir / "y_true.npy", y_true)
    np.save(output_dir / "y_pred.npy", y_pred)

    summary = {
        "split": args.split,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "output_dir": str(output_dir.resolve()),
        "tsne_feature": args.tsne_feature,
        "overall": metrics,
        "speech_head": {
            **compute_binary_metrics(outputs["true_speech"], outputs["pred_speech"], "speech"),
            "tsne_num_samples": int(len(speech_subset[0])),
            "tsne_perplexity_used": speech_perplexity,
        },
        "env_head": {
            **compute_binary_metrics(outputs["true_env"], outputs["pred_env"], "env"),
            "tsne_num_samples": int(len(env_subset[0])),
            "tsne_perplexity_used": env_perplexity,
        },
        "original_head": {
            **compute_binary_metrics(outputs["true_original"], outputs["pred_original"], "original"),
            "tsne_num_samples": int(len(original_subset[0])),
            "tsne_perplexity_used": original_perplexity,
        },
        "overall_5class_tsne": {
            "tsne_num_samples": int(len(overall_subset[0])),
            "tsne_perplexity_used": overall_perplexity,
        },
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
