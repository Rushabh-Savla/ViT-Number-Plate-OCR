"""ViT OCR V1 - ANPR Test Evaluation (condensed version, same logic as original)."""

from pathlib import Path
from collections import defaultdict, Counter
import csv

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ANPRDataset
from vocab import Vocabulary
from collate import ocr_collate
from resize import ResizePad
from models.model import OCRModel

# ==================================================
# PATHS
# ==================================================
ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "data_config" / "test.csv"
MODEL_PATH = ROOT / "model_checkpoint" / "best_model_v1.pth"
RESULT_DIR = ROOT / "model_checkpoint" / "results_v1_test"
GRAPH_DIR = RESULT_DIR / "graphs"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_CSV = RESULT_DIR / "test_predictions.csv"
CHARACTER_CSV = RESULT_DIR / "character_metrics.csv"
CONFUSION_CSV = RESULT_DIR / "confusion_matrix.csv"
CONFUSION_PAIRS_CSV = RESULT_DIR / "confusion_pairs.csv"
SUMMARY_FILE = RESULT_DIR / "test_summary.txt"

# ==================================================
# CONFIG / MODEL ARCHITECTURE (must match training)
# ==================================================
IMAGE_SIZE = (64, 256)
BATCH_SIZE = 32
NUM_WORKERS = 16

EMBED_DIM = 384
DEPTH = 6
NUM_HEADS = 8
MLP_DIM = 768
TRANSFORMER_DROPOUT = 0.1
ATTENTION_DROPOUT = 0.1
DROP_PATH = 0.075
SEQUENCE_HIDDEN = 256
SEQUENCE_LAYERS = 2
SEQUENCE_DROPOUT = 0.2
HEAD_HIDDEN = 256
HEAD_DROPOUT = 0.1


def safe_divide(numerator, denominator):
    """Divide, returning 0.0 instead of raising on a zero denominator."""
    return 0.0 if denominator == 0 else numerator / denominator


def decode_prediction(logits, vocab):
    """Greedy CTC decode: collapse repeats, drop blanks (index 0).

    Returns decoded strings, per-sample mean confidence, and the full
    softmax probability vector kept at each decoded timestep (needed
    later to build real precision-recall curves instead of hard labels).
    """
    probabilities = torch.softmax(logits, dim=-1)
    max_probs, indices = probabilities.max(dim=-1)

    predictions, confidences, score_vectors = [], [], []

    for sample_indices, sample_probs, sample_vectors in zip(indices, max_probs, probabilities):
        characters, scores, vectors = [], [], []
        previous = None

        for index, probability, vector in zip(
            sample_indices.tolist(), sample_probs.tolist(), sample_vectors
        ):
            if index == 0:  # CTC blank
                previous = None
                continue

            if index != previous:  # new decoded character
                characters.append(vocab.idx2char[index])
                scores.append(probability)
                vectors.append(vector.detach().float().cpu().numpy())
            elif scores and probability > scores[-1]:
                # repeated timestep for same char: keep the stronger one
                scores[-1] = probability
                vectors[-1] = vector.detach().float().cpu().numpy()

            previous = index

        predictions.append("".join(characters))
        confidences.append(sum(scores) / len(scores) if scores else 0.0)
        score_vectors.append(vectors)

    return predictions, confidences, score_vectors


def decode_targets(labels, lengths, vocab):
    """Rebuild ground-truth strings from the flattened/padded label tensor."""
    targets, offset, labels = [], 0, labels.tolist()
    for length in lengths.tolist():
        sequence = labels[offset:offset + length]
        targets.append("".join(vocab.idx2char[i] for i in sequence))
        offset += length
    return targets


def edit_operations(reference, prediction):
    """Standard Levenshtein DP, returning distance, error counts, and the
    full aligned (ref_char, pred_char, op, pred_index) trace.

    pred_index lets callers map aligned characters back to the decoded
    probability vector produced for that timestep.
    """
    rows, cols = len(reference) + 1, len(prediction) + 1
    distance = [[0] * cols for _ in range(rows)]
    operation = [[None] * cols for _ in range(rows)]

    for i in range(1, rows):
        distance[i][0], operation[i][0] = i, "D"
    for j in range(1, cols):
        distance[0][j], operation[0][j] = j, "I"

    for i in range(1, rows):
        for j in range(1, cols):
            if reference[i - 1] == prediction[j - 1]:
                distance[i][j], operation[i][j] = distance[i - 1][j - 1], "M"
            else:
                substitution = distance[i - 1][j - 1] + 1
                deletion = distance[i - 1][j] + 1
                insertion = distance[i][j - 1] + 1
                best = min(substitution, deletion, insertion)
                distance[i][j] = best
                operation[i][j] = "S" if best == substitution else ("D" if best == deletion else "I")

    # Backtrack through the operation matrix to build the alignment.
    i, j = len(reference), len(prediction)
    substitutions = deletions = insertions = 0
    aligned = []

    while i > 0 or j > 0:
        op = operation[i][j] if i > 0 and j > 0 else ("D" if i > 0 else "I")

        if op == "M":
            aligned.append((reference[i - 1], prediction[j - 1], "M", j - 1))
            i, j = i - 1, j - 1
        elif op == "S":
            substitutions += 1
            aligned.append((reference[i - 1], prediction[j - 1], "S", j - 1))
            i, j = i - 1, j - 1
        elif op == "D":
            deletions += 1
            aligned.append((reference[i - 1], None, "D", None))
            i -= 1
        else:  # "I"
            insertions += 1
            aligned.append((None, prediction[j - 1], "I", j - 1))
            j -= 1

    aligned.reverse()
    return distance[len(reference)][len(prediction)], substitutions, deletions, insertions, aligned


def precision_recall_curve_manual(targets, scores):
    """One-vs-rest PR curve + Average Precision (precision-envelope method)."""
    targets = np.asarray(targets, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(targets.sum())

    if positives == 0 or len(targets) == 0:
        return np.array([]), np.array([]), 0.0

    order = np.argsort(-scores)
    targets = targets[order]

    tp = np.cumsum(targets)
    fp = np.cumsum(1 - targets)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives

    precision = np.concatenate(([1.0], precision))
    recall = np.concatenate(([0.0], recall))

    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.sum(np.diff(recall) * envelope[1:]))

    return precision, recall, ap


def _bar_chart(x_labels, values, ylabel, title, out_path, hline=None, hline_label=None,
               annotate=False, figsize=(16, 7), ylim=(0, 1.05)):
    """Shared helper for the many near-identical single-series bar charts below."""
    plt.figure(figsize=figsize)
    bars = plt.bar(x_labels, values)
    if hline is not None:
        plt.axhline(hline, linestyle="--", label=hline_label)
        plt.legend()
    if ylim:
        plt.ylim(*ylim)
    plt.xlabel("Character" if "Character" not in ylabel else "")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    if annotate:
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(value),
                      ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    # ==================================================
    # SETUP: file checks, device, vocab
    # ==================================================
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Test CSV not found: {TEST_CSV}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"\nV1 model checkpoint does not exist:\n{MODEL_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    print("=" * 70)
    print("ViT OCR V1 - ANPR TEST EVALUATION")
    print("=" * 70)
    print(f"Device              : {device}")
    if device.type == "cuda":
        print(f"GPU                 : {torch.cuda.get_device_name(0)}")

    vocab = Vocabulary()
    characters = list(vocab.characters[1:])
    char_to_matrix = {char: idx for idx, char in enumerate(characters)}
    gap_index = len(characters)
    matrix_labels = characters + ["<GAP>"]

    print(f"Vocabulary Size     : {vocab.size}")
    print("CTC Blank Index     : 0")

    # ==================================================
    # DATA
    # ==================================================
    transform = ResizePad(height=IMAGE_SIZE[0], width=IMAGE_SIZE[1])
    dataset = ANPRDataset(csv_path=TEST_CSV, root=ROOT, vocab=vocab, transform=transform,
                          augment=None, max_ctc_length=64)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=ocr_collate,
                        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
                        persistent_workers=(NUM_WORKERS > 0))

    print(f"Test Images         : {len(dataset)}")
    print(f"Test Batches        : {len(loader)}")

    # ==================================================
    # MODEL + CHECKPOINT
    # ==================================================
    model = OCRModel(
        num_classes=vocab.size, image_size=IMAGE_SIZE, in_channels=3,
        embed_dim=EMBED_DIM, depth=DEPTH, num_heads=NUM_HEADS, mlp_dim=MLP_DIM,
        transformer_dropout=TRANSFORMER_DROPOUT, attention_dropout=ATTENTION_DROPOUT,
        drop_path=DROP_PATH, sequence_hidden=SEQUENCE_HIDDEN, sequence_layers=SEQUENCE_LAYERS,
        sequence_dropout=SEQUENCE_DROPOUT, head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT,
    ).to(device)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        version = checkpoint.get("version")
        if version is not None and str(version).lower() not in {"v1", "1"}:
            raise RuntimeError(f"Checkpoint version mismatch. Expected v1, found {version}.")
        state = checkpoint["model"]
        best_epoch = checkpoint.get("epoch", -1) + 1
        best_val_loss = checkpoint.get("val_loss", checkpoint.get("best_val_loss", None))
    else:
        state, best_epoch, best_val_loss = checkpoint, None, None

    model.load_state_dict(state)
    model.eval()

    print(f"Checkpoint          : {MODEL_PATH.name}")
    if best_epoch is not None:
        print(f"Best Epoch          : {best_epoch}")
    if best_val_loss is not None:
        print(f"Best Val Loss       : {best_val_loss:.4f}")

    # ==================================================
    # ACCUMULATORS
    # ==================================================
    total_samples = exact_matches = 0
    total_reference_chars = total_edit_distance = 0
    total_substitutions = total_deletions = total_insertions = 0
    total_confidence = 0.0

    predictions_output = []
    character_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "support": 0})

    # 37x37 (36 OCR chars + <GAP>): rows=actual, cols=predicted.
    # actual->GAP = deletion, GAP->predicted = insertion.
    confusion_matrix = np.zeros((len(matrix_labels), len(matrix_labels)), dtype=np.int64)
    confusion_pairs = Counter()

    # Per-character one-vs-rest PR data. Deletions have no decoded
    # probability vector, so they affect recall/F1/confusion but not PR.
    pr_targets = defaultdict(list)
    pr_scores = defaultdict(list)

    # ==================================================
    # INFERENCE LOOP
    # ==================================================
    with torch.inference_mode():
        for images, labels, target_lengths in tqdm(loader, desc="Testing"):
            images = images.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(images)

            predictions, confidences, probability_vectors = decode_prediction(logits, vocab)
            ground_truths = decode_targets(labels, target_lengths, vocab)

            for ground_truth, prediction, confidence, vectors in zip(
                ground_truths, predictions, confidences, probability_vectors
            ):
                total_samples += 1
                total_confidence += confidence
                correct = prediction == ground_truth
                exact_matches += int(correct)

                distance, substitutions, deletions, insertions, aligned = edit_operations(
                    ground_truth, prediction
                )
                total_reference_chars += len(ground_truth)
                total_edit_distance += distance
                total_substitutions += substitutions
                total_deletions += deletions
                total_insertions += insertions

                for char in ground_truth:
                    character_stats[char]["support"] += 1

                # Walk the alignment to update confusion matrix / char stats / PR data.
                for reference_char, predicted_char, operation, predicted_index in aligned:
                    if operation == "M":
                        character_stats[reference_char]["tp"] += 1
                        confusion_matrix[char_to_matrix[reference_char], char_to_matrix[predicted_char]] += 1

                    elif operation == "S":
                        character_stats[reference_char]["fn"] += 1
                        character_stats[predicted_char]["fp"] += 1
                        confusion_matrix[char_to_matrix[reference_char], char_to_matrix[predicted_char]] += 1
                        confusion_pairs[(reference_char, predicted_char)] += 1

                    elif operation == "D":
                        character_stats[reference_char]["fn"] += 1
                        confusion_matrix[char_to_matrix[reference_char], gap_index] += 1
                        confusion_pairs[(reference_char, "<GAP>")] += 1

                    elif operation == "I":
                        character_stats[predicted_char]["fp"] += 1
                        confusion_matrix[gap_index, char_to_matrix[predicted_char]] += 1
                        confusion_pairs[("<GAP>", predicted_char)] += 1

                    # Only alignment entries backed by a real decoded timestep
                    # contribute genuine model-score points to the PR curve.
                    if predicted_index is not None and predicted_index < len(vectors):
                        vector = vectors[predicted_index]
                        for char in characters:
                            pr_targets[char].append(int(reference_char == char))
                            pr_scores[char].append(float(vector[vocab.char2idx[char]]))

                predictions_output.append({
                    "Ground Truth": ground_truth, "Prediction": prediction,
                    "Confidence": round(confidence, 6), "Correct": int(correct),
                    "Edit Distance": distance, "Substitutions": substitutions,
                    "Deletions": deletions, "Insertions": insertions,
                })

    # ==================================================
    # GLOBAL METRICS
    # ==================================================
    exact_accuracy = safe_divide(exact_matches, total_samples)
    cer = safe_divide(total_edit_distance, total_reference_chars)
    character_accuracy = max(0.0, 1.0 - cer)
    mean_confidence = safe_divide(total_confidence, total_samples)

    total_tp = sum(s["tp"] for s in character_stats.values())
    total_fp = sum(s["fp"] for s in character_stats.values())
    total_fn = sum(s["fn"] for s in character_stats.values())
    micro_precision = safe_divide(total_tp, total_tp + total_fp)
    micro_recall = safe_divide(total_tp, total_tp + total_fn)
    micro_f1 = safe_divide(2 * micro_precision * micro_recall, micro_precision + micro_recall)

    # ==================================================
    # PER-CHARACTER METRICS
    # ==================================================
    character_rows = []
    precision_values, recall_values, f1_values = [], [], []

    for char in characters:
        stats = character_stats[char]
        tp, fp, fn, support = stats["tp"], stats["fp"], stats["fn"], stats["support"]
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)

        if support > 0:
            precision_values.append(precision)
            recall_values.append(recall)
            f1_values.append(f1)

        character_rows.append({
            "Character": char, "Precision": round(precision, 6), "Recall": round(recall, 6),
            "F1": round(f1, 6), "Support": support, "TP": tp, "FP": fp, "FN": fn,
        })

    macro_precision = safe_divide(sum(precision_values), len(precision_values))
    macro_recall = safe_divide(sum(recall_values), len(recall_values))
    macro_f1 = safe_divide(sum(f1_values), len(f1_values))

    # ==================================================
    # SAVE CSVs
    # ==================================================
    with open(PREDICTION_CSV, "w", newline="", encoding="utf-8") as f:
        fields = ["Ground Truth", "Prediction", "Confidence", "Correct",
                  "Edit Distance", "Substitutions", "Deletions", "Insertions"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions_output)

    with open(CHARACTER_CSV, "w", newline="", encoding="utf-8") as f:
        fields = ["Character", "Precision", "Recall", "F1", "Support", "TP", "FP", "FN"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(character_rows)

    with open(CONFUSION_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Actual / Predicted"] + matrix_labels)
        for label, row in zip(matrix_labels, confusion_matrix):
            writer.writerow([label] + row.tolist())

    with open(CONFUSION_PAIRS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Actual", "Predicted", "Count"])
        for (actual, predicted), count in confusion_pairs.most_common():
            writer.writerow([actual, predicted, count])

    # ==================================================
    # GRAPHS
    # ==================================================
    supported_rows = [r for r in character_rows if r["Support"] > 0]
    plot_chars = [r["Character"] for r in supported_rows]
    precisions = np.array([r["Precision"] for r in supported_rows], dtype=float)
    recalls = np.array([r["Recall"] for r in supported_rows], dtype=float)
    f1_scores = np.array([r["F1"] for r in supported_rows], dtype=float)
    supports = np.array([r["Support"] for r in supported_rows])
    x = np.arange(len(plot_chars))

    # 1-3: per-character precision / recall / F1 bar charts (with macro-average line)
    _bar_chart(plot_chars, precisions, "Precision", "V1 ANPR Per-Character Precision",
               GRAPH_DIR / "precision_per_character.png", macro_precision, f"Macro Precision {macro_precision:.3f}")
    _bar_chart(plot_chars, recalls, "Recall", "V1 ANPR Per-Character Recall",
               GRAPH_DIR / "recall_per_character.png", macro_recall, f"Macro Recall {macro_recall:.3f}")
    _bar_chart(plot_chars, f1_scores, "F1 Score", "V1 ANPR Per-Character F1 Score",
               GRAPH_DIR / "f1_per_character.png", macro_f1, f"Macro F1 {macro_f1:.3f}")

    # 4: combined grouped bar chart of precision/recall/F1
    width = 0.25
    plt.figure(figsize=(18, 8))
    plt.bar(x - width, precisions, width, label="Precision")
    plt.bar(x, recalls, width, label="Recall")
    plt.bar(x + width, f1_scores, width, label="F1")
    plt.xticks(x, plot_chars)
    plt.ylim(0, 1.05)
    plt.xlabel("Character")
    plt.ylabel("Score")
    plt.title("V1 ANPR Character Precision, Recall and F1")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "precision_recall_f1.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 5-6: raw + row-normalized confusion matrices (heatmaps)
    ticks = np.arange(len(matrix_labels))
    for matrix, vmax, name, title in [
        (confusion_matrix, None, "confusion_matrix.png", "V1 ANPR Character Confusion Matrix"),
    ]:
        plt.figure(figsize=(20, 18))
        plt.imshow(matrix, aspect="auto")
        plt.colorbar(label="Count")
        plt.xticks(ticks, matrix_labels, rotation=90, fontsize=7)
        plt.yticks(ticks, matrix_labels, fontsize=7)
        plt.xlabel("Predicted Character")
        plt.ylabel("Actual Character")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(GRAPH_DIR / name, dpi=300, bbox_inches="tight")
        plt.close()

    row_sums = confusion_matrix.sum(axis=1, keepdims=True)
    normalized_matrix = np.divide(confusion_matrix, row_sums,
                                   out=np.zeros_like(confusion_matrix, dtype=float),
                                   where=(row_sums != 0))
    plt.figure(figsize=(20, 18))
    plt.imshow(normalized_matrix, aspect="auto", vmin=0, vmax=1)
    plt.colorbar(label="Row-Normalized Rate")
    plt.xticks(ticks, matrix_labels, rotation=90, fontsize=7)
    plt.yticks(ticks, matrix_labels, fontsize=7)
    plt.xlabel("Predicted Character")
    plt.ylabel("Actual Character")
    plt.title("V1 ANPR Normalized Character Confusion Matrix")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "confusion_matrix_normalized.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 7: one-vs-rest PR curves per character + interpolated macro-average curve
    plt.figure(figsize=(12, 10))
    recall_grid = np.linspace(0, 1, 201)
    interpolated_curves, ap_values = [], []

    for char in plot_chars:
        precision_curve, recall_curve, ap = precision_recall_curve_manual(pr_targets[char], pr_scores[char])
        if len(precision_curve) == 0:
            continue
        ap_values.append(ap)
        plt.plot(recall_curve, precision_curve, alpha=0.22, linewidth=1)

        # np.interp needs ascending x values
        unique_recall, unique_indices = np.unique(recall_curve, return_index=True)
        unique_precision = precision_curve[unique_indices]
        interpolated = np.interp(recall_grid, unique_recall, unique_precision,
                                  left=1.0, right=unique_precision[-1])
        interpolated_curves.append(interpolated)

    if interpolated_curves:
        macro_pr_curve = np.mean(np.vstack(interpolated_curves), axis=0)
        macro_ap = safe_divide(sum(ap_values), len(ap_values))
        plt.plot(recall_grid, macro_pr_curve, linewidth=3, label=f"Macro PR (mAP={macro_ap:.3f})")
    else:
        macro_ap = 0.0

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.title("V1 ANPR Character Precision-Recall Curves")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "precision_recall_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 8: ground-truth character frequency
    _bar_chart(plot_chars, supports, "Ground-Truth Count", "V1 ANPR Test Character Distribution",
               GRAPH_DIR / "character_support.png")

    # 9: overall summary metrics bar chart (with % labels on bars)
    metric_names = ["Plate\nAccuracy", "Character\nAccuracy", "Micro\nPrecision", "Micro\nRecall",
                    "Micro\nF1", "Macro\nPrecision", "Macro\nRecall", "Macro\nF1"]
    metric_values = [exact_accuracy, character_accuracy, micro_precision, micro_recall,
                      micro_f1, macro_precision, macro_recall, macro_f1]

    plt.figure(figsize=(14, 7))
    bars = plt.bar(metric_names, metric_values)
    plt.ylim(0, 1.08)
    plt.ylabel("Score")
    plt.title("V1 ANPR Overall Test Metrics")
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value * 100:.2f}%",
                  ha="center", va="bottom", fontsize=8, rotation=45)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "overall_metrics.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 10: edit-operation breakdown (substitutions/deletions/insertions)
    _bar_chart(["Substitutions", "Deletions", "Insertions"],
               [total_substitutions, total_deletions, total_insertions],
               "Number of Errors", "V1 ANPR OCR Error Breakdown",
               GRAPH_DIR / "edit_operations.png", annotate=True, figsize=(8, 6), ylim=None)

    # 11: correct vs incorrect plate counts (with count + % labels)
    incorrect_matches = total_samples - exact_matches
    plate_values = [exact_matches, incorrect_matches]
    plt.figure(figsize=(7, 6))
    bars = plt.bar(["Correct", "Incorrect"], plate_values)
    plt.ylabel("Number of Plates")
    plt.title("V1 ANPR Exact Plate Recognition")
    for bar, value in zip(bars, plate_values):
        percentage = safe_divide(value, total_samples) * 100
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                  f"{value}\n({percentage:.2f}%)", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "plate_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 12: histogram of prediction confidence across all plates
    all_confidences = [row["Confidence"] for row in predictions_output]
    plt.figure(figsize=(9, 6))
    plt.hist(all_confidences, bins=20)
    plt.xlabel("Prediction Confidence")
    plt.ylabel("Number of Plates")
    plt.title("V1 ANPR Prediction Confidence Distribution")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "confidence_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 13: confidence boxplot split by correct vs incorrect predictions
    correct_confidences = [r["Confidence"] for r in predictions_output if r["Correct"] == 1]
    incorrect_confidences = [r["Confidence"] for r in predictions_output if r["Correct"] == 0]
    plt.figure(figsize=(8, 6))
    plt.boxplot([correct_confidences, incorrect_confidences], tick_labels=["Correct", "Incorrect"])
    plt.ylabel("Prediction Confidence")
    plt.title("V1 ANPR Confidence: Correct vs Incorrect")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "confidence_correct_vs_incorrect.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 14: distribution of per-plate edit distances
    edit_distances = [row["Edit Distance"] for row in predictions_output]
    unique_distances = sorted(set(edit_distances))
    distance_counts = [edit_distances.count(d) for d in unique_distances]
    _bar_chart([str(d) for d in unique_distances], distance_counts, "Number of Plates",
               "V1 ANPR Plate Edit-Distance Distribution",
               GRAPH_DIR / "edit_distance_distribution.png", annotate=True, figsize=(10, 6), ylim=None)

    # ==================================================
    # SUMMARY REPORT
    # ==================================================
    summary = f"""
ViT OCR V1 - ANPR TEST REPORT
======================================================================

MODEL
----------------------------------------------------------------------
Checkpoint              : {MODEL_PATH.name}
Best Epoch              : {best_epoch}
Best Validation Loss    : {best_val_loss}

DATASET
----------------------------------------------------------------------
Test Images             : {total_samples}
Reference Characters    : {total_reference_chars}

PLATE-LEVEL PERFORMANCE
----------------------------------------------------------------------
Exact Correct Plates    : {exact_matches}
Exact Plate Accuracy    : {exact_accuracy:.6f}
Exact Plate Accuracy %  : {exact_accuracy * 100:.2f}%

CHARACTER PERFORMANCE
----------------------------------------------------------------------
Character Accuracy      : {character_accuracy:.6f}
Character Accuracy %    : {character_accuracy * 100:.2f}%
Character Error Rate    : {cer:.6f}
CER %                   : {cer * 100:.2f}%

MICRO CHARACTER METRICS
----------------------------------------------------------------------
Precision               : {micro_precision:.6f}
Recall                  : {micro_recall:.6f}
F1                      : {micro_f1:.6f}

MACRO CHARACTER METRICS
----------------------------------------------------------------------
Precision               : {macro_precision:.6f}
Recall                  : {macro_recall:.6f}
F1                      : {macro_f1:.6f}

PRECISION-RECALL ANALYSIS
----------------------------------------------------------------------
Macro Average Precision : {macro_ap:.6f}

EDIT OPERATIONS
----------------------------------------------------------------------
Total Edit Distance     : {total_edit_distance}
Substitutions           : {total_substitutions}
Deletions               : {total_deletions}
Insertions              : {total_insertions}

CONFIDENCE
----------------------------------------------------------------------
Mean Confidence         : {mean_confidence:.6f}
Mean Confidence %       : {mean_confidence * 100:.2f}%

OUTPUT FILES
----------------------------------------------------------------------
Predictions             : {PREDICTION_CSV}
Character Metrics       : {CHARACTER_CSV}
Confusion Matrix        : {CONFUSION_CSV}
Confusion Pairs         : {CONFUSION_PAIRS_CSV}
Summary                 : {SUMMARY_FILE}
Graphs                  : {GRAPH_DIR}

======================================================================
"""

    SUMMARY_FILE.write_text(summary.strip() + "\n", encoding="utf-8")
    print("\n" + summary.strip())


if __name__ == "__main__":
    main()