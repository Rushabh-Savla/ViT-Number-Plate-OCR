"""
Pad-masked evaluation metrics for license plate recognition models.
"""

from keras import metrics, ops


def cat_acc_metric(max_plate_slots: int, vocabulary_size: int, pad_idx: int = 0):
    """
    Character-level accuracy computed exclusively over non-padding slots.
    """

    def char_acc(y_true, y_pred):
        y_true_res = ops.reshape(y_true, (-1, max_plate_slots, vocabulary_size))
        y_pred_res = ops.reshape(y_pred, (-1, max_plate_slots, vocabulary_size))

        true_labels = ops.argmax(y_true_res, axis=-1)
        pred_labels = ops.argmax(y_pred_res, axis=-1)

        mask = ops.cast(ops.not_equal(true_labels, pad_idx), dtype="float32")
        matches = ops.multiply(
            ops.cast(ops.equal(true_labels, pred_labels), dtype="float32"),
            mask,
        )

        return ops.sum(matches) / (ops.sum(mask) + 1e-7)

    return char_acc


def plate_acc_metric(max_plate_slots: int, vocabulary_size: int, pad_idx: int = 0):
    """
    Exact sequence match metric ignoring padding positions.
    """

    def acc(y_true, y_pred):
        y_true_res = ops.reshape(y_true, (-1, max_plate_slots, vocabulary_size))
        y_pred_res = ops.reshape(y_pred, (-1, max_plate_slots, vocabulary_size))

        true_labels = ops.argmax(y_true_res, axis=-1)
        pred_labels = ops.argmax(y_pred_res, axis=-1)

        mask = ops.not_equal(true_labels, pad_idx)
        matches = ops.equal(true_labels, pred_labels)

        # A slot is valid if matches ground truth OR if it is a padding position
        slot_correct = ops.logical_or(matches, ops.logical_not(mask))
        sequence_correct = ops.all(slot_correct, axis=-1)

        return ops.mean(ops.cast(sequence_correct, dtype="float32"))

    return acc


def top_3_k_metric(vocabulary_size: int):
    """
    Top-3 character classification accuracy across active positions.
    """

    def top3_acc(y_true, y_pred):
        y_true_flat = ops.reshape(y_true, (-1, vocabulary_size))
        y_pred_flat = ops.reshape(ops.cast(y_pred, "float32"), (-1, vocabulary_size))
        return ops.mean(metrics.top_k_categorical_accuracy(y_true_flat, y_pred_flat, k=3))

    return top3_acc


def plate_len_acc_metric(max_plate_slots: int, vocabulary_size: int, pad_idx: int = 0):
    """
    Sequence length prediction accuracy.
    """

    def len_acc(y_true, y_pred):
        y_true_res = ops.reshape(y_true, (-1, max_plate_slots, vocabulary_size))
        y_pred_res = ops.reshape(ops.cast(y_pred, "float32"), (-1, max_plate_slots, vocabulary_size))

        true_labels = ops.argmax(y_true_res, axis=-1)
        pred_labels = ops.argmax(y_pred_res, axis=-1)

        true_len = ops.sum(ops.cast(ops.not_equal(true_labels, pad_idx), "int32"), axis=-1)
        pred_len = ops.sum(ops.cast(ops.not_equal(pred_labels, pad_idx), "int32"), axis=-1)

        return ops.mean(ops.cast(ops.equal(true_len, pred_len), dtype="float32"))

    return len_acc