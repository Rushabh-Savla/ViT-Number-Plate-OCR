"""
Masked loss functions for license plate recognition models.
Guarantees numerical stability and prevents padding gradient contamination.
"""

from keras import losses, ops


def masked_cce_loss(
    vocabulary_size: int,
    pad_idx: int = 0,
    label_smoothing: float = 0.005,
):
    """
    Categorical Cross-Entropy with explicit padding masking.
    Label smoothing is applied exclusively to non-padding sequence positions.
    """

    def cce(y_true, y_pred):
        # Reshape to 2D matrices: (Batch * Slots, Vocab)
        y_true_flat = ops.reshape(y_true, (-1, vocabulary_size))
        y_pred_flat = ops.reshape(y_pred, (-1, vocabulary_size))

        # Extract ground truth token indices and generate validity mask
        true_labels = ops.argmax(y_true_flat, axis=-1)
        mask = ops.cast(ops.not_equal(true_labels, pad_idx), dtype="float32")

        # Compute unmasked cross-entropy with label smoothing
        unmasked_loss = losses.categorical_crossentropy(
            y_true_flat,
            y_pred_flat,
            from_logits=False,
            label_smoothing=label_smoothing,
        )

        # Apply padding mask and normalize over valid tokens
        masked_loss = ops.multiply(unmasked_loss, ops.cast(mask, dtype=unmasked_loss.dtype))
        return ops.sum(masked_loss) / (ops.sum(mask) + 1e-7)

    return cce


def masked_focal_cce_loss(
    vocabulary_size: int,
    pad_idx: int = 0,
    alpha: float = 0.25,
    gamma: float = 2.0,
    label_smoothing: float = 0.005,
):
    """
    Categorical Focal Cross-Entropy with explicit padding masking.
    """

    def focal_cce(y_true, y_pred):
        y_true_flat = ops.reshape(y_true, (-1, vocabulary_size))
        y_pred_flat = ops.reshape(y_pred, (-1, vocabulary_size))

        true_labels = ops.argmax(y_true_flat, axis=-1)
        mask = ops.cast(ops.not_equal(true_labels, pad_idx), dtype="float32")

        unmasked_loss = losses.categorical_focal_crossentropy(
            y_true_flat,
            y_pred_flat,
            alpha=alpha,
            gamma=gamma,
            from_logits=False,
            label_smoothing=label_smoothing,
        )

        masked_loss = ops.multiply(
            ops.cast(unmasked_loss, dtype="float32"),
            ops.cast(mask, dtype="float32"),
        )
        return ops.sum(masked_loss) / (ops.sum(mask) + 1e-7)

    return focal_cce

# ---------------------------------------------------------------------
# Backward compatibility aliases
# ---------------------------------------------------------------------

def cce_loss(vocabulary_size: int, label_smoothing: float = 0.005):
    return masked_cce_loss(
        vocabulary_size=vocabulary_size,
        pad_idx=0,
        label_smoothing=label_smoothing,
    )


def focal_cce_loss(
    vocabulary_size: int,
    alpha: float = 0.25,
    gamma: float = 2.0,
    label_smoothing: float = 0.005,
):
    return masked_focal_cce_loss(
        vocabulary_size=vocabulary_size,
        pad_idx=0,
        alpha=alpha,
        gamma=gamma,
        label_smoothing=label_smoothing,
    )