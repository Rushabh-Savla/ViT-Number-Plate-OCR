"""
Weighted loss functions for license plate recognition.

Instead of completely ignoring PAD tokens or treating them equally to
real characters, this implementation gives PAD tokens a smaller weight.

Recommended defaults:
    Character weight = 1.0
    PAD weight       = 0.2
"""

from keras import losses, ops


def _weighted_loss(
    y_true,
    y_pred,
    *,
    vocabulary_size,
    pad_idx,
    pad_weight,
    char_weight,
    loss_fn,
):
    """
    Shared weighted loss implementation.

    Character tokens receive full supervision.
    PAD tokens receive reduced supervision.
    """

    y_true = ops.reshape(y_true, (-1, vocabulary_size))
    y_pred = ops.reshape(y_pred, (-1, vocabulary_size))

    true_labels = ops.argmax(y_true, axis=-1)

    is_pad = ops.equal(true_labels, pad_idx)

    weights = ops.where(
        is_pad,
        ops.cast(pad_weight, "float32"),
        ops.cast(char_weight, "float32"),
    )

    loss = loss_fn(y_true, y_pred)

    loss = ops.cast(loss, "float32")
    loss = loss * weights

    return ops.mean(loss)


def masked_cce_loss(
    vocabulary_size: int,
    pad_idx: int = 0,
    label_smoothing: float = 0.005,
    pad_weight: float = 0.20,
    char_weight: float = 1.0,
):
    """
    Weighted categorical cross entropy.

    PAD tokens are supervised with reduced weight instead of being ignored.
    """

    def cce(y_true, y_pred):

        return _weighted_loss(
            y_true,
            y_pred,
            vocabulary_size=vocabulary_size,
            pad_idx=pad_idx,
            pad_weight=pad_weight,
            char_weight=char_weight,
            loss_fn=lambda yt, yp: losses.categorical_crossentropy(
                yt,
                yp,
                from_logits=False,
                label_smoothing=label_smoothing,
            ),
        )

    return cce


def masked_focal_cce_loss(
    vocabulary_size: int,
    pad_idx: int = 0,
    alpha: float = 0.25,
    gamma: float = 2.0,
    label_smoothing: float = 0.005,
    pad_weight: float = 0.20,
    char_weight: float = 1.0,
):
    """
    Weighted focal categorical cross entropy.
    """

    def focal(y_true, y_pred):

        return _weighted_loss(
            y_true,
            y_pred,
            vocabulary_size=vocabulary_size,
            pad_idx=pad_idx,
            pad_weight=pad_weight,
            char_weight=char_weight,
            loss_fn=lambda yt, yp: losses.categorical_focal_crossentropy(
                yt,
                yp,
                alpha=alpha,
                gamma=gamma,
                from_logits=False,
                label_smoothing=label_smoothing,
            ),
        )

    return focal


# ------------------------------------------------------------------
# Backward compatibility
# ------------------------------------------------------------------

def cce_loss(
    vocabulary_size: int,
    label_smoothing: float = 0.005,
):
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