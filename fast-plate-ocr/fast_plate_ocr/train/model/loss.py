"""
Serializable weighted loss functions for license plate recognition.

This implementation uses Keras Loss subclasses instead of nested
functions, allowing models to be saved and loaded without requiring
custom_objects or compile=False.
"""

from keras import losses, ops
from keras.losses import Loss
from keras.saving import register_keras_serializable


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


@register_keras_serializable(package="ViTNPR")
class MaskedCCELoss(Loss):
    """
    Weighted categorical cross entropy.
    """

    def __init__(
        self,
        vocabulary_size,
        pad_idx=0,
        label_smoothing=0.005,
        pad_weight=0.20,
        char_weight=1.0,
        reduction="sum_over_batch_size",
        name="masked_cce",
        **kwargs,
    ):
        super().__init__(
            reduction=reduction,
            name=name,
            **kwargs,
        )

        self.vocabulary_size = vocabulary_size
        self.pad_idx = pad_idx
        self.label_smoothing = label_smoothing
        self.pad_weight = pad_weight
        self.char_weight = char_weight

    def call(self, y_true, y_pred):

        return _weighted_loss(
            y_true,
            y_pred,
            vocabulary_size=self.vocabulary_size,
            pad_idx=self.pad_idx,
            pad_weight=self.pad_weight,
            char_weight=self.char_weight,
            loss_fn=lambda yt, yp: losses.categorical_crossentropy(
                yt,
                yp,
                from_logits=False,
                label_smoothing=self.label_smoothing,
            ),
        )

    def get_config(self):

        config = super().get_config()

        config.update(
            {
                "vocabulary_size": self.vocabulary_size,
                "pad_idx": self.pad_idx,
                "label_smoothing": self.label_smoothing,
                "pad_weight": self.pad_weight,
                "char_weight": self.char_weight,
            }
        )

        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@register_keras_serializable(package="ViTNPR")
class MaskedFocalCCELoss(Loss):
    """
    Weighted focal categorical cross entropy.
    """

    def __init__(
        self,
        vocabulary_size,
        pad_idx=0,
        alpha=0.25,
        gamma=2.0,
        label_smoothing=0.005,
        pad_weight=0.20,
        char_weight=1.0,
        reduction="sum_over_batch_size",
        name="masked_focal_cce",
        **kwargs,
    ):
        super().__init__(
            reduction=reduction,
            name=name,
            **kwargs,
        )

        self.vocabulary_size = vocabulary_size
        self.pad_idx = pad_idx
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.pad_weight = pad_weight
        self.char_weight = char_weight

    def call(self, y_true, y_pred):

        return _weighted_loss(
            y_true,
            y_pred,
            vocabulary_size=self.vocabulary_size,
            pad_idx=self.pad_idx,
            pad_weight=self.pad_weight,
            char_weight=self.char_weight,
            loss_fn=lambda yt, yp: losses.categorical_focal_crossentropy(
                yt,
                yp,
                alpha=self.alpha,
                gamma=self.gamma,
                from_logits=False,
                label_smoothing=self.label_smoothing,
            ),
        )

    def get_config(self):

        config = super().get_config()

        config.update(
            {
                "vocabulary_size": self.vocabulary_size,
                "pad_idx": self.pad_idx,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "label_smoothing": self.label_smoothing,
                "pad_weight": self.pad_weight,
                "char_weight": self.char_weight,
            }
        )

        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# ------------------------------------------------------------------
# Backward compatibility
# ------------------------------------------------------------------

def masked_cce_loss(*args, **kwargs):
    return MaskedCCELoss(*args, **kwargs)


def masked_focal_cce_loss(*args, **kwargs):
    return MaskedFocalCCELoss(*args, **kwargs)


def cce_loss(
    vocabulary_size,
    label_smoothing=0.005,
):
    return MaskedCCELoss(
        vocabulary_size=vocabulary_size,
        pad_idx=0,
        label_smoothing=label_smoothing,
    )


def focal_cce_loss(
    vocabulary_size,
    alpha=0.25,
    gamma=2.0,
    label_smoothing=0.005,
):
    return MaskedFocalCCELoss(
        vocabulary_size=vocabulary_size,
        pad_idx=0,
        alpha=alpha,
        gamma=gamma,
        label_smoothing=label_smoothing,
    )