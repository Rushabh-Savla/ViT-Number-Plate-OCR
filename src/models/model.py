import torch
import torch.nn as nn

from .vit import VisionTransformer
from .sequence import SequenceModel
from .ocr_head import OCRHead


class OCRModel(nn.Module):

    def __init__(
        self,
        num_classes,
        image_size=(64, 256),
        in_channels=3,
        embed_dim=384,
        depth=6,
        num_heads=8,
        mlp_dim=768,
        transformer_dropout=0.1,
        attention_dropout=0.1,
        drop_path=0.075,
        sequence_hidden=256,
        sequence_layers=2,
        sequence_dropout=0.2,
        head_hidden=256,
        head_dropout=0.1
    ):

        super().__init__()

        if num_classes <= 1:

            raise ValueError(
                "num_classes must include the CTC blank "
                "and at least one character class."
            )

        self.num_classes = num_classes
        self.image_size = image_size
        self.embed_dim = embed_dim

        # --------------------------------------------------
        # Visual Encoder
        #
        # Image:
        # [B, 3, 64, 256]
        #
        #        ↓
        #
        # Contextual visual sequence:
        # [B, 64, 384]
        # --------------------------------------------------

        self.encoder = VisionTransformer(
            image_size=image_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            dropout=transformer_dropout,
            attention_dropout=attention_dropout,
            drop_path=drop_path
        )

        # --------------------------------------------------
        # Bidirectional Sequence Model
        #
        # [B, 64, 384]
        #
        #        ↓
        #
        # [B, 64, 384]
        # --------------------------------------------------

        self.sequence = SequenceModel(
            input_dim=embed_dim,
            hidden_dim=sequence_hidden,
            num_layers=sequence_layers,
            dropout=sequence_dropout
        )

        # --------------------------------------------------
        # OCR Classification Head
        #
        # [B, 64, 384]
        #
        #        ↓
        #
        # [B, 64, num_classes]
        # --------------------------------------------------

        self.head = OCRHead(
            input_dim=embed_dim,
            num_classes=num_classes,
            hidden_dim=head_hidden,
            dropout=head_dropout
        )

    def forward(self, x):

        if x.ndim != 4:

            raise ValueError(
                "Expected image tensor with shape "
                "[batch, channels, height, width], "
                f"but received {tuple(x.shape)}"
            )

        # --------------------------------------------------
        # CNN + Transformer
        # --------------------------------------------------

        x = self.encoder(x)

        # [B, 64, 384]

        # --------------------------------------------------
        # BiLSTM Sequence Modeling
        # --------------------------------------------------

        x = self.sequence(x)

        # [B, 64, 384]

        # --------------------------------------------------
        # Character Classification
        # --------------------------------------------------

        logits = self.head(x)

        # [B, 64, num_classes]

        return logits