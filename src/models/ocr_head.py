import torch
import torch.nn as nn


class OCRHead(nn.Module):

    def __init__(
        self,
        input_dim=384,
        num_classes=37,
        hidden_dim=256,
        dropout=0.1
    ):

        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # --------------------------------------------------
        # OCR Classification Head
        #
        # Input:
        # [B, 64, 384]
        #
        # Feature refinement:
        # 384 -> 256
        #
        # Character classification:
        # 256 -> num_classes
        #
        # Output:
        # [B, 64, num_classes]
        # --------------------------------------------------

        self.norm = nn.LayerNorm(
            input_dim
        )

        self.fc1 = nn.Linear(
            input_dim,
            hidden_dim
        )

        self.activation = nn.GELU()

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            hidden_dim,
            num_classes
        )

    def forward(self, x):

        if x.ndim != 3:

            raise ValueError(
                "Expected input shape "
                "[batch, timesteps, features], "
                f"but received {tuple(x.shape)}"
            )

        if x.size(-1) != self.input_dim:

            raise ValueError(
                f"Expected feature dimension "
                f"{self.input_dim}, "
                f"but received {x.size(-1)}."
            )

        # [B, 64, 384]

        x = self.norm(x)

        x = self.fc1(x)

        # [B, 64, 256]

        x = self.activation(x)

        x = self.dropout(x)

        x = self.classifier(x)

        # [B, 64, num_classes]

        return x