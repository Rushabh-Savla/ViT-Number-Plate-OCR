import torch
import torch.nn as nn


class SequenceModel(nn.Module):

    def __init__(
        self,
        input_dim=384,
        hidden_dim=256,
        num_layers=2,
        dropout=0.2
    ):

        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # --------------------------------------------------
        # Bidirectional LSTM
        #
        # Input:
        # [B, 64, 384]
        #
        # Forward LSTM:
        # left -> right
        #
        # Backward LSTM:
        # right -> left
        #
        # Each direction:
        # 256 hidden features
        #
        # Combined:
        # 256 + 256 = 512
        # --------------------------------------------------

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0.0
            )
        )

        # --------------------------------------------------
        # Project BiLSTM output back to 384 dimensions.
        #
        # 512 -> 384
        #
        # This keeps the downstream OCR head compact.
        # --------------------------------------------------

        self.projection = nn.Linear(
            hidden_dim * 2,
            input_dim
        )

        self.norm = nn.LayerNorm(
            input_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(self, x):

        # Validate expected tensor structure.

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

        # Preserve Transformer features for
        # a residual connection.

        residual = x

        # --------------------------------------------------
        # Bidirectional sequence modeling
        #
        # [B, 64, 384]
        #
        #       ↓
        #
        # [B, 64, 512]
        # --------------------------------------------------

        x, _ = self.lstm(x)

        # --------------------------------------------------
        # Projection
        #
        # [B, 64, 512]
        #
        #       ↓
        #
        # [B, 64, 384]
        # --------------------------------------------------

        x = self.projection(x)

        x = self.dropout(x)

        # --------------------------------------------------
        # Residual fusion
        #
        # Preserve the strong Transformer representation
        # instead of forcing all information through LSTM.
        # --------------------------------------------------

        x = x + residual

        x = self.norm(x)

        return x