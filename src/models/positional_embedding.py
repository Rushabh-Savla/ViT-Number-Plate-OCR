import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):

    def __init__(
        self,
        num_patches=64,
        embed_dim=384,
        dropout=0.1
    ):

        super().__init__()

        self.num_patches = num_patches
        self.embed_dim = embed_dim

        # --------------------------------------------------
        # Learnable Positional Embedding
        #
        # Shape:
        # [1, 64, 384]
        #
        # Each of the 64 horizontal OCR positions receives
        # its own learnable positional representation.
        # --------------------------------------------------

        self.position = nn.Parameter(

            torch.zeros(
                1,
                num_patches,
                embed_dim
            )

        )

        # ViT-style initialization

        nn.init.trunc_normal_(
            self.position,
            std=0.02
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(self, x):

        # Expected:
        #
        # x = [B, 64, 384]

        if x.ndim != 3:

            raise ValueError(
                "Expected input with shape "
                "[batch, tokens, embedding], "
                f"but received {tuple(x.shape)}"
            )

        tokens = x.size(1)

        if tokens > self.num_patches:

            raise ValueError(
                f"Input contains {tokens} tokens, "
                f"but positional embedding supports "
                f"only {self.num_patches}."
            )

        # Slice makes the module safe if a shorter
        # token sequence is ever passed.

        position = self.position[
            :,
            :tokens,
            :
        ]

        x = x + position

        x = self.dropout(x)

        return x