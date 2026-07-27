import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embed_dim=384,
        num_heads=8,
        attention_dropout=0.1,
        projection_dropout=0.1
    ):

        super().__init__()

        if embed_dim % num_heads != 0:

            raise ValueError(
                "embed_dim must be divisible "
                "by num_heads."
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.head_dim = (
            embed_dim // num_heads
        )

        self.scale = (
            self.head_dim ** -0.5
        )

        # --------------------------------------------------
        # Query / Key / Value projection
        #
        # Instead of using three separate Linear layers,
        # generate Q, K and V together.
        #
        # Input:
        # [B, T, 384]
        #
        # Output:
        # [B, T, 1152]
        # --------------------------------------------------

        self.qkv = nn.Linear(
            embed_dim,
            embed_dim * 3,
            bias=True
        )

        self.attention_dropout = (
            attention_dropout
        )

        self.projection = nn.Linear(
            embed_dim,
            embed_dim
        )

        self.projection_dropout = nn.Dropout(
            projection_dropout
        )

    def forward(self, x):

        # x:
        # [B, T, C]
        #
        # Expected:
        # [B, 64, 384]

        batch, tokens, channels = x.shape

        if channels != self.embed_dim:

            raise ValueError(
                f"Expected embedding dimension "
                f"{self.embed_dim}, "
                f"but received {channels}."
            )

        # --------------------------------------------------
        # Generate Q, K, V
        # --------------------------------------------------

        qkv = self.qkv(x)

        # [B, T, 3 * C]

        qkv = qkv.reshape(
            batch,
            tokens,
            3,
            self.num_heads,
            self.head_dim
        )

        # [B, T, 3, H, D]

        qkv = qkv.permute(
            2,
            0,
            3,
            1,
            4
        )

        # [3, B, H, T, D]

        query = qkv[0]
        key = qkv[1]
        value = qkv[2]

        # Each:
        #
        # [B, 8, 64, 48]
        #
        # because:
        #
        # 384 / 8 = 48 dimensions per head

        # --------------------------------------------------
        # Scaled Dot-Product Attention
        # --------------------------------------------------

        if hasattr(
            F,
            "scaled_dot_product_attention"
        ):

            dropout = (
                self.attention_dropout
                if self.training
                else 0.0
            )

            x = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=dropout
            )

        else:

            # Fallback implementation

            attention = (
                query
                @ key.transpose(-2, -1)
            )

            attention = (
                attention
                * self.scale
            )

            attention = torch.softmax(
                attention,
                dim=-1
            )

            attention = F.dropout(
                attention,
                p=self.attention_dropout,
                training=self.training
            )

            x = attention @ value

        # x:
        # [B, 8, 64, 48]

        # --------------------------------------------------
        # Merge attention heads
        # --------------------------------------------------

        x = x.transpose(
            1,
            2
        )

        # [B, 64, 8, 48]

        x = x.reshape(
            batch,
            tokens,
            self.embed_dim
        )

        # [B, 64, 384]

        # --------------------------------------------------
        # Output projection
        # --------------------------------------------------

        x = self.projection(x)

        x = self.projection_dropout(x)

        return x