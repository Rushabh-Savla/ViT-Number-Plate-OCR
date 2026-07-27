import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .mlp import MLP


class DropPath(nn.Module):

    def __init__(
        self,
        probability=0.0
    ):

        super().__init__()

        self.probability = probability

    def forward(self, x):

        if (
            self.probability == 0.0
            or not self.training
        ):

            return x

        keep = (
            1.0 - self.probability
        )

        shape = (
            x.shape[0],
        ) + (
            1,
        ) * (
            x.ndim - 1
        )

        random = keep + torch.rand(
            shape,
            dtype=x.dtype,
            device=x.device
        )

        random.floor_()

        return (
            x
            / keep
            * random
        )


class Encoder(nn.Module):

    def __init__(
        self,
        embed_dim=384,
        num_heads=8,
        mlp_dim=768,
        dropout=0.1,
        attention_dropout=0.1,
        drop_path=0.0
    ):

        super().__init__()

        self.norm1 = nn.LayerNorm(
            embed_dim
        )

        self.attention = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attention_dropout=attention_dropout,
            projection_dropout=dropout
        )

        self.path1 = DropPath(
            drop_path
        )

        self.norm2 = nn.LayerNorm(
            embed_dim
        )

        self.mlp = MLP(
            embed_dim=embed_dim,
            mlp_dim=mlp_dim,
            dropout=dropout
        )

        self.path2 = DropPath(
            drop_path
        )

    def forward(self, x):

        # --------------------------------------------------
        # Attention Block
        #
        # Pre-LayerNorm:
        #
        # x = x + Attention(LayerNorm(x))
        # --------------------------------------------------

        x = x + self.path1(

            self.attention(
                self.norm1(x)
            )

        )

        # --------------------------------------------------
        # Feed-Forward Block
        #
        # x = x + MLP(LayerNorm(x))
        # --------------------------------------------------

        x = x + self.path2(

            self.mlp(
                self.norm2(x)
            )

        )

        return x