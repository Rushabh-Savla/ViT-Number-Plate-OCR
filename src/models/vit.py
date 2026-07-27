import torch
import torch.nn as nn

from .patch_embedding import PatchEmbedding
from .positional_embedding import PositionalEmbedding
from .encoder import Encoder


class VisionTransformer(nn.Module):

    def __init__(
        self,
        image_size=(64, 256),
        in_channels=3,
        embed_dim=384,
        depth=6,
        num_heads=8,
        mlp_dim=768,
        dropout=0.1,
        attention_dropout=0.1,
        drop_path=0.075
    ):

        super().__init__()

        self.image_size = image_size
        self.embed_dim = embed_dim
        self.depth = depth

        # --------------------------------------------------
        # CNN Visual Feature Extractor
        #
        # [B, 3, 64, 256]
        #
        #          ↓
        #
        # [B, 64, 384]
        # --------------------------------------------------

        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            dropout=0.05
        )

        self.num_patches = (
            self.patch_embedding.num_patches
        )

        # --------------------------------------------------
        # Learnable Positional Encoding
        # --------------------------------------------------

        self.positional_embedding = (
            PositionalEmbedding(
                num_patches=self.num_patches,
                embed_dim=embed_dim,
                dropout=dropout
            )
        )

        # --------------------------------------------------
        # Stochastic Depth Schedule
        #
        # Earlier blocks:
        # lower DropPath
        #
        # Deeper blocks:
        # slightly stronger DropPath
        # --------------------------------------------------

        if depth > 1:

            path_rates = torch.linspace(
                0.0,
                drop_path,
                depth
            ).tolist()

        else:

            path_rates = [
                drop_path
            ]

        # --------------------------------------------------
        # Transformer Encoder Stack
        # --------------------------------------------------

        self.encoders = nn.ModuleList(

            [

                Encoder(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                    attention_dropout=(
                        attention_dropout
                    ),
                    drop_path=path_rates[index]
                )

                for index in range(depth)

            ]

        )

        # Final normalization after all
        # Transformer encoder blocks.

        self.norm = nn.LayerNorm(
            embed_dim
        )

    def forward(self, x):

        # --------------------------------------------------
        # CNN Feature Extraction
        #
        # [B, 3, 64, 256]
        #
        #       ↓
        #
        # [B, 64, 384]
        # --------------------------------------------------

        x = self.patch_embedding(x)

        # --------------------------------------------------
        # Add Spatial Position
        # --------------------------------------------------

        x = self.positional_embedding(x)

        # --------------------------------------------------
        # Transformer Encoder Stack
        # --------------------------------------------------

        for encoder in self.encoders:

            x = encoder(x)

        # --------------------------------------------------
        # Final Normalization
        # --------------------------------------------------

        x = self.norm(x)

        # Output:
        #
        # [B, 64, 384]

        return x