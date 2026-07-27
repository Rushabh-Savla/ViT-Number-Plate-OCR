import torch
import torch.nn as nn


class ConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=(1, 1),
        dropout=0.0
    ):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.norm1 = nn.BatchNorm2d(
            out_channels
        )

        self.act1 = nn.GELU()

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.norm2 = nn.BatchNorm2d(
            out_channels
        )

        self.act2 = nn.GELU()

        self.dropout = nn.Dropout2d(
            dropout
        )

        if (
            in_channels != out_channels
            or stride != (1, 1)
        ):

            self.skip = nn.Sequential(

                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),

                nn.BatchNorm2d(
                    out_channels
                )
            )

        else:

            self.skip = nn.Identity()

    def forward(self, x):

        residual = self.skip(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)

        x = self.conv2(x)
        x = self.norm2(x)

        x = self.dropout(x)

        x = x + residual

        x = self.act2(x)

        return x


class PatchEmbedding(nn.Module):

    def __init__(
        self,
        image_size=(64, 256),
        in_channels=3,
        embed_dim=384,
        dropout=0.05
    ):

        super().__init__()

        self.image_size = image_size
        self.embed_dim = embed_dim

        # --------------------------------------------------
        # CNN Visual Feature Extractor
        #
        # Input:
        # [B, 3, 64, 256]
        #
        # Output:
        # [B, 384, 4, 64]
        #
        # Height is strongly reduced.
        # Width is preserved at 64 positions for CTC.
        # --------------------------------------------------

        self.stem = nn.Sequential(

            nn.Conv2d(
                in_channels,
                64,
                kernel_size=3,
                stride=(2, 2),
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.GELU()
        )

        # 64 x 256
        #      ↓
        # 32 x 128

        self.block1 = ConvBlock(
            64,
            128,
            stride=(2, 2),
            dropout=dropout
        )

        # 32 x 128
        #      ↓
        # 16 x 64

        self.block2 = ConvBlock(
            128,
            192,
            stride=(2, 1),
            dropout=dropout
        )

        # 16 x 64
        #      ↓
        # 8 x 64

        self.block3 = ConvBlock(
            192,
            embed_dim,
            stride=(2, 1),
            dropout=dropout
        )

        # 8 x 64
        #      ↓
        # 4 x 64

        # Collapse only the HEIGHT dimension.
        #
        # Width stays 64 so the OCR model retains
        # 64 left-to-right CTC timesteps.

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 64)
        )

        self.norm = nn.LayerNorm(
            embed_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.grid_height = 1
        self.grid_width = 64

        self.num_patches = 64

    def forward(self, x):

        # x:
        # [B, 3, 64, 256]

        x = self.stem(x)

        x = self.block1(x)

        x = self.block2(x)

        x = self.block3(x)

        # [B, 384, 4, 64]

        x = self.pool(x)

        # [B, 384, 1, 64]

        x = x.squeeze(2)

        # [B, 384, 64]

        x = x.transpose(1, 2)

        # [B, 64, 384]

        x = self.norm(x)

        x = self.dropout(x)

        return x