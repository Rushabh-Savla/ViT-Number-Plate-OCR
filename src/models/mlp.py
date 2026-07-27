import torch.nn as nn


class MLP(nn.Module):

    def __init__(
        self,
        embed_dim=384,
        mlp_dim=768,
        dropout=0.1
    ):

        super().__init__()

        self.embed_dim = embed_dim
        self.mlp_dim = mlp_dim

        # --------------------------------------------------
        # Transformer Feed-Forward Network
        #
        # Input:
        # [B, 64, 384]
        #
        # Expansion:
        # 384 -> 768
        #
        # Compression:
        # 768 -> 384
        #
        # Output:
        # [B, 64, 384]
        # --------------------------------------------------

        self.fc1 = nn.Linear(
            embed_dim,
            mlp_dim
        )

        self.activation = nn.GELU()

        self.dropout1 = nn.Dropout(
            dropout
        )

        self.fc2 = nn.Linear(
            mlp_dim,
            embed_dim
        )

        self.dropout2 = nn.Dropout(
            dropout
        )

    def forward(self, x):

        # x:
        # [B, T, 384]

        x = self.fc1(x)

        # [B, T, 768]

        x = self.activation(x)

        x = self.dropout1(x)

        x = self.fc2(x)

        # [B, T, 384]

        x = self.dropout2(x)

        return x