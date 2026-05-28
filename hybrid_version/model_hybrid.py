import sys
import os

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import Graph, STGCNBlock


class STGCNEncoder(nn.Module):
    """Headless 9-block ST-GCN returning a (N, 256) feature vector."""

    def __init__(self, in_channels, num_nodes, interaction_mode, dropout=0.5):
        super().__init__()
        graph = Graph(num_nodes, interaction_mode=interaction_mode)
        A = graph.A  # (3, V, V)

        self.data_bn = nn.BatchNorm1d(in_channels * num_nodes)

        self.layer1 = STGCNBlock(in_channels, 64, A, dropout=dropout)
        self.layer2 = STGCNBlock(64, 64, A, dropout=dropout)
        self.layer3 = STGCNBlock(64, 64, A, dropout=dropout)

        self.layer4 = STGCNBlock(64, 128, A, stride=2, dropout=dropout)
        self.layer5 = STGCNBlock(128, 128, A, dropout=dropout)
        self.layer6 = STGCNBlock(128, 128, A, dropout=dropout)

        self.layer7 = STGCNBlock(128, 256, A, stride=2, dropout=dropout)
        self.layer8 = STGCNBlock(256, 256, A, dropout=dropout)
        self.layer9 = STGCNBlock(256, 256, A, dropout=dropout)

    def forward(self, x):
        N, C, T, V = x.size()
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.data_bn(x)
        x = x.view(N, C, V, T).permute(0, 1, 3, 2).contiguous()

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.layer8(x)
        x = self.layer9(x)

        return x.mean(dim=[2, 3])  # (N, 256)


class HybridSTGCNSystem(nn.Module):
    """
    Three-stream Siamese ST-GCN for two-person interaction recognition.

    Streams:
      - individual_encoder: shared weights, applied independently to P1 and P2
      - interaction_encoder: full-graph encoder on the combined 50-node skeleton
        (omitted when use_interaction_stream=False for a 2-stream ablation)

    Input shape: (N, 2, T, 50)
    """

    def __init__(
        self,
        num_classes,
        in_channels=2,
        nodes_per_person=25,
        feature_dim=256,
        dropout=0.5,
        use_interaction_stream=True,
    ):
        super().__init__()
        if feature_dim != 256:
            raise ValueError(
                f"feature_dim must be 256 to match STGCNEncoder output; got {feature_dim}"
            )
        self.use_interaction_stream = use_interaction_stream

        self.individual_encoder = STGCNEncoder(
            in_channels, nodes_per_person, "none", dropout
        )

        total_dim = 256 * 2  # f1 + f2
        if use_interaction_stream:
            self.interaction_encoder = STGCNEncoder(
                in_channels, nodes_per_person * 2, "full", dropout
            )
            total_dim += 256  # f1 + f2 + fi = 768

        self.fusion_head = nn.Sequential(
            nn.Linear(total_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        p1 = x[:, :, :, :25]   # (N, 2, T, 25)
        p2 = x[:, :, :, 25:]   # (N, 2, T, 25)

        f1 = self.individual_encoder(p1)  # (N, 256)
        f2 = self.individual_encoder(p2)  # (N, 256) — shared weights

        parts = [f1, f2]
        if self.use_interaction_stream:
            parts.append(self.interaction_encoder(x))  # (N, 256)

        return self.fusion_head(torch.cat(parts, dim=1))
