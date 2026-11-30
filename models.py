"""SDF model architectures.

Every model maps query points to signed distances with the same interface:

    pred = model(x)      # x: [B, 3]  ->  pred: [B, 1]

Models contain no training, data or evaluation code, so any new architecture
(e.g. MoE-SDF) can be passed to pipeline.run_pipeline unchanged.
"""

import torch.nn as nn


class VanillaSDF(nn.Module):
    """Global MLP baseline: f(x) = MLP(x).

    num_layers counts linear layers; Softplus keeps f smooth, so spatial
    gradients (needed later for Eikonal / normal losses) are well defined.
    """

    def __init__(self, hidden_dim=128, num_layers=4, softplus_beta=100.0):
        super().__init__()
        dims = [3] + [hidden_dim] * (num_layers - 1) + [1]
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < num_layers - 1:
                layers.append(nn.Softplus(beta=softplus_beta))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)  # [B, 3] -> [B, 1]
