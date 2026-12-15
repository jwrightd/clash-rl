"""Neural networks for PPO.

Two policies, worth comparing to understand why architecture matters in RL:

FlatPolicy (ClashFeatures + SB3 defaults)
    CNN squeezes the map into one 256-vector, then a Linear layer produces all
    several thousand action logits. The net must learn "cell (x, y) is near the town
    hall" through that bottleneck. In practice it barely learns.

SpatialPolicy
    The CNN keeps a 22x22 feature map, one pixel per deploy cell, and a
    1x1 conv turns each pixel into per-troop logits for that cell. Deciding
    *where* to deploy becomes a local pattern-matching problem, which CNNs are
    good at. Coordinate channels and dilated convs give each cell a view of
    the whole base. (AlphaStar and similar agents use spatial heads like this.)
"""

from __future__ import annotations

from functools import partial

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class ClashFeatures(BaseFeaturesExtractor):
    """Flat features: conv stack -> one vector. Used by the 'flat' policy."""

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        c, h, w = observation_space["grid"].shape
        v = observation_space["vec"].shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(),             # 44x44
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),  # 22x22
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),  # 11x11
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, c, h, w)).shape[1]
        self.vec = nn.Sequential(nn.Linear(v, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(n_flat + 64, features_dim), nn.ReLU())

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(torch.cat([self.cnn(obs["grid"]), self.vec(obs["vec"])], dim=1))


# ---------------------------------------------------------------- spatial

SPATIAL_CH = 64
GLOBAL_DIM = 256


class SpatialFeatures(BaseFeaturesExtractor):
    """Outputs [22x22 feature map (flattened) | global vector]."""

    def __init__(self, observation_space: gym.spaces.Dict):
        c, h, w = observation_space["grid"].shape
        v = observation_space["vec"].shape[0]
        self.res = h // 2
        self.n_spatial = SPATIAL_CH * self.res * self.res
        super().__init__(observation_space, self.n_spatial + GLOBAL_DIM)

        # Fixed x/y coordinate channels so the net knows where each pixel is.
        xs = torch.linspace(-1, 1, h)
        self.register_buffer("coords", torch.stack(torch.meshgrid(xs, xs, indexing="ij"))[None])

        self.trunk = nn.Sequential(
            nn.Conv2d(c + 2, 32, 3, padding=1), nn.ReLU(),                       # 44x44
            nn.Conv2d(32, SPATIAL_CH, 3, stride=2, padding=1), nn.ReLU(),        # 22x22
            nn.Conv2d(SPATIAL_CH, SPATIAL_CH, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(SPATIAL_CH, SPATIAL_CH, 3, padding=4, dilation=4), nn.ReLU(),
        )
        self.down = nn.Sequential(
            nn.Conv2d(SPATIAL_CH, 64, 3, stride=2, padding=1), nn.ReLU(),  # 11x11
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),          # 6x6
            nn.Flatten(),
        )
        with torch.no_grad():
            n_down = self.down(torch.zeros(1, SPATIAL_CH, self.res, self.res)).shape[1]
        self.vec = nn.Sequential(nn.Linear(v, 64), nn.ReLU())
        self.glob = nn.Sequential(nn.Linear(n_down + 64, GLOBAL_DIM), nn.ReLU())

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        grid = obs["grid"]
        coords = self.coords.expand(grid.shape[0], -1, -1, -1)
        f = self.trunk(torch.cat([grid, coords], dim=1))
        g = self.glob(torch.cat([self.down(f), self.vec(obs["vec"])], dim=1))
        return torch.cat([f.flatten(1), g], dim=1)


class SpatialSplit(nn.Module):
    """Stands in for SB3's mlp_extractor: actor gets everything, critic gets
    an MLP over the global vector."""

    def __init__(self, n_spatial: int):
        super().__init__()
        self.n_spatial = n_spatial
        self.latent_dim_pi = n_spatial + GLOBAL_DIM
        self.latent_dim_vf = 256
        self.vf = nn.Sequential(nn.Linear(GLOBAL_DIM, 256), nn.ReLU())

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features):
        return features

    def forward_critic(self, features):
        return self.vf(features[:, self.n_spatial:])


class SpatialHead(nn.Module):
    """Produces logits laid out exactly like env actions:
    [wait, troop0 cells..., troop1 cells..., ...] with cell = x * G + y."""

    def __init__(self, n_types: int, res: int):
        super().__init__()
        self.res = res
        self.n_spatial = SPATIAL_CH * res * res
        self.g_proj = nn.Linear(GLOBAL_DIM, 32)
        self.conv = nn.Sequential(
            nn.Conv2d(SPATIAL_CH + 32, 64, 1), nn.ReLU(),
            nn.Conv2d(64, n_types, 1),
        )
        self.wait = nn.Linear(GLOBAL_DIM, 1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        r = self.res
        f = latent[:, :self.n_spatial].view(-1, SPATIAL_CH, r, r)
        g = latent[:, self.n_spatial:]
        gp = self.g_proj(g)[:, :, None, None].expand(-1, -1, r, r)
        cells = self.conv(torch.cat([f, gp], dim=1)).flatten(1)  # [B, types*r*r]
        return torch.cat([self.wait(g), cells], dim=1)


class SpatialPolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs["features_extractor_class"] = SpatialFeatures
        kwargs["features_extractor_kwargs"] = {}
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = SpatialSplit(self.features_extractor.n_spatial)

    def _build(self, lr_schedule) -> None:
        # Mirrors MaskableActorCriticPolicy._build with our own action head.
        self._build_mlp_extractor()
        res = self.features_extractor.res
        n_types = (self.action_space.n - 1) // (res * res)
        assert 1 + n_types * res * res == self.action_space.n, "deploy grid must be map/2"
        self.action_net = SpatialHead(n_types, res)
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)

        if self.ortho_init:
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.action_net: 0.01,
                self.value_net: 1,
            }
            for module, gain in module_gains.items():
                module.apply(partial(self.init_weights, gain=gain))
            # Only the final logit layers get the tiny gain (near-uniform start);
            # the head's hidden layers keep the normal one.
            self.action_net.g_proj.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.action_net.conv[0].apply(partial(self.init_weights, gain=np.sqrt(2)))

        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
