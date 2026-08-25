import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from einops import rearrange

from step_lvm.sequence import StepSequenceBuilder


# ViT-C-18GF from arXiv:2106.14881 / facebookresearch/pycls, adapted from RGB to 64 channels.
VITC_MODEL = "18GF"
VITC_HIDDEN_DIM = 768


def build_encoder(
    encoder_type, sequence_builder, *, image_stem=None, include_multiscale_features=False
):
    if encoder_type == "spatial":
        return SpatialEncoder(
            image_stem,
            sequence_builder,
            include_multiscale_features=include_multiscale_features,
        )
    if encoder_type == "trajectory":
        return TrajectoryEncoder(sequence_builder)
    raise ValueError(f"Unknown encoder: {encoder_type}")


class AlphaEarthViTCStem(nn.Module):
    def __init__(self, in_channels=64, hidden_dim=768):
        super().__init__()
        self.stage_2x = nn.Sequential(
            nn.Conv2d(
                in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False
            ),
            nn.GroupNorm(32, 64),
            nn.ReLU(inplace=True),
        )
        self.stage_4x = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(32, 128),
            nn.ReLU(inplace=True),
        )
        self.stage_8x = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )
        self.stage_16x = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, hidden_dim, kernel_size=1, stride=1, bias=True),
        )

    def forward_with_skips(self, x):
        skip_2x = self.stage_2x(x)
        skip_4x = self.stage_4x(skip_2x)
        skip_8x = self.stage_8x(skip_4x)
        feature_map = self.stage_16x(skip_8x)
        image_tokens = rearrange(feature_map, "bt d h w -> bt (h w) d")
        return image_tokens, feature_map, (skip_2x, skip_4x, skip_8x)

    def forward(self, x):
        image_tokens, feature_map, _ = self.forward_with_skips(x)
        return image_tokens, feature_map


class AlphaEarthViTPatchStem(nn.Module):
    def __init__(self, in_channels=64, hidden_dim=768, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(
            in_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
            bias=True,
        )
        fan_in = in_channels * patch_size * patch_size
        nn.init.trunc_normal_(self.patch_embed.weight, std=math.sqrt(1 / fan_in))
        nn.init.zeros_(self.patch_embed.bias)

    def forward(self, x):
        _, _, h, w = x.shape
        torch._assert(
            h % self.patch_size == 0,
            "Image height must be divisible by patch size",
        )
        torch._assert(
            w % self.patch_size == 0,
            "Image width must be divisible by patch size",
        )
        feature_map = self.patch_embed(x)
        image_tokens = rearrange(feature_map, "bt d h w -> bt (h w) d")
        return image_tokens, feature_map


def _sequence_inputs(batch):
    return {
        "time_features": batch["time_features"],
        "movement_features": batch["movement_features"],
        "step_duration_features": batch["step_duration_features"],
        "next_location_features": batch["next_location_features"],
        "scale_features": batch["scale_features"],
        "horizon_features": batch["horizon_features"],
        "taxon_node_ids": batch["taxon_node_ids"],
    }


@dataclass
class EncoderOutput:
    sequence: torch.Tensor
    input_image: torch.Tensor | None = None
    spatial_skips: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


class SpatialEncoder(nn.Module):
    def __init__(
        self,
        image_stem,
        sequence_builder: StepSequenceBuilder,
        include_multiscale_features=False,
    ):
        super().__init__()
        self.image_stem = image_stem
        self.sequence_builder = sequence_builder
        self.layout = sequence_builder.layout
        self.include_spatial_features = include_multiscale_features

    def forward(self, batch) -> EncoderOutput:
        input_image = torch.cat(
            [
                batch["x"],
                batch["map_valid"].to(batch["x"].dtype),
            ],
            dim=2,
        )
        B, T = input_image.shape[:2]
        input_image = rearrange(input_image, "b t c h w -> (b t) c h w")
        spatial_skips = None
        if self.include_spatial_features:
            image_tokens, _, spatial_skips = self.image_stem.forward_with_skips(
                input_image
            )
        else:
            image_tokens, _ = self.image_stem(input_image)
        image_tokens = rearrange(
            image_tokens,
            "(b t) n d -> b t n d",
            b=B,
            t=T,
        )
        sequence = self.sequence_builder(
            image_tokens,
            batch["target_loc_rowmajor"].long(),
            **_sequence_inputs(batch),
        )
        return EncoderOutput(
            sequence=sequence,
            input_image=input_image if self.include_spatial_features else None,
            spatial_skips=spatial_skips,
        )


class TrajectoryEncoder(nn.Module):
    def __init__(self, sequence_builder: StepSequenceBuilder):
        super().__init__()
        self.sequence_builder = sequence_builder
        self.layout = sequence_builder.layout

    def forward(self, batch) -> EncoderOutput:
        sequence = self.sequence_builder(
            None,
            batch["target_loc_rowmajor"].long(),
            **_sequence_inputs(batch),
        )
        return EncoderOutput(sequence)
