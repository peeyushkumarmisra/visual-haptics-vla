# ==================================================================================================
# film_backbone.py   (3.2)
# --------------------------------------------------------------------------------------------------
# Target:
#   Image encoder conditioned on the language prompt.
#
# Physics / Math Implemented:
#   - MobileNetV3-Small features (ImageNet weights, classifier removed):
#     (N, 3, 224, 224) -> (N, 576, 7, 7)
#   - FiLM: [gamma, beta] = W e + b from the 384-d prompt embedding e,
#     y = (1 + gamma) * x + beta per channel.
#   - W and b start at ZERO, so at initialisation y == x: training starts from
#     the pretrained features instead of a random rescaling of them.
#
# Inputs & Outputs:
#   In : images (N, 3, 224, 224) ImageNet-normalised, prompt (N, 384)
#   Out: conditioned feature map (N, 576, 7, 7)
# ==================================================================================================
#
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class FilmBackbone(nn.Module):

    def __init__(self, embed_dim=384, pretrained=True):
        super().__init__()
        if pretrained:
            weights = MobileNet_V3_Small_Weights.IMAFENET1k_V1
        else:
            weights = None
        self.features = mobilenet_v3_small(weights=weights).features
        self.out_channels = 576
        self.film = nn.Linear(embed_dim, 2 * self.out_channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, images: torch.Tensor, prompt_embedding: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        gamma, beta = self.film(prompt_embedding).chunk(2, dim=1)
        return (1.0 + gamma[..., None, None]) * features + beta[..., None, None]
