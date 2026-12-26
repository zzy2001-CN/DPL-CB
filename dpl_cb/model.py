import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv1 = ConvBlock(
            in_channels,
            in_channels // 4,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.conv2 = ConvBlock(
            in_channels // 4,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return self.upsample(x)


class DPLCBNet(nn.Module):
    """ResNet34 U-Net backbone for binary polyp segmentation."""

    def __init__(
        self,
        pretrained=True,
        projector_dim=256,
        proto_temperature=0.1,
    ):
        super().__init__()
        self.proto_temperature = float(proto_temperature)
        resnet = models.resnet34(
            weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        )

        self.encoder1_conv = resnet.conv1
        self.encoder1_bn = resnet.bn1
        self.encoder1_relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.encoder2 = resnet.layer1
        self.encoder3 = resnet.layer2
        self.encoder4 = resnet.layer3
        self.encoder5 = resnet.layer4

        self.decoder5 = DecoderBlock(512, 512)
        self.decoder4 = DecoderBlock(512 + 256, 256)
        self.decoder3 = DecoderBlock(256 + 128, 128)
        self.decoder2 = DecoderBlock(128 + 64, 64)
        self.decoder1 = DecoderBlock(64 + 64, 64)

        self.outconv = nn.Sequential(
            ConvBlock(64, 32, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 1, 1),
        )

        self.projector = nn.Sequential(
            ConvBlock(64, projector_dim, 3, 1, 1),
            ConvBlock(projector_dim, projector_dim, 3, 1, 1),
            nn.Conv2d(projector_dim, projector_dim, 1),
        )

    @staticmethod
    def _prototype_logits(feature, prototypes, temperature):
        batch_size, channels, height, width = feature.shape
        num_classes, num_prototypes, proto_dim = prototypes.shape
        if channels != proto_dim:
            raise ValueError(
                f"feature channels ({channels}) must match prototype dim ({proto_dim})."
            )
        flat_feature = (
            F.normalize(feature, p=2, dim=1, eps=1e-6)
            .permute(0, 2, 3, 1)
            .reshape(-1, channels)
        )
        flat_proto = F.normalize(prototypes.detach(), p=2, dim=2, eps=1e-6).reshape(
            num_classes * num_prototypes, channels
        )
        sim = flat_feature @ flat_proto.t()
        sim = sim.view(batch_size, height, width, num_classes, num_prototypes).amax(
            dim=-1
        )
        return sim.permute(0, 3, 1, 2) / max(float(temperature), 1e-6)

    def forward(self, x, *, project=False, prototypes=None):
        e1 = self.encoder1_relu(self.encoder1_bn(self.encoder1_conv(x)))
        e1_pool = self.maxpool(e1)
        e2 = self.encoder2(e1_pool)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        e5 = self.encoder5(e4)

        d5 = self.decoder5(e5)
        d4 = self.decoder4(torch.cat((d5, e4), dim=1))
        d3 = self.decoder3(torch.cat((d4, e3), dim=1))
        d2 = self.decoder2(torch.cat((d3, e2), dim=1))
        d1 = self.decoder1(torch.cat((d2, e1), dim=1))

        logits = self.outconv(d1)
        if not project:
            return logits
        embeddings = F.normalize(self.projector(d1), dim=1, eps=1e-6)
        prototype_prob = None
        if prototypes is not None:
            scores = self._prototype_logits(
                embeddings, prototypes, self.proto_temperature
            )
            prototype_prob = scores.softmax(dim=1)
        return logits, embeddings, prototype_prob
