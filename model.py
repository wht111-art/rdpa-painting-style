"""RDPA-Net: Residual-Gated Dual-Branch Parallel Attention Network.

Final model used in the paper:
MobileNetV1 + parallel ShuffleAttention/CBAM + L1-normalized fusion
+ residual gate. Attention is inserted after MobileNet blocks 1-9 and 12.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parameter import Parameter


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1, reduction="mean"):
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, x, target):
        log_probs = F.log_softmax(x, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = (1.0 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class ShuffleAttention(nn.Module):
    """ShuffleAttention branch with G groups and channel shuffle."""

    def __init__(self, channel=512, G=8):
        super().__init__()
        self.G = G
        self.channel = channel
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.gn = nn.GroupNorm(channel // (2 * G), channel // (2 * G))
        self.cweight = Parameter(torch.randn(1, channel // (2 * G), 1, 1) * 0.02)
        self.cbias = Parameter(torch.zeros(1, channel // (2 * G), 1, 1))
        self.sweight = Parameter(torch.randn(1, channel // (2 * G), 1, 1) * 0.02)
        self.sbias = Parameter(torch.zeros(1, channel // (2 * G), 1, 1))
        self.sigmoid = nn.Sigmoid()

    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape
        x = x.reshape(b, groups, -1, h, w)
        x = x.permute(0, 2, 1, 3, 4)
        return x.reshape(b, -1, h, w)

    def forward(self, x):
        b, c, h, w = x.size()
        x = x.view(b * self.G, -1, h, w)
        x_0, x_1 = x.chunk(2, dim=1)

        x_channel = self.avg_pool(x_0)
        x_channel = self.cweight * x_channel + self.cbias
        x_channel = x_0 * self.sigmoid(x_channel)

        x_spatial = self.gn(x_1)
        x_spatial = self.sweight * x_spatial + self.sbias
        x_spatial = x_1 * self.sigmoid(x_spatial)

        out = torch.cat([x_channel, x_spatial], dim=1)
        out = out.contiguous().view(b, -1, h, w)
        return self.channel_shuffle(out, 2)


class CBAM(nn.Module):
    """CBAM branch: channel attention followed by spatial attention."""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        channel_weight = torch.sigmoid(
            self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        )
        x_channel = x * channel_weight

        spatial_avg = torch.mean(x_channel, dim=1, keepdim=True)
        spatial_max, _ = torch.max(x_channel, dim=1, keepdim=True)
        spatial_feat = torch.cat([spatial_avg, spatial_max], dim=1)
        spatial_weight = self.spatial_att(spatial_feat)
        return x_channel * spatial_weight


class ParallelAttention(nn.Module):
    """Parallel ShuffleAttention/CBAM fusion with a residual gate.

    A(X) = X + gamma * (F(X) - X), where F(X) is the L1-normalized
    weighted fusion of the two attention branches.
    """

    def __init__(self, channels, reduction=16, G=8, gamma_init=0.1):
        super().__init__()
        self.shuffle_att = ShuffleAttention(channels, G=G)
        self.cbam = CBAM(channels, reduction=reduction)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def forward(self, x):
        shuffle_out = self.shuffle_att(x)
        cbam_out = self.cbam(x)

        total_weight = torch.abs(self.alpha) + torch.abs(self.beta)
        alpha_norm = torch.abs(self.alpha) / total_weight
        beta_norm = torch.abs(self.beta) / total_weight
        fused_output = alpha_norm * shuffle_out + beta_norm * cbam_out

        return x + self.gamma * (fused_output - x)


class RDPANet(nn.Module):
    """MobileNetV1 backbone with RDPA modules at 10 insertion positions."""

    def __init__(self, num_classes=5, label_smoothing=0.1, dropout=0.5,
                 gamma_init=0.1):
        super().__init__()
        self.label_smoothing = label_smoothing

        def conv_bn(in_p, out_p, stride):
            return nn.Sequential(
                nn.Conv2d(in_p, out_p, 3, stride, 1, bias=False),
                nn.BatchNorm2d(out_p),
                nn.ReLU(inplace=True),
            )

        def conv_dw(in_p, out_p, stride):
            return nn.Sequential(
                nn.Conv2d(in_p, in_p, 3, stride, 1, groups=in_p, bias=False),
                nn.BatchNorm2d(in_p),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_p, out_p, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_p),
                nn.ReLU(inplace=True),
            )

        def conv_dw_att(in_p, out_p, stride):
            return nn.Sequential(
                conv_dw(in_p, out_p, stride),
                ParallelAttention(out_p, reduction=16, G=8, gamma_init=gamma_init),
            )

        self.model = nn.Sequential(
            conv_bn(3, 32, 2),
            conv_dw_att(32, 64, 1),
            conv_dw_att(64, 128, 2),
            conv_dw_att(128, 128, 1),
            conv_dw_att(128, 256, 2),
            conv_dw_att(256, 256, 1),
            conv_dw_att(256, 512, 2),
            conv_dw_att(512, 512, 1),
            conv_dw_att(512, 512, 1),
            conv_dw_att(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw_att(512, 1024, 2),
            conv_dw(1024, 1024, 1),
            nn.AdaptiveAvgPool2d(1),
        )

        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.fc = nn.Linear(1024, num_classes)
        self.criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing)

    def forward(self, x, target=None):
        x = self.model(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        if target is not None:
            return x, self.criterion(x, target)
        return x
