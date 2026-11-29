import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter


class LabelSmoothingCrossEntropy(nn.Module):

    def __init__(self, smoothing=0.1, reduction='mean'):
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, x, target):
        log_probs = F.log_softmax(x, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = (1.0 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class FocalLoss(nn.Module):
    """Focal Loss（Lin et al., ICCV 2017）。

        FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)

    - gamma 越大，越聚焦于难分样本（默认 2.0）
    - alpha 可按类别频次设置（缓解类别不平衡）；为 None 时退化为普通 focal
    - label_smoothing 采用与 CE 相同的软标签近似，默认关闭（0.0）

    注意：alpha 归一化后按 alpha_t 之和求平均，使不同批次间损失尺度稳定。
    """

    def __init__(self, gamma=2.0, alpha=None, label_smoothing=0.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer('alpha', torch.as_tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, x, target):
        log_probs = F.log_softmax(x, dim=-1)
        nll = -log_probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        if self.label_smoothing > 0:
            smooth = -log_probs.mean(dim=-1)
            nll = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth
        pt = torch.exp(-nll).clamp(max=1.0)
        loss = (1.0 - pt).pow(self.gamma) * nll

        if self.alpha is not None:
            a = self.alpha.to(x.device)[target]
            loss = a * loss
            if self.reduction == 'mean':
                return loss.sum() / a.sum().clamp_min(1e-8)
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class CoralLoss(nn.Module):
    """CORAL 序数回归损失：K-1 个 rank logits + BCEWithLogits。

    标签 y∈{0,...,K-1} 编码为 rank 向量 t_j = 1[y > j]（j=0..K-2）。
    推理：pred = sum(sigmoid(logits) > 0.5)。
    """

    def forward(self, logits, target):
        ranks = torch.arange(logits.size(1), device=logits.device).unsqueeze(0)
        t = (target.unsqueeze(1) > ranks).float()
        return F.binary_cross_entropy_with_logits(logits, t)


class CBAM(nn.Module):
    """CBAM —— 按 Woo et al., ECCV 2018 原版实现。

    - 通道注意力：**平均池化 + 最大池化**双支路，共享 MLP，输出相加后 sigmoid
    - 空间注意力：通道维 avg/max 拼接 → **7×7** 卷积 → sigmoid
    """

    def __init__(self, in_channels, reduction=16):
        super(CBAM, self).__init__()
        # 共享 MLP（用 1×1 卷积等价实现），avg/max 两支共用同一组权重
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力：avg 与 max 经共享 MLP 后相加
        channel_weight = torch.sigmoid(
            self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        )
        x_channel = x * channel_weight

        # 空间注意力
        spatial_avg = torch.mean(x_channel, dim=1, keepdim=True)
        spatial_max, _ = torch.max(x_channel, dim=1, keepdim=True)
        spatial_feat = torch.cat([spatial_avg, spatial_max], dim=1)
        spatial_weight = self.spatial_att(spatial_feat)

        return x_channel * spatial_weight


class CBAMChannel(nn.Module):
    """CBAM 的通道级变体：平均+最大池化 + 共享 MLP，不含空间注意力。

    用于诊断/部署变体：保留 CBAM 的通道语义筛选，去掉 7×7 空间重加权。
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        weight = torch.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        return x * weight


class ShuffleAttention(nn.Module):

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
        x = x.reshape(b, -1, h, w)
        return x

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
        out = self.channel_shuffle(out, 2)
        return out


class SAChannel(nn.Module):
    """ShuffleAttention 的通道级变体：保留分组与通道混洗，去掉空间半支。"""

    def __init__(self, channel=512, G=8):
        super().__init__()
        self.G = G
        self.channel = channel
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.cweight = Parameter(torch.randn(1, channel // G, 1, 1) * 0.02)
        self.cbias = Parameter(torch.zeros(1, channel // G, 1, 1))
        self.sigmoid = nn.Sigmoid()

    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape
        x = x.reshape(b, groups, -1, h, w)
        x = x.permute(0, 2, 1, 3, 4)
        x = x.reshape(b, -1, h, w)
        return x

    def forward(self, x):
        b, c, h, w = x.size()
        x = x.view(b * self.G, -1, h, w)
        x_channel = self.avg_pool(x)
        x_channel = self.cweight * x_channel + self.cbias
        out = x * self.sigmoid(x_channel)
        out = out.view(b, -1, h, w)
        out = self.channel_shuffle(out, self.G)
        return out


class ParallelAttention(nn.Module):
    """混洗-CBAM 双分支并联注意力。

    residual=True（默认，推荐）：
        输出 = x + γ·(融合结果 − x)，γ 初始化为 0
        → **初始化时模块精确等于恒等映射**，不会破坏预训练特征；
          训练中 γ 自动学习需要多少注意力。这是给预训练骨干加新模块的关键。
    residual=False：
        原始行为（直接返回融合结果），仅用于加载旧版 checkpoint。
    """

    def __init__(self, channels, reduction=16, G=8, cbam_impl="original", residual=True,
                 gamma_init=0.0):
        super().__init__()
        self.residual = residual
        self.shuffle_att = ShuffleAttention(channels, G=G)
        if cbam_impl == "simple":
            self.cbam = SimpleCBAM(channels, reduction=reduction)
        else:
            self.cbam = CBAM(channels, reduction=reduction)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        if residual:
            self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def forward(self, x):
        shuffle_out = self.shuffle_att(x)
        cbam_out = self.cbam(x)

        total_weight = torch.abs(self.alpha) + torch.abs(self.beta)
        alpha_norm = torch.abs(self.alpha) / total_weight
        beta_norm = torch.abs(self.beta) / total_weight

        fused_output = alpha_norm * shuffle_out + beta_norm * cbam_out

        if self.residual:
            return x + self.gamma * (fused_output - x)
        return fused_output


class ParallelChannelAttention(nn.Module):
    """通道级双分支并联注意力 + 残差门控。

    与 ParallelAttention 的区别：两个分支都只做通道注意力，不含空间注意力。
    用于诊断“空间分支是否是预训练骨干失效的主因”，也可作为预训练部署变体。
    """

    def __init__(self, channels, reduction=16, G=8, residual=True, gamma_init=0.0):
        super().__init__()
        self.residual = residual
        self.shuffle_att = SAChannel(channels, G=G)
        self.cbam = CBAMChannel(channels, reduction=reduction)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        if residual:
            self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def forward(self, x):
        shuffle_out = self.shuffle_att(x)
        cbam_out = self.cbam(x)
        total_weight = torch.abs(self.alpha) + torch.abs(self.beta)
        alpha_norm = torch.abs(self.alpha) / total_weight
        beta_norm = torch.abs(self.beta) / total_weight
        fused_output = alpha_norm * shuffle_out + beta_norm * cbam_out
        if self.residual:
            return x + self.gamma * (fused_output - x)
        return fused_output


class SimpleCBAM(nn.Module):
    """早期简化版 CBAM（通道注意力仅平均池化、空间卷积 3×3）。

    保留此实现**仅用于加载 2026-10-15 之前训练的历史权重**，
    新实验请使用上面的 CBAM（原版实现）。
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        channel_weight = self.channel_att(x)
        x_channel = x * channel_weight
        spatial_avg = torch.mean(x_channel, dim=1, keepdim=True)
        spatial_max, _ = torch.max(x_channel, dim=1, keepdim=True)
        spatial_feat = torch.cat([spatial_avg, spatial_max], dim=1)
        spatial_weight = self.spatial_att(spatial_feat)
        return x_channel * spatial_weight


class ResidualGate(nn.Module):
    """单分支注意力的残差门控：A(X)=X+γ(F(X)-X)。"""

    def __init__(self, attn, gamma_init=0.0):
        super().__init__()
        self.attn = attn
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def forward(self, x):
        return x + self.gamma * (self.attn(x) - x)


def make_attn(mode, channels, reduction=16, G=8, cbam_impl="original", residual=True,
              gamma_init=0.0, single_residual=False):
    """注意力模块工厂，用于消融实验。

    mode:
      "full"    - ShuffleAttention 与 CBAM 并联融合（原模型，默认）
      "channel" - 通道级双分支（CBAM 通道 + SA 通道半支），不含空间注意力
      "cbam"    - 只用 CBAM
      "shuffle" - 只用 ShuffleAttention
      "none"    - 不用注意力（纯 MobileNetV1 基线）

    single_residual=True 时，单分支（cbam/shuffle）也套 ResidualGate；
    默认 False，保持历史单分支（朴素插入）行为不变。
    """
    if mode == "full":
        return ParallelAttention(channels, reduction=reduction, G=G,
                                 cbam_impl=cbam_impl, residual=residual,
                                 gamma_init=gamma_init)
    if mode == "channel":
        return ParallelChannelAttention(channels, reduction=reduction, G=G,
                                        residual=residual, gamma_init=gamma_init)
    if mode == "cbam":
        cls = SimpleCBAM if cbam_impl == "simple" else CBAM
        attn = cls(channels, reduction=reduction)
        if residual and single_residual:
            return ResidualGate(attn, gamma_init)
        return attn
    if mode == "shuffle":
        attn = ShuffleAttention(channels, G=G)
        if residual and single_residual:
            return ResidualGate(attn, gamma_init)
        return attn
    if mode in ("none", None, ""):
        return nn.Identity()
    raise ValueError(f"未知 attn 模式: {mode}")


class MobileNetV1_ShuffleAtt(nn.Module):
    def __init__(self, num_classes=3, label_smoothing=0.1, attn="full", dropout=0.0,
                 attn_from=1, cbam_impl="original", attn_residual=True,
                 gamma_init=0.0, coral=False, single_residual=False):
        """attn_from: 从前第几个注意力位置开始加注意力（1 起）。
        浅层（高分辨率）注意力开销大而收益低，用 attn_from>1 跳过前若干层。
        例：attn_from=4 表示前 3 个位置用纯卷积，第 4~10 个位置加注意力。
        """
        super().__init__()
        self.label_smoothing = label_smoothing
        self.attn = attn
        self.attn_from = attn_from
        self.cbam_impl = cbam_impl
        self.attn_residual = attn_residual
        self.coral = coral
        self.single_residual = single_residual

        # 基础卷积块
        def conv_bn(in_p, out_p, stride):
            return nn.Sequential(
                nn.Conv2d(in_p, out_p, 3, stride, 1, bias=False),
                nn.BatchNorm2d(out_p),
                nn.ReLU(inplace=True))

        # 深度可分离卷积块
        def conv_dw(in_p, out_p, stride):
            return nn.Sequential(
                nn.Conv2d(in_p, in_p, 3, stride, 1, groups=in_p, bias=False),
                nn.BatchNorm2d(in_p),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_p, out_p, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_p),
                nn.ReLU(inplace=True))

        # 使用注意力（或消融开关控制）的卷积块
        _pos = {"n": 0}

        def conv_dw_parallel_att(in_p, out_p, stride):
            _pos["n"] += 1
            if _pos["n"] < attn_from:
                # 浅层：不加注意力，仅用深度可分离卷积
                return conv_dw(in_p, out_p, stride)
            return nn.Sequential(
                conv_dw(in_p, out_p, stride),
                make_attn(attn, out_p, reduction=16, G=8, cbam_impl=cbam_impl,
                          residual=attn_residual, gamma_init=gamma_init,
                          single_residual=single_residual)
            )

        self.model = nn.Sequential(
            conv_bn(3, 32, 2),  # 112x112
            conv_dw_parallel_att(32, 64, 1),  # 112x112
            conv_dw_parallel_att(64, 128, 2),  # 56x56
            conv_dw_parallel_att(128, 128, 1),  # 56x56
            conv_dw_parallel_att(128, 256, 2),  # 28x28
            conv_dw_parallel_att(256, 256, 1),  # 28x28
            conv_dw_parallel_att(256, 512, 2),  # 14x14
            # 前3层使用并联注意力
            conv_dw_parallel_att(512, 512, 1),
            conv_dw_parallel_att(512, 512, 1),
            conv_dw_parallel_att(512, 512, 1),
            # 后2层只用深度可分离卷积
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw_parallel_att(512, 1024, 2),  # 7x7
            conv_dw(1024, 1024, 1),  # 最后一层不用注意力
            nn.AdaptiveAvgPool2d(1)  # 1x1
        )

        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        out_dim = num_classes - 1 if coral else num_classes
        self.fc = nn.Linear(1024, out_dim, bias=not coral)
        self.criterion = CoralLoss() if coral else LabelSmoothingCrossEntropy(smoothing=label_smoothing)

    def forward(self, x, target=None):
        x = self.model(x)
        x = x.view(x.size(0), -1)  # 展平特征
        x = self.dropout(x)
        x = self.fc(x)

        if target is not None:
            loss = self.criterion(x, target)
            return x, loss
        return x


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = MobileNetV1_ShuffleAtt(num_classes=3, label_smoothing=0.1)
    model = model.to(device)
    print(f"模型设备: {next(model.parameters()).device}")

    # 测试前向传播
    print("\n🔍 测试模型功能...")
    x = torch.randn(2, 3, 224, 224).to(device)
    target = torch.randint(0, 3, (2,)).to(device)

    # 测试不带target
    output = model(x)
    print(f"不带target输出形状: {output.shape}")

    # 测试带target
    output, loss = model(x, target)
    print(f"带target输出形状: {output.shape}, 损失值: {loss.item():.4f}")

    # 特别检查并联注意力的权重
    print("\n🔍 并联注意力权重:")
    for name, param in model.named_parameters():
        if 'alpha' in name or 'beta' in name:
            print(f"{name:50} value: {param.data.item():.4f}")