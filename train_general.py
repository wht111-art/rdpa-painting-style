"""
通用图像分类训练/评估脚本（配套 model.py 的 MobileNetV1_ShuffleAtt）

特点：
  - 自动适配任意 ImageFolder 数据集（自动读类别数）
  - 可选按类别名筛选 + 每类抽样上限
  - 分层划分为 train/val/test（默认 3:1:1，可改）
  - 训练：AdamW + CosineAnnealing + label smoothing + 早停 + AMP
  - 评估：准确率、宏/加权 F1、各类 P/R/F1、混淆矩阵
  - 输出：最佳权重、history.csv、loss/acc 曲线图、混淆矩阵图、分类报告、results.json

用法（推荐用内置预设，避免中文路径问题）：
    python train_general.py --config art
    python train_general.py --config finance
    python train_general.py --config econ

或自定义：
    python train_general.py --data <路径> --out <输出目录> --classes A,B,C \
        --max-per-class 1000 --split 3:1:1 --epochs 60 --batch-size 32 --seed 42
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MobileNetV1_ShuffleAtt, FocalLoss, CoralLoss

# 控制台可能是 GBK，强制 UTF-8 输出，避免 emoji/中文报错
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def autocast_ctx(enabled):
    """兼容新旧 torch 的 autocast。"""
    try:
        return torch.amp.autocast("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.autocast(enabled=enabled)


def prog(iterable, desc, progress):
    """progress=False 时不显示进度条，日志更干净。"""
    return tqdm(iterable, desc=desc, leave=False) if progress else iterable

# matplotlib 中文（尽力而为，失败不影响运行）
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    plt = None


ROOT = os.path.dirname(os.path.abspath(__file__))

# ---------------- 内置预设 ----------------
# 艺术：最终采用 5 类（去掉超现实主义），数据位于 data\艺术_Pandora18K_5class
ART_DATA = os.path.join(ROOT, "data", "Pandora18K_5class")
ART_CLASSES = ["09_Impressionism", "08_Realism", "14_Cubism",
               "16_AbstractArt", "02_Early_Renaissance"]

CONFIGS = {
    # 5 类（最终方案）。art 与 art5 等价，art 仅为兼容旧命令保留别名。
    "art": {
        "name": "Pandora18K",
        "data": ART_DATA,
        "classes": ART_CLASSES,
        "max_per_class": 0,
        "hflip": True,
    },
    "art5": {
        "name": "Pandora18K5",
        "data": ART_DATA,
        "classes": ART_CLASSES,
        "max_per_class": 0,
        "hflip": True,
    },
    "finance": {
        "name": "BangladeshiTaka",
        "data": os.path.join(ROOT, "数据集", "金融",
                             "Bangladeshi_Paper_Currency_Raw",
                             "Bangladeshi_Paper_Currency_Raw"),
        "classes": [],          # 空 = 全部类别
        "max_per_class": 0,
        "hflip": False,         # 现实中不存在镜像钞票，关闭水平翻转
    },
    # 金融：SEC IPO 招股书图像类型 5 分类（chart/infographic/logo/map/other）
    # 每类抽样数刻意保留轻度不均衡（约 2.2:1），用于验证类别加权 Focal Loss
    "ipo": {
        "name": "IPOImages5",
        "data": os.path.join(ROOT, "data", "金融_ipo-images_5class"),
        "classes": ["chart", "infographic", "logo", "map", "other"],
        "samples_per_class": {"chart": 1500, "infographic": 1400,
                              "logo": 1300, "map": 800, "other": 1500},
        "hflip": False,         # 图表/商标含文字，镜像翻转不符合真实分布
    },
    # 与 ipo 完全相同的 6500 张子集，已预缩放（make_ipo_cache.py），训练更快
    # 孟加拉塔卡 6 类面额（10/20/50/100/500/1000），3,545 张（按用户要求不去重）
    "bdt6": {
        "name": "BDT6",
        "data": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "cache", "bdt6_3545"),
        "classes": ["BDT_0010", "BDT_0020", "BDT_0050",
                    "BDT_0100", "BDT_0500", "BDT_1000"],
        "max_per_class": 0,
        "hflip": False,         # 现实中没有镜像钞票
    },
    # 孟加拉塔卡 6 类 · 2 倍离线旋转扩充版（每张原图 0° + 一个 ±12° 副本，共 7,090 张）
    # 必须配合 --split-file splits/bdt6_aug2_split.csv 使用，保证同一原图的副本同 split
    "bdt6_aug2": {
        "name": "BDT6Aug2",
        "data": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "cache", "bdt6_aug2"),
        "classes": ["BDT_0010", "BDT_0020", "BDT_0050",
                    "BDT_0100", "BDT_0500", "BDT_1000"],
        "max_per_class": 0,
        "hflip": False,
    },
    "ipo_cache": {
        "name": "IPOImages5",
        "data": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "cache", "ipo5_6500"),
        "classes": ["chart", "infographic", "logo", "map", "other"],
        "max_per_class": 0,
        "hflip": False,
    },
    "econ": {
        "name": "StreetViewWealth3",
        "data": os.path.join(ROOT, "数据集", "经济", "29851514", "StreetViewWealth_5class"),
        # 原 5 档有序打分，相邻档边界模糊（中间三类互相混淆）→ 合并为 3 档
        "merge": {
            "低(0-4)": ["01_极低(0-2)", "02_较低(2-4)"],
            "中(4-6)": ["03_中等(4-6)"],
            "高(6-10)": ["04_较高(6-8)", "05_很高(8-10)"],
        },
        "classes": [],
        "max_per_class": 1700,   # 三类各约 7k/5k/7k，抽样到各 1700 保持均衡
        "hflip": True,
    },
}


# ---------------- 工具 ----------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_split(targets, ratios, seed):
    """分层划分，返回 train/val/test 的下标列表"""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for i, t in enumerate(targets):
        by_class[t].append(i)
    tr, va, te = [], [], []
    for _c, idxs in by_class.items():
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = int(round(n * ratios[0]))
        n_va = int(round(n * ratios[1]))
        tr += idxs[:n_tr]
        va += idxs[n_tr:n_tr + n_va]
        te += idxs[n_tr + n_va:]
    rng.shuffle(tr); rng.shuffle(va); rng.shuffle(te)
    return tr, va, te


def predict_logits(out, coral=False):
    """CORAL 用 rank 预测；普通分类用 argmax。"""
    if coral:
        return (torch.sigmoid(out.float()) > 0.5).sum(1)
    return out.argmax(1)


class IndexedDS(torch.utils.data.Dataset):
    """按给定的下标列表访问 (path, target)，用于分层划分后的子集。"""

    def __init__(self, paths, targets, idxs, tf):
        self.paths, self.targets, self.idxs, self.tf = paths, targets, idxs, tf

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        i = self.idxs[k]
        from PIL import Image
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.targets[i]


def load_mobilenetv1_pretrained(model, verbose=True):
    """把 timm 的 MobileNetV1 ImageNet 权重载入自定义骨干。

    只覆盖卷积/BN 部分；注意力模块与分类头保持随机初始化。
    （torchvision 无 MobileNetV1 预训练，故用 timm。）
    """
    import timm
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    tv = timm.create_model("mobilenetv1_100.ra4_e3600_r224_in1k",
                           pretrained=True, num_classes=0)

    def copy_bn(dst, src):
        dst.weight.data.copy_(src.weight.data)
        dst.bias.data.copy_(src.bias.data)
        dst.running_mean.copy_(src.running_mean)
        dst.running_var.copy_(src.running_var)
        dst.num_batches_tracked.copy_(src.num_batches_tracked)

    units = [u for stage in tv.blocks for u in stage]
    sm = model.model

    # stem: conv_bn(3,32,2)
    sm[0][0].weight.data.copy_(tv.conv_stem.weight.data)
    copy_bn(sm[0][1], tv.bn1)

    n = 0
    for j, unit in enumerate(units, start=1):
        blk = sm[j]
        cd = blk[0] if len(blk) == 2 else blk     # 有注意力时为 Sequential(conv_dw, attn)
        cd[0].weight.data.copy_(unit.conv_dw.weight.data)
        copy_bn(cd[1], unit.bn1)
        cd[3].weight.data.copy_(unit.conv_pw.weight.data)
        copy_bn(cd[4], unit.bn2)
        n += 1

    if verbose:
        print(f"✅ 已载入 ImageNet 预训练权重：stem + {n} 个深度可分离卷积块"
              f"（注意力模块与分类头仍为随机初始化）")
    return model


def build_transforms(hflip=True, crop_min=0.6, eval_resize=None, img_size=224,
                     rotation=10, affine=0.0, perspective=0.0, blur=0.0,
                     erase_p=0.25, jitter=0.3):
    """训练增强。

    rotation/affine/perspective/blur 用于扩大有效数据量（离线扩充之外的首选）：
      - rotation:    随机旋转角度，如 20 表示 ±20°
      - affine:      随机仿射的平移/缩放比例，如 0.05；设置后旋转也并入 RandomAffine
      - perspective: 随机透视畸变强度（0~1），模拟拍摄角度
      - blur:        高斯模糊的触发概率（0~1），模拟对焦不准/低质量照片
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if eval_resize is None:
        eval_resize = img_size
    ops = [
        transforms.RandomResizedCrop(img_size, scale=(crop_min, 1.0)),
    ]
    if hflip:
        ops.append(transforms.RandomHorizontalFlip())

    # 几何增强：仿射（含旋转+平移+缩放+剪切）优先于单独旋转
    if affine and affine > 0:
        ops.append(transforms.RandomAffine(
            degrees=rotation,
            translate=(affine, affine),
            scale=(1.0 - affine, 1.0 + affine),
            shear=(-affine * 20.0, affine * 20.0),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ))
    elif rotation and rotation > 0:
        ops.append(transforms.RandomRotation(rotation))
    if perspective and perspective > 0:
        ops.append(transforms.RandomPerspective(distortion_scale=perspective, p=0.3))

    ops.append(transforms.ColorJitter(brightness=jitter, contrast=jitter,
                                      saturation=jitter))
    if blur and blur > 0:
        ops.append(transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=blur))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
    if erase_p and erase_p > 0:
        ops.append(transforms.RandomErasing(p=erase_p))  # 随机遮挡，缓解过拟合
    train_tf = transforms.Compose(ops)
    eval_tf = transforms.Compose([
        transforms.Resize(eval_resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def mixup_batch(x, y, alpha):
    """MixUp：返回混合后的输入、两套标签和 lam 权重。"""
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


class ModelEMA:
    """权重的指数移动平均（EMA）。用滑动平均权重做验证/测试，通常更稳更准。

    注意：BatchNorm 的 running_mean/var 等 buffer **必须直接复制**，不能做 EMA。
    否则会出现"权重已训练、BN 统计量还停留在初始值(0,1)"的错配，输出完全错乱。
    """

    def __init__(self, model, decay=0.999):
        import copy
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.buffer_names = {n for n, _ in self.ema.named_buffers()}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        ema_sd = self.ema.state_dict()
        for k, m in model.state_dict().items():
            e = ema_sd[k]
            if k in self.buffer_names or not e.dtype.is_floating_point:
                e.copy_(m)                      # BN 统计量等 buffer：直接复制
            else:
                e.mul_(d).add_(m.detach(), alpha=1.0 - d)


def build_tta_transforms(hflip, scales=(224, 240, 256)):
    """TTA 各视图的变换：多尺度 Resize(+CenterCrop)，可选水平翻转。

    必须在**原始 PIL 图像**上做，才能保持宽高比与标准评测一致
    （Resize(s) 只缩较短边，不改变比例）。
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    tfs = []
    for s in scales:
        tfs.append(transforms.Compose([
            transforms.Resize(s), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(mean, std)]))
    if hflip:
        for s in scales:
            tfs.append(transforms.Compose([
                transforms.Resize(s), transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(), transforms.Normalize(mean, std)]))
    return tfs


class IndexedDSRaw(torch.utils.data.Dataset):
    """返回原始 PIL 图像 + 标签，供 TTA 在循环内施加多种变换。"""

    def __init__(self, paths, targets, idxs):
        self.paths, self.targets, self.idxs = paths, targets, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        i = self.idxs[k]
        from PIL import Image
        return Image.open(self.paths[i]).convert("RGB"), self.targets[i]


def raw_collate(batch):
    imgs, ys = zip(*batch)
    return list(imgs), torch.tensor(ys)


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS.keys()), default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--split-dir", default=None,
                    help="预划分目录（含 train/val/test 三个 ImageFolder）；提供后跳过随机划分")
    ap.add_argument("--out", default=None)
    ap.add_argument("--classes", default=None, help="逗号分隔；空=全部")
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--split", default="3:1:1", help="train:val:test，如 3:1:1")
    ap.add_argument("--split-file", default=None,
                    help="固定划分 CSV（列 path,split），优先于 --split；"
                         "path 可为相对数据根目录的路径")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=None,
                    help="差分学习率：预训练骨干的 lr（默认与 --lr 相同）")
    ap.add_argument("--freeze-epochs", type=int, default=0,
                    help="warm-up：前 N 轮冻结骨干，只训练注意力/分类头；之后解冻并用 lr-backbone 微调")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--class-weights", action="store_true", help="按类频加权损失")
    ap.add_argument("--loss", default="ls", choices=["ce", "ls", "focal", "coral"],
                    help="损失函数：ce=普通交叉熵, ls=标签平滑交叉熵(默认), focal=Focal Loss, coral=CORAL序数回归")
    ap.add_argument("--focal-gamma", type=float, default=2.0, help="Focal Loss 的 gamma")
    ap.add_argument("--focal-ls", type=float, default=0.0,
                    help="Focal Loss 的标签平滑系数（默认 0）")
    ap.add_argument("--focal-alpha", action="store_true",
                    help="Focal Loss 使用按类频的 alpha（缓解类别不平衡）")
    ap.add_argument("--per-class-samples", default=None,
                    help='按类别指定抽样数，如 "chart=1300,map=600"（覆盖预设）')
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--progress", action="store_true", help="显示进度条（日志会较乱）")
    ap.add_argument("--attn", default="full", choices=["full", "channel", "cbam", "shuffle", "none"],
                    help="注意力消融：full/channel/cbam/shuffle/none")
    ap.add_argument("--cbam-impl", default="original", choices=["original", "simple"],
                    help="CBAM 实现：original=平均+最大池化/7×7；simple=早期仅平均池化/3×3")
    ap.add_argument("--dropout", type=float, default=0.5, help="分类头前 Dropout")
    ap.add_argument("--mixup", type=float, default=0.2, help="MixUp alpha，0=关闭")
    ap.add_argument("--no-hflip", action="store_true", help="关闭水平翻转增强")
    ap.add_argument("--tag", default="", help="输出目录后缀（消融实验用）")
    ap.add_argument("--gamma-init", type=float, default=0.0,
                    help="残差注意力的门控初始值（0=恒等初始化）")
    ap.add_argument("--no-attn-residual", dest="attn_residual", action="store_false",
                    help="关闭残差门控，直接使用 alpha*SA+beta*CBAM 的融合输出")
    ap.add_argument("--single-residual", action="store_true",
                    help="单分支（shuffle/cbam）也使用残差门控；默认关闭")
    ap.add_argument("--attn-from", type=int, default=1,
                    help="从前第几个注意力位置开始加注意力（1起；>1 表示跳过浅层）")
    ap.add_argument("--img-size", type=int, default=224, help="输入分辨率（默认224）")
    ap.add_argument("--eval-resize", type=int, default=None,
                    help="评测短边缩放尺寸。默认224；对非方形图像，256会裁剪过狠导致低估")
    ap.add_argument("--crop-min", type=float, default=0.6,
                    help="RandomResizedCrop 的最小面积比例（越小裁剪越激进）")
    ap.add_argument("--rotation", type=float, default=10,
                    help="随机旋转角度（±度），默认 10；建议钞票用 15~20")
    ap.add_argument("--affine", type=float, default=0.0,
                    help="随机仿射平移/缩放比例，如 0.05；设置后包含旋转")
    ap.add_argument("--perspective", type=float, default=0.0,
                    help="随机透视畸变强度（0~1），如 0.2；模拟拍摄角度")
    ap.add_argument("--blur", type=float, default=0.0,
                    help="高斯模糊触发概率（0~1），如 0.15；模拟对焦不准")
    ap.add_argument("--erase-p", type=float, default=0.25,
                    help="RandomErasing 概率，默认 0.25")
    ap.add_argument("--jitter", type=float, default=0.3,
                    help="ColorJitter 的亮度/对比度/饱和度强度，默认 0.3")
    ap.add_argument("--pretrained", action="store_true",
                    help="载入 ImageNet 预训练的 MobileNetV1 骨干权重")
    ap.add_argument("--ema", action="store_true", help="启用权重指数移动平均")
    ap.add_argument("--ema-decay", type=float, default=0.99,
                    help="EMA 衰减；训练轮数少时应取 0.99 左右，0.999 对 40 轮太慢")
    ap.add_argument("--tta", action="store_true", help="测试时增强（多尺度+可选翻转）")
    args = ap.parse_args()

    # 合并预设
    cfg = dict(CONFIGS.get(args.config, {"name": "custom", "data": None, "classes": [], "max_per_class": 0}))
    if args.data:
        cfg["data"] = args.data
    if args.classes is not None:
        cfg["classes"] = [c for c in args.classes.split(",") if c]
    if args.max_per_class is not None:
        cfg["max_per_class"] = args.max_per_class
    if args.per_class_samples:
        spc = {}
        for item in args.per_class_samples.split(","):
            k, v = item.split("=")
            spc[k.strip()] = int(v)
        cfg["samples_per_class"] = spc

    hflip = cfg.get("hflip", True) and not args.no_hflip
    name = cfg["name"]
    run_name = name + (f"_{args.tag}" if args.tag else "")
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", run_name)
    os.makedirs(out_dir, exist_ok=True)

    if args.split_dir:
        if not all(os.path.isdir(os.path.join(args.split_dir, s)) for s in ("train", "val", "test")):
            print(f"❌ split_dir 必须包含 train/val/test: {args.split_dir}")
            return
    elif not cfg["data"] or not os.path.isdir(cfg["data"]):
        print(f"❌ 数据路径无效: {cfg['data']}")
        return

    ratios = [float(x) for x in args.split.split(":")]
    ratios = [r / sum(ratios) for r in ratios]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(args.seed)
    print("=" * 70)
    print(f"实验: {name}")
    print(f"数据: {args.split_dir or cfg['data']}")
    print(f"设备: {device} | 划分: {args.split} | seed: {args.seed}")
    print(f"输出: {out_dir}")
    print("=" * 70, flush=True)

    if args.split_dir:
        # ---- 预划分目录：train/val/test 直接加载 ----
        tr_ds = datasets.ImageFolder(os.path.join(args.split_dir, "train"))
        va_ds = datasets.ImageFolder(os.path.join(args.split_dir, "val"))
        te_ds = datasets.ImageFolder(os.path.join(args.split_dir, "test"))
        if not (tr_ds.classes == va_ds.classes == te_ds.classes):
            print("❌ train/val/test 的类别不一致")
            print(f"  train: {tr_ds.classes}")
            print(f"  val:   {va_ds.classes}")
            print(f"  test:  {te_ds.classes}")
            return
        keep = list(tr_ds.classes)
        n_cls = len(keep)
        paths = ([p for p, _ in tr_ds.samples] +
                 [p for p, _ in va_ds.samples] +
                 [p for p, _ in te_ds.samples])
        targets = ([t for _, t in tr_ds.samples] +
                   [t for _, t in va_ds.samples] +
                   [t for _, t in te_ds.samples])
        n_tr, n_va = len(tr_ds), len(va_ds)
        tr_idx = list(range(n_tr))
        va_idx = list(range(n_tr, n_tr + n_va))
        te_idx = list(range(n_tr + n_va, len(paths)))
        samples = list(zip(paths, targets))
        print(f"类别({n_cls}): {keep}")
        print(f"预划分样本: {len(samples)}")
        print(f"划分: train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}")
    else:
        # ---- 加载 + 筛选/合并 ----
        full = datasets.ImageFolder(cfg["data"])
        # 固定文件顺序，保证同一 seed 下多次运行（消融/多 seed）使用完全相同的划分
        _paired = sorted(zip(full.samples, full.targets), key=lambda x: x[0][0])
        full.samples = [p for p, _ in _paired]
        full.targets = [t for _, t in _paired]
        all_classes = full.classes

        merge = cfg.get("merge")
        if merge:
            # 把多个原始类别合并成一个新类别（如有序标签降档）
            keep = list(merge.keys())
            old2new = {}
            for new_label, olds in merge.items():
                for o in olds:
                    old2new[o] = new_label
            miss = [o for o in old2new if o not in all_classes]
            if miss:
                print(f"⚠️ 待合并类别不存在: {miss}")
            samples = [(p, keep.index(old2new[all_classes[t]]))
                       for p, t in full.samples if all_classes[t] in old2new]
        else:
            keep = cfg["classes"] or all_classes
            for c in keep:
                if c not in all_classes:
                    print(f"⚠️ 类别不存在，已忽略: {c}")
            keep = [c for c in all_classes if c in keep]
            if not keep:
                print("❌ 没有可用类别")
                return
            keep_idx = {all_classes.index(c): i for i, c in enumerate(keep)}
            samples = [(p, keep_idx[t]) for p, t in full.samples if t in keep_idx]

        if not samples:
            print("❌ 没有可用样本")
            return
        print(f"类别({len(keep)}): {keep}")
        print(f"筛选后样本: {len(samples)}")

        # 每类抽样（samples_per_class 可逐类指定，优先于统一上限 max_per_class）
        spc = cfg.get("samples_per_class")
        if spc:
            rng = random.Random(args.seed)
            by_cls = defaultdict(list)
            for p, t in samples:
                by_cls[t].append((p, t))
            picked = []
            detail = []
            for t in sorted(by_cls):
                items = by_cls[t]
                rng.shuffle(items)
                cap = spc.get(keep[t])
                if cap:
                    items = items[:cap]
                picked += items
                detail.append(f"{keep[t]}={len(items)}")
            samples = picked
            print(f"按类抽样 {'/'.join(detail)} → 实际 {len(samples)} 张")
        elif cfg["max_per_class"] and cfg["max_per_class"] > 0:
            rng = random.Random(args.seed)
            by_cls = defaultdict(list)
            for p, t in samples:
                by_cls[t].append((p, t))
            samples = []
            for t, items in by_cls.items():
                rng.shuffle(items)
                samples += items[:cfg["max_per_class"]]
            print(f"每类抽样上限 {cfg['max_per_class']} → 实际 {len(samples)} 张")

        paths = [p for p, _ in samples]
        targets = [t for _, t in samples]
        n_cls = len(keep)

        # ---- 划分 ----
        if args.split_file:
            import csv as _csv
            split_of = {}
            with open(args.split_file, encoding="utf-8-sig") as f:
                for row in _csv.DictReader(f):
                    p = row["path"]
                    if not os.path.isabs(p):
                        p = os.path.join(cfg["data"], p)
                    split_of[os.path.normcase(os.path.abspath(p))] = \
                        row["split"].strip().lower()
            tr_idx, va_idx, te_idx = [], [], []
            missing = 0
            for i, p in enumerate(paths):
                s = split_of.get(os.path.normcase(os.path.abspath(p)))
                if s == "train":
                    tr_idx.append(i)
                elif s == "val":
                    va_idx.append(i)
                elif s == "test":
                    te_idx.append(i)
                else:
                    missing += 1
            if missing:
                print(f"⚠️ {missing} 张图片不在 split 文件中，已忽略")
            used = set(tr_idx) | set(va_idx) | set(te_idx)
            extra = len(split_of) - len(used)
            if extra > 0:
                print(f"⚠️ split 文件中有 {extra} 条未匹配到数据集图片")
            print(f"使用固定划分: {args.split_file}")
        else:
            tr_idx, va_idx, te_idx = stratified_split(targets, ratios, args.seed)
        print(f"划分: train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}")

    # ---- 数据集 ----
    train_tf, eval_tf = build_transforms(hflip=hflip, crop_min=args.crop_min,
                                         eval_resize=args.eval_resize,
                                         img_size=args.img_size,
                                         rotation=args.rotation, affine=args.affine,
                                         perspective=args.perspective, blur=args.blur,
                                         erase_p=args.erase_p, jitter=args.jitter)
    print(f"增强: hflip={hflip} crop_min={args.crop_min} rot=±{args.rotation} "
          f"affine={args.affine} persp={args.perspective} blur={args.blur} "
          f"erase={args.erase_p} jitter={args.jitter} mixup={args.mixup} "
          f"dropout={args.dropout} attn={args.attn} from={args.attn_from} "
          f"ema={args.ema} tta={args.tta} cw={args.class_weights}")

    ds_tr = IndexedDS(paths, targets, tr_idx, train_tf)
    ds_va = IndexedDS(paths, targets, va_idx, eval_tf)
    ds_te = IndexedDS(paths, targets, te_idx, eval_tf)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False,
                       num_workers=args.num_workers, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False,
                       num_workers=args.num_workers, pin_memory=True)
    # 「干净」训练子集：不做 MixUp/增强，用于得到常规形态的训练曲线
    probe_n = min(600, len(tr_idx))
    ds_probe = IndexedDS(paths, targets, tr_idx[:probe_n], eval_tf)
    dl_probe = DataLoader(ds_probe, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True)

    # ---- 模型 ----
    model = MobileNetV1_ShuffleAtt(num_classes=n_cls, label_smoothing=0.1,
                                   attn=args.attn, dropout=args.dropout,
                                   attn_from=args.attn_from, gamma_init=args.gamma_init,
                                   cbam_impl=args.cbam_impl,
                                   attn_residual=args.attn_residual,
                                   single_residual=args.single_residual,
                                   coral=(args.loss == "coral")).to(device)
    if args.pretrained:
        model = load_mobilenetv1_pretrained(model)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_param:,} (attn={args.attn}, dropout={args.dropout}, "
          f"attn_from={args.attn_from}, single_residual={args.single_residual}, "
          f"pretrained={args.pretrained})")

    cnt = np.bincount([targets[i] for i in tr_idx], minlength=n_cls)
    class_w = len(tr_idx) / (n_cls * np.maximum(cnt, 1))
    if args.loss == "coral":
        criterion = CoralLoss().to(device)
        print("损失函数: CORAL (BCE, K-1 rank outputs)")
    elif args.loss == "focal":
        alpha = class_w if (args.focal_alpha or args.class_weights) else None
        if alpha is not None:
            print(f"Focal alpha(按类频): {[round(float(x), 3) for x in alpha]} "
                  f"| 训练样本数: {cnt.tolist()}")
        criterion = FocalLoss(gamma=args.focal_gamma, alpha=alpha,
                              label_smoothing=args.focal_ls).to(device)
        print(f"损失函数: Focal(gamma={args.focal_gamma}, alpha={'on' if alpha is not None else 'off'}, "
              f"ls={args.focal_ls})")
    elif args.class_weights:
        w = torch.tensor(class_w, dtype=torch.float32).to(device)
        print(f"类别权重: {[round(x,2) for x in w.tolist()]}")
        criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)
        print(f"损失函数: 类别加权 CE (ls={args.label_smoothing})")
    elif args.loss == "ls":
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        print(f"损失函数: 标签平滑 CE (ls={args.label_smoothing})")
    else:
        criterion = nn.CrossEntropyLoss()
        print("损失函数: 普通 CE")

    # 差分学习率：预训练骨干用小 lr，新增模块（注意力/分类头）用大 lr
    bb, attn, head = [], [], []
    if args.freeze_epochs > 0 and args.lr_backbone is None:
        print("❌ --freeze-epochs 需要同时提供 --lr-backbone")
        return
    if args.lr_backbone is not None:
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in n for k in ("shuffle_att", "cbam", "alpha", "beta", "gamma")):
                attn.append(p)
            elif n.startswith("fc"):
                head.append(p)
            else:
                bb.append(p)
        groups = [{"params": bb, "lr": args.lr_backbone}]
        if attn:
            groups.append({"params": attn, "lr": args.lr})
        if head:
            groups.append({"params": head, "lr": args.lr})
        optimizer = optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
        print(f"差分学习率: 骨干 {args.lr_backbone:.1e} ({sum(p.numel() for p in bb):,} 参数) | "
              f"注意力/头 {args.lr:.1e} ({sum(p.numel() for p in attn+head):,} 参数)")
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = (device.type == "cuda") and not args.no_amp
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema else None
    eval_model = ema.ema if ema is not None else model
    if ema is not None:
        print(f"EMA 已启用 (decay={args.ema_decay})")

    # ---- 训练 ----
    history = []
    best_acc, best_epoch, no_improve = 0.0, 0, 0
    ckpt_path = os.path.join(out_dir, "best_model.pth")
    t0 = time.time()
    if args.freeze_epochs > 0 and len(optimizer.param_groups) > 1:
        optimizer.param_groups[0]["lr"] = 0.0
        print(f"🔥 Warm-up: 前 {args.freeze_epochs} 轮冻结骨干，之后解冻", flush=True)

    for epoch in range(args.epochs):
        model.train()
        if args.freeze_epochs > 0:
            if epoch < args.freeze_epochs:
                for p in bb:
                    p.requires_grad = False
                for m in model.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
            elif epoch == args.freeze_epochs:
                for p in bb:
                    p.requires_grad = True
                print(f"🔓 骨干解冻（epoch {epoch+1}）", flush=True)
        lr_epoch = optimizer.param_groups[0]["lr"]
        tl, tc, tt = 0.0, 0, 0
        for x, y in prog(dl_tr, f"Epoch {epoch+1}/{args.epochs}", args.progress):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if args.mixup and args.mixup > 0:
                xm, ya, yb, lam = mixup_batch(x, y, args.mixup)
                with autocast_ctx(use_amp):
                    out = model(xm)
                    loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
            else:
                with autocast_ctx(use_amp):
                    out = model(x)
                    loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            # 准确率用未混合的标签 y 统计（MixUp 正确率仅作参考，偏低属正常）
            tl += loss.item(); tc += (predict_logits(out, args.loss == "coral") == y).sum().item(); tt += y.size(0)

        scheduler.step()
        if args.freeze_epochs > 0 and len(optimizer.param_groups) > 1:
            if (epoch + 1) < args.freeze_epochs:
                optimizer.param_groups[0]["lr"] = 0.0
            else:
                factor = optimizer.param_groups[1]["lr"] / args.lr
                optimizer.param_groups[0]["lr"] = args.lr_backbone * factor
        tr_loss, tr_acc = tl / len(dl_tr), 100 * tc / tt

        eval_model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with autocast_ctx(use_amp):
                    out = eval_model(x)
                    loss = criterion(out, y)
                vl += loss.item(); vc += (predict_logits(out, args.loss == "coral") == y).sum().item(); vt += y.size(0)
        va_loss, va_acc = vl / len(dl_va), 100 * vc / vt

        # 干净训练准确率（无 MixUp/增强，用于常规形态的训练曲线）
        pc, pt = 0, 0
        with torch.no_grad():
            for x, y in dl_probe:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with autocast_ctx(use_amp):
                    out = eval_model(x)
                pc += (predict_logits(out, args.loss == "coral") == y).sum().item(); pt += y.size(0)
        tr_acc_clean = 100 * pc / pt

        lr_now = lr_epoch

        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "train_acc": tr_acc,
                        "train_acc_clean": tr_acc_clean,
                        "val_loss": va_loss, "val_acc": va_acc, "lr": lr_now})
        print(f"Epoch {epoch+1:3d} | train {tr_loss:.4f}/{tr_acc:.2f}% (clean {tr_acc_clean:.2f}%) | "
              f"val {va_loss:.4f}/{va_acc:.2f}% | lr {lr_now:.2e}", flush=True)

        if va_acc > best_acc:
            best_acc, best_epoch, no_improve = va_acc, epoch + 1, 0
            torch.save({"model_state": eval_model.state_dict(),
                        "classes": keep, "epoch": epoch + 1, "val_acc": va_acc},
                       ckpt_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"⏹ 早停于 epoch {epoch+1}（{args.patience} 轮无提升）", flush=True)
                break

    train_time = time.time() - t0
    print(f"\n训练完成: 用时 {train_time/60:.1f} 分钟, 最佳验证准确率 {best_acc:.2f}% (epoch {best_epoch})")

    # ---- 测试 ----
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        if args.tta:
            tta_tfs = build_tta_transforms(hflip)
            print(f"测试时增强(TTA)：{len(tta_tfs)} 个视图"
                  + ("（含水平翻转）" if hflip else "（仅多尺度）"))
            dl_raw = DataLoader(IndexedDSRaw(paths, targets, te_idx),
                                batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, collate_fn=raw_collate)
            for imgs, y in prog(dl_raw, "测试(TTA)", args.progress):
                probs = []
                for tf in tta_tfs:
                    batch = torch.stack([tf(im) for im in imgs]).to(device)
                    with autocast_ctx(use_amp):
                        logits = model(batch)
                    if args.loss == "coral":
                        probs.append(torch.sigmoid(logits.float()))
                    else:
                        probs.append(torch.softmax(logits, dim=1))
                out = torch.stack(probs, 0).mean(0)
                if args.loss == "coral":
                    ps += (out > 0.5).sum(1).cpu().tolist()
                else:
                    ps += out.argmax(1).cpu().tolist()
                ys += y.tolist()
        else:
            for x, y in prog(dl_te, "测试", args.progress):
                x = x.to(device)
                with autocast_ctx(use_amp):
                    out = model(x)
                ps += predict_logits(out, args.loss == "coral").cpu().tolist()
                ys += y.tolist()

    from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                                 confusion_matrix, classification_report)
    acc = accuracy_score(ys, ps)
    macro_f1 = f1_score(ys, ps, average="macro")
    weighted_f1 = f1_score(ys, ps, average="weighted")
    p, r, f1, sup = precision_recall_fscore_support(ys, ps, labels=list(range(n_cls)), zero_division=0)

    report = classification_report(ys, ps, target_names=keep, digits=4, zero_division=0)
    print("\n" + "=" * 70)
    print(f"测试集结果  准确率={acc*100:.2f}%  宏F1={macro_f1*100:.2f}%  加权F1={weighted_f1*100:.2f}%")
    print("=" * 70)
    print(report)

    # ---- 保存产物 ----
    with open(os.path.join(out_dir, "history.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)

    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"数据集: {name}\n类别: {keep}\n"
                f"划分: {args.split}  seed={args.seed}\n"
                f"参数量: {n_param:,}\n训练用时: {train_time/60:.1f} min\n\n")
        f.write(f"准确率={acc*100:.2f}%  宏F1={macro_f1*100:.2f}%  加权F1={weighted_f1*100:.2f}%\n\n")
        f.write(report)

    results = {
        "name": run_name, "classes": keep, "n_classes": n_cls,
        "attn": args.attn, "attn_from": args.attn_from, "cbam_impl": args.cbam_impl,
        "freeze_epochs": args.freeze_epochs,
        "dropout": args.dropout, "mixup": args.mixup, "hflip": hflip,
        "rotation": args.rotation, "affine": args.affine,
        "perspective": args.perspective, "blur": args.blur,
        "erase_p": args.erase_p, "jitter": args.jitter,
        "ema": args.ema, "tta": args.tta, "crop_min": args.crop_min,
        "pretrained": args.pretrained, "img_size": args.img_size,
        "label_smoothing": args.label_smoothing,
        "loss": args.loss, "focal_gamma": args.focal_gamma,
        "focal_alpha": bool(args.focal_alpha or args.class_weights) if args.loss == "focal" else False,
        "focal_ls": args.focal_ls,
        "attn_residual": args.attn_residual, "gamma_init": args.gamma_init,
        "single_residual": args.single_residual,
        "samples_per_class": cfg.get("samples_per_class"),
        "eval_resize": args.eval_resize,
        "class_weights": args.class_weights,
        "n_total": len(samples), "n_train": len(tr_idx), "n_val": len(va_idx), "n_test": len(te_idx),
        "split": args.split, "split_file": args.split_file, "seed": args.seed, "params": n_param,
        "epochs_run": len(history), "best_epoch": best_epoch, "best_val_acc": best_acc,
        "test_acc": acc * 100, "macro_f1": macro_f1 * 100, "weighted_f1": weighted_f1 * 100,
        "per_class": {keep[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                "f1": float(f1[i]), "support": int(sup[i])} for i in range(n_cls)},
        "train_time_min": train_time / 60,
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---- 画图 ----
    if plt is not None:
        ep = [h["epoch"] for h in history]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(ep, [h.get("train_acc_clean", h["train_acc"]) for h in history],
                   label="train")
        ax[0].plot(ep, [h["val_acc"] for h in history], label="val")
        ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("%")
        ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].plot(ep, [h["train_loss"] for h in history], label="train")
        ax[1].plot(ep, [h["val_loss"] for h in history], label="val")
        ax[1].set_title("Loss"); ax[1].set_xlabel("epoch")
        ax[1].legend(); ax[1].grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "curves.png"), dpi=150)
        plt.close()

        cm = confusion_matrix(ys, ps, labels=list(range(n_cls)))
        fig, ax = plt.subplots(figsize=(max(6, n_cls * 0.5), max(5, n_cls * 0.45)))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n_cls)); ax.set_yticks(range(n_cls))
        ax.set_xticklabels(keep, rotation=90, fontsize=8)
        ax.set_yticklabels(keep, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix - {name} (acc={acc*100:.2f}%)")
        plt.colorbar(im)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
        plt.close()

    print(f"\n✅ 产物已保存到: {out_dir}")
    print("   best_model.pth / history.csv / curves.png / confusion_matrix.png / "
          "classification_report.txt / results.json")


if __name__ == "__main__":
    main()
