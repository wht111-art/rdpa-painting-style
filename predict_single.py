# -*- coding: utf-8 -*-
"""单张/多张图片推理，并生成论文用预测图。

示例：
    # 单张：输出预测图 + 终端 top-k
    python predict_single.py --run pre100_branch_full --image art_split/test/09_Impressionism/xxx.jpg --out fig_pred.png

    # 一个目录：生成 2x3 的预测网格
    python predict_single.py --run pre100_branch_full --image art_split/test --max-images 6 --cols 3 --out fig_grid.png

说明：
    - 输入预处理与评测脚本一致：Resize(s) + CenterCrop(s)，s 取 results.json 的 img_size（预训练 320，从头 224）。
    - 自动识别 attn / cbam_impl / attn_residual / single_residual，兼容历史 checkpoint。
    - 类别名默认显示中文；加 --en 显示原始英文类名。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MobileNetV1_ShuffleAtt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# 5 类 + 18 类中文名；未收录的类名直接显示英文
CN_NAMES = {
    "01_Byzantin_Iconography": "拜占庭圣像画",
    "02_Early_Renaissance": "早期文艺复兴",
    "03_Northern_Renaissance": "北方文艺复兴",
    "04_High_Renaissance": "盛期文艺复兴",
    "05_Baroque": "巴洛克",
    "06_Rococo": "洛可可",
    "07_Romanticism": "浪漫主义",
    "08_Realism": "现实主义",
    "09_Impressionism": "印象派",
    "10_Post_Impressionism": "后印象派",
    "11_Expressionism": "表现主义",
    "12_Symbolism": "象征主义",
    "13_Fauvism": "野兽派",
    "14_Cubism": "立体主义",
    "15_Surrealism": "超现实主义",
    "16_AbstractArt": "抽象艺术",
    "17_NaiveArt": "稚拙艺术",
    "18_PopArt": "波普艺术",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_model(run: str, device: torch.device):
    base = Path("runs") / run
    res_path = base / "results.json"
    ckpt_path = base / "best_model.pth"
    if not res_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"找不到 {res_path} 或 {ckpt_path}")

    res = json.load(open(res_path, encoding="utf-8"))
    ck = torch.load(ckpt_path, map_location=device)
    sd = ck["model_state"]

    attn = res.get("attn", "full")
    attn_residual = any(k.endswith(".gamma") for k in sd)
    single_residual = bool(res.get("single_residual", False))
    if attn in ("shuffle", "cbam") and attn_residual:
        single_residual = True
    cbam_impl = res.get("cbam_impl")
    if not cbam_impl:
        cbam_impl = "simple" if any("channel_att" in k for k in sd) else "original"

    model = MobileNetV1_ShuffleAtt(
        num_classes=res["n_classes"],
        attn=attn,
        dropout=res.get("dropout", 0.5),
        attn_from=res.get("attn_from", 1),
        cbam_impl=cbam_impl,
        attn_residual=attn_residual,
        single_residual=single_residual,
    ).to(device)
    model.load_state_dict(sd)
    model.eval()

    img_size = res.get("img_size") or 224
    return model, res, img_size


def build_tf(img_size: int):
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


@torch.no_grad()
def predict(model, image_path, tf, device, topk=5):
    im = Image.open(image_path).convert("RGB")
    x = tf(im).unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].cpu()
    k = min(topk, probs.numel())
    vals, idx = torch.topk(probs, k)
    return im, [(int(i), float(v)) for i, v in zip(idx, vals)]


def display_name(name, en=False):
    return name if en else CN_NAMES.get(name, name)


def true_name_from_path(path, classes):
    parent = Path(path).parent.name
    return parent if parent in classes else None


def draw_single(im, preds, classes, true_name, out_path, en=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    top_idx, top_p = preds[0]
    pred_name = display_name(classes[top_idx], en)
    title = f"预测：{pred_name}  ({top_p * 100:.1f}%)"
    if true_name:
        title += f"  |  真实：{display_name(true_name, en)}"

    fig, (ax_img, ax_bar) = plt.subplots(
        1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    ax_img.imshow(im)
    ax_img.axis("off")
    ax_img.set_title(title, fontsize=12, pad=10)

    names = [display_name(classes[i], en) for i, _ in preds][::-1]
    vals = [p * 100 for _, p in preds][::-1]
    bars = ax_bar.barh(names, vals, color="#4C72B0")
    bars[-1].set_color("#C44E52")
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xlabel("置信度 / %")
    ax_bar.set_title(f"Top-{len(preds)} 预测", fontsize=12)
    for b, v in zip(bars, vals):
        # 长条把数值写在条内，短条写在条外，避免右侧被裁掉
        if v >= 15:
            ax_bar.text(v - 2, b.get_y() + b.get_height() / 2,
                        f"{v:.1f}", va="center", ha="right",
                        fontsize=9, color="white")
        else:
            ax_bar.text(v + 1, b.get_y() + b.get_height() / 2,
                        f"{v:.1f}", va="center", ha="left", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_grid(items, classes, out_path, cols=3, en=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    n = len(items)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.9 * rows))
    axes = [axes] if n == 1 else list(axes.ravel())

    for ax in axes:
        ax.axis("off")

    for ax, (im, preds, true_name) in zip(axes, items):
        idx, p = preds[0]
        pred_name = display_name(classes[idx], en)
        title = f"{pred_name} ({p * 100:.1f}%)"
        if true_name:
            mark = "✓" if true_name == classes[idx] else "✗"
            title = f"{mark} {title}"
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(title, fontsize=10, pad=4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="runs/ 下的 run 名，如 pre100_branch_full")
    ap.add_argument("--image", required=True,
                    help="单张图片或图片目录，如 art_split/test/09_Impressionism/xxx.jpg")
    ap.add_argument("--out", default=None, help="输出 PNG；默认 pred_<name>.png")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--cols", type=int, default=3, help="目录模式下的列数")
    ap.add_argument("--max-images", type=int, default=6, help="目录模式最多取几张")
    ap.add_argument("--en", action="store_true", help="类别名显示英文")
    ap.add_argument("--img-size", type=int, default=None, help="覆盖 results.json 的 img_size")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, res, img_size = load_model(args.run, device)
    if args.img_size:
        img_size = args.img_size
    tf = build_tf(img_size)
    classes = res["classes"]

    src = Path(args.image)
    if src.is_dir():
        paths = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
        paths = paths[: args.max_images]
        if not paths:
            raise FileNotFoundError(f"{src} 下没有图片")
        items = []
        for p in paths:
            im, preds = predict(model, p, tf, device, args.topk)
            true_name = true_name_from_path(p, classes)
            items.append((im, preds, true_name))
            idx, prob = preds[0]
            print(f"{p.name}: {classes[idx]} ({prob * 100:.2f}%)")
        out = args.out or "pred_grid.png"
        draw_grid(items, classes, out, cols=args.cols, en=args.en)
        print(f"已保存: {out}")
    else:
        im, preds = predict(model, src, tf, device, args.topk)
        true_name = true_name_from_path(src, classes)
        print(f"模型: {args.run} | img_size={img_size} | attn={res.get('attn')}")
        for rank, (idx, prob) in enumerate(preds, 1):
            print(f"  {rank}. {classes[idx]}: {prob * 100:.2f}%")
        out = args.out or f"pred_{src.stem}.png"
        draw_single(im, preds, classes, true_name, out, en=args.en)
        print(f"已保存: {out}")


if __name__ == "__main__":
    main()
