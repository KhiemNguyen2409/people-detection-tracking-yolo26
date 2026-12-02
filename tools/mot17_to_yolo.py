"""
Chuyen MOT17 (half split) sang dataset YOLO de train detector person.

Chia theo thoi gian trong MOI video train (N = seqLength, half = N // 2):
    frame 1 .. half            -> nua dau, dung de train detector
        1 .. round(0.8*half)   -> train
        con lai cua nua dau    -> val   (chon checkpoint / tham so; KHONG phai tap test)
    frame half+1 .. N          -> nua sau = TAP TEST (khong dua vao YOLO). Tuy chon --export-test
                                  xuat thanh sequence MOT rieng de danh gia tracking (TrackEval, line_count_gt.py).

Lay mau: chi lay frame thoa (frame - 1) % --step == 0 (mac dinh step = 4).
Nhan: 1 class "person" = gop cac class MOT 1 (pedestrian), 2 (person on vehicle), 7 (static person),
      8 (distractor), 12 (reflection) -- doi lua chon bang --classes. Lay ca box co flag = 0.
Box: cat theo bien anh; bo box qua nho sau khi cat (--min-size) hoac visibility < --min-vis (mac dinh 0.1).

Anh duoc HARDLINK tu img1/ (khong ton them dung luong, cung o dia); khong hardlink duoc thi copy.

Vi du:
    python tools/mot17_to_yolo.py                       # mac dinh: 7 video train, step 4, 80/20, xuat ca tap test
    yolo detect train model=models/yolo26l.pt data=datasets/mot17_yolo/mot17_half.yaml imgsz=1280 epochs=50
"""

from __future__ import annotations

import argparse
import configparser
import glob
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_seqinfo(seq_dir):
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(seq_dir, "seqinfo.ini"))
    s = cfg["Sequence"]
    return {k: s.get(k) for k in s} | {
        "seqLength": int(s.get("seqLength")), "imWidth": int(s.get("imWidth")),
        "imHeight": int(s.get("imHeight")), "frameRate": float(s.get("frameRate")),
    }


def link_or_copy(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mot-root", default=os.path.join(ROOT, "datasets", "MOT17", "train"))
    ap.add_argument("--detector", default="FRCNN", help="Ban sequence dung de lay anh (anh/GT giong nhau giua 3 ban)")
    ap.add_argument("--out", default=os.path.join(ROOT, "datasets", "mot17_yolo"))
    ap.add_argument("--step", type=int, default=4, help="Lay 1 frame moi N frame")
    ap.add_argument("--train-ratio", type=float, default=0.8, help="Ty le train trong nua dau (con lai la val)")
    ap.add_argument("--classes", default="1,2,7,8,12", help="Class MOT gop thanh 'person'")
    ap.add_argument("--min-vis", type=float, default=0.1,
                    help="Bo box co visibility < nguong (mac dinh 0.1: bo nguoi gan nhu bi che hoan toan)")
    ap.add_argument("--min-size", type=float, default=4.0, help="Bo box co canh < N pixel sau khi cat theo anh")
    ap.add_argument("--export-test", action="store_true", default=True,
                    help="Xuat nua sau thanh sequence MOT rieng (mac dinh: co)")
    ap.add_argument("--no-export-test", dest="export_test", action="store_false")
    args = ap.parse_args()

    keep_cls = {int(c) for c in args.classes.split(",")}
    seqs = sorted(glob.glob(os.path.join(args.mot_root, f"MOT17-*-{args.detector}")))
    if not seqs:
        sys.exit(f"Khong tim thay sequence MOT17-*-{args.detector} trong {args.mot_root}")

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = os.path.join(args.out, sub)
        if os.path.isdir(d):
            shutil.rmtree(d)  # tranh sot file cu khi chay lai voi tham so khac
        os.makedirs(d)

    stats = {}
    modes = defaultdict(int)
    for seq_dir in seqs:
        info = read_seqinfo(seq_dir)
        name = "-".join(os.path.basename(seq_dir).split("-")[:2])  # MOT17-04
        N, W, H = info["seqLength"], info["imWidth"], info["imHeight"]
        half = N // 2
        n_train_frames = int(round(args.train_ratio * half))

        gt = np.loadtxt(os.path.join(seq_dir, "gt", "gt.txt"), delimiter=",", ndmin=2)
        sel = np.isin(gt[:, 7].astype(int), list(keep_cls)) & (gt[:, 8] >= args.min_vis)
        by_frame = defaultdict(list)
        for fr, _, x, y, w, h in gt[sel][:, :6]:
            by_frame[int(fr)].append((x, y, w, h))

        st = {"frames": N, "half": half, "train_frames": [1, n_train_frames], "val_frames": [n_train_frames + 1, half],
              "test_frames": [half + 1, N], "train_img": 0, "val_img": 0, "train_box": 0, "val_box": 0,
              "dropped_small": 0}
        for fr in range(1, half + 1):
            if (fr - 1) % args.step:
                continue
            split = "train" if fr <= n_train_frames else "val"
            stem = f"{name}_{fr:06d}"
            src = os.path.join(seq_dir, info.get("imdir", "img1"), f"{fr:06d}{info.get('imext', '.jpg')}")
            modes[link_or_copy(src, os.path.join(args.out, "images", split, stem + ".jpg"))] += 1
            lines = []
            for x, y, w, h in by_frame.get(fr, []):
                x1, y1 = max(0.0, x - 1), max(0.0, y - 1)  # MOT dung toa do 1-based
                x2, y2 = min(float(W), x - 1 + w), min(float(H), y - 1 + h)
                if x2 - x1 < args.min_size or y2 - y1 < args.min_size:
                    st["dropped_small"] += 1
                    continue
                lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            with open(os.path.join(args.out, "labels", split, stem + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            st[f"{split}_img"] += 1
            st[f"{split}_box"] += len(lines)
        stats[name] = st

        if args.export_test:
            export_test_seq(seq_dir, info, name, half, os.path.join(ROOT, "datasets", "mot17_halfsplit_test"))

    yaml_path = os.path.join(args.out, "mot17_half.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"# MOT17 half split -> YOLO. Tao boi tools/mot17_to_yolo.py\n"
                f"# step={args.step}, train_ratio={args.train_ratio} (trong nua dau), classes={sorted(keep_cls)} -> person, "
                f"min_vis={args.min_vis}\n"
                f"path: {os.path.abspath(args.out).replace(os.sep, '/')}\n"
                f"train: images/train\nval: images/val\n\nnames:\n  0: person\n")
    with open(os.path.join(args.out, "split_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "sequences": stats}, f, indent=2)

    print(f"{'seq':9s} {'frames':>6s} {'train':>11s} {'val':>11s} {'test':>11s}  img tr/val  box tr/val")
    for n, s in stats.items():
        print(f"{n:9s} {s['frames']:6d} {s['train_frames'][0]:4d}-{s['train_frames'][1]:<6d} "
              f"{s['val_frames'][0]:4d}-{s['val_frames'][1]:<6d} {s['test_frames'][0]:4d}-{s['test_frames'][1]:<6d} "
              f"{s['train_img']:4d}/{s['val_img']:<4d}  {s['train_box']:6d}/{s['val_box']:<6d}")
    tot = {k: sum(s[k] for s in stats.values()) for k in ("train_img", "val_img", "train_box", "val_box", "dropped_small")}
    print(f"TONG: train {tot['train_img']} anh / {tot['train_box']} box | val {tot['val_img']} anh / {tot['val_box']} box"
          f" | bo {tot['dropped_small']} box qua nho | anh: {dict(modes)}")
    print(f"-> {yaml_path}")


def export_test_seq(seq_dir, info, name, half, out_root):
    """Nua sau (frame half+1..N) -> sequence MOT moi, frame danh so lai tu 1, GT giu nguyen cot."""
    out = os.path.join(out_root, f"{name}-test")
    img_out = os.path.join(out, "img1")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(os.path.join(out, "gt"), exist_ok=True)
    N = info["seqLength"]
    for fr in range(half + 1, N + 1):
        link_or_copy(os.path.join(seq_dir, "img1", f"{fr:06d}.jpg"), os.path.join(img_out, f"{fr - half:06d}.jpg"))
    with open(os.path.join(seq_dir, "gt", "gt.txt")) as fi, open(os.path.join(out, "gt", "gt.txt"), "w") as fo:
        for ln in fi:
            p = ln.strip().split(",")
            if int(p[0]) > half:
                p[0] = str(int(p[0]) - half)
                fo.write(",".join(p) + "\n")
    with open(os.path.join(out, "seqinfo.ini"), "w") as f:
        f.write(f"[Sequence]\nname={name}-test\nimDir=img1\nframeRate={info['frameRate']:g}\n"
                f"seqLength={N - half}\nimWidth={info['imWidth']}\nimHeight={info['imHeight']}\nimExt=.jpg\n"
                f"; nua sau cua {os.path.basename(seq_dir)}: frame goc {half + 1}..{N} (frame moi = goc - {half})\n")


if __name__ == "__main__":
    main()
