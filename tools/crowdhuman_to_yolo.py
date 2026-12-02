"""
Chuyen CrowdHuman (zip anh + annotation .odgt) sang dataset YOLO 1 class "person",
va tao file data YAML ghep MOT17 half split (lap lai N lan) + CrowdHuman de train.

Quy tac nhan (nhat quan voi tools/mot17_to_yolo.py):
    - Box: fbox (toan than, ke ca phan bi che) giong GT MOT17, cat theo bien anh.
    - Visibility ~ dien tich vbox / dien tich fbox; bo box < --min-vis (mac dinh 0.1).
    - Bo box co canh < --min-size pixel sau khi cat.
    - Vung bo qua: tag "mask" va person co extra.ignore = 1 -> KHONG co nhan, va duoc TO XAM (114,114,114)
      tren anh, de YOLO khong hoc "nguoi o day la nen". Phan nhin thay (vbox) cua nguoi CO nhan duoc tra lai
      anh goc, vi vung mask thuong la hinh chu nhat lon trum ca nguoi hop le. Anh bi sua nen duoc ghi lai (JPEG).

Nguon anh: file zip (doc truc tiep) hoac thu muc da giai nen. Chi lay anh co trong nguon.

Vi du:
    python tools/crowdhuman_to_yolo.py
    python tools/crowdhuman_to_yolo.py --sources datasets/CrowdHuman/CrowdHuman_train01 datasets/CrowdHuman/CrowdHuman_train02.zip
    yolo detect train model=models/yolo26l.pt data=datasets/mot17_ch.yaml imgsz=960 ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAY = (114, 114, 114)  # cung mau padding letterbox cua YOLO


def load_odgt(path):
    ann = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            ann[d["ID"]] = d["gtboxes"]
    return ann


def convert_boxes(gtboxes, W, H, min_vis, min_size):
    """Tra ve (labels YOLO, vung to xam, vbox cua nguoi co nhan (khong duoc to xam), thong ke)."""
    labels, gray, keep = [], [], []
    st = {"kept": 0, "low_vis": 0, "small": 0, "ignore": 0}
    for b in gtboxes:
        ignore = b.get("extra", {}).get("ignore", 0) == 1
        if b["tag"] != "person" or ignore:
            x, y, w, h = b["vbox"]
            gray.append((x, y, x + w, y + h))
            st["ignore"] += 1
            continue
        fx, fy, fw, fh = b["fbox"]
        vx, vy, vw, vh = b["vbox"]
        vis = (vw * vh) / (fw * fh) if fw > 0 and fh > 0 else 0.0
        if vis < min_vis:
            st["low_vis"] += 1
            continue
        x1, y1 = max(0.0, fx), max(0.0, fy)
        x2, y2 = min(float(W), fx + fw), min(float(H), fy + fh)
        if x2 - x1 < min_size or y2 - y1 < min_size:
            st["small"] += 1
            continue
        labels.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        keep.append((vx, vy, vx + vw, vy + vh))
        st["kept"] += 1
    return labels, gray, keep, st


def list_source(src):
    """Tra ve (danh sach anh, ham doc bytes) cho file zip hoac thu muc da giai nen."""
    if os.path.isdir(src):
        names = sorted(glob.glob(os.path.join(src, "**", "*.jpg"), recursive=True))

        def read(p):
            with open(p, "rb") as f:
                return f.read()
        return names, read
    z = zipfile.ZipFile(src)
    return [n for n in z.namelist() if n.lower().endswith(".jpg")], z.read


def _clip(box, W, H):
    x1, y1, x2, y2 = box
    return max(0, int(np.floor(x1))), max(0, int(np.floor(y1))), min(W, int(np.ceil(x2))), min(H, int(np.ceil(y2)))


def paint_gray(img, regions, keep):
    """
    To xam cac vung bo qua, roi TRA LAI anh goc trong vbox cua nguoi co nhan
    (vung mask thuong la hinh chu nhat lon trum ca nguoi hop le dung truoc dam dong).
    Tra ve so nguoi co nhan bi vung xam de len.
    """
    H, W = img.shape[:2]
    mask = np.zeros((H, W), bool)
    for r in regions:
        x1, y1, x2, y2 = _clip(r, W, H)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    n_overlap = 0
    for k in keep:
        x1, y1, x2, y2 = _clip(k, W, H)
        if x2 > x1 and y2 > y1 and mask[y1:y2, x1:x2].any():
            mask[y1:y2, x1:x2] = False
            n_overlap += 1
    img[mask] = GRAY
    return n_overlap


def write_combined_yaml(ch_out, mot_yolo, repeat, yaml_path, max_ch=None, seed=0, val_ch=0):
    """
    Train: anh MOT17 train lap `repeat` lan + anh CrowdHuman (toi da max_ch, chon ngau nhien voi seed).
    Val:   anh MOT17 val + `val_ch` anh CrowdHuman chon ngau nhien (seed + 1) tu cac anh KHONG nam trong train.
    Tap train CrowdHuman chi phu thuoc (max_ch, seed) -> them val khong lam doi tap train.
    """
    mot_train = sorted(glob.glob(os.path.join(mot_yolo, "images", "train", "*.jpg")))
    mot_val = sorted(glob.glob(os.path.join(mot_yolo, "images", "val", "*.jpg")))
    ch_all = sorted(glob.glob(os.path.join(ch_out, "images", "train", "*.jpg")))
    ch_train = ch_all
    if max_ch is not None and max_ch < len(ch_all):
        rng = np.random.default_rng(seed)
        ch_train = sorted(rng.choice(ch_all, size=max_ch, replace=False).tolist())
    if not mot_train:
        sys.exit(f"Khong thay anh MOT17 trong {mot_yolo}. Chay tools/mot17_to_yolo.py truoc.")
    rest = sorted(set(ch_all) - set(ch_train))
    if val_ch > len(rest):
        sys.exit(f"Chi con {len(rest)} anh CrowdHuman ngoai tap train, khong du {val_ch} anh cho val.")
    ch_val = sorted(np.random.default_rng(seed + 1).choice(rest, size=val_ch, replace=False).tolist()) if val_ch else []

    out_dir = os.path.dirname(yaml_path)
    lst = os.path.join(out_dir, "mot17_ch_train.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p in mot_train * repeat + ch_train:
            f.write(os.path.abspath(p).replace(os.sep, "/") + "\n")
    if ch_val:
        val_lst = os.path.join(out_dir, "mot17_ch_val.txt")
        with open(val_lst, "w", encoding="utf-8") as f:
            for p in mot_val + ch_val:
                f.write(os.path.abspath(p).replace(os.sep, "/") + "\n")
        val_entry = os.path.basename(val_lst)
        val_note = f"# val: {len(mot_val)} anh MOT17 val + {len(ch_val)} anh CrowdHuman (seed={seed + 1}, khong trung train)\n"
    else:
        val_entry = os.path.relpath(os.path.join(mot_yolo, "images", "val"), out_dir).replace(os.sep, "/")
        val_note = "# val: chi MOT17 (mien muc tieu) -> best.pt chon theo camera giam sat\n"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"# MOT17 half split (train x{repeat}) + CrowdHuman. Tao boi tools/crowdhuman_to_yolo.py\n"
                f"# train: {len(mot_train)} anh MOT17 x {repeat} = {len(mot_train) * repeat} luot + {len(ch_train)} anh CrowdHuman"
                + (f" (chon ngau nhien, seed={seed})" if max_ch is not None else "") + "\n"
                + val_note +
                f"path: {os.path.abspath(out_dir).replace(os.sep, '/')}\n"
                f"train: {os.path.basename(lst)}\n"
                f"val: {val_entry}\n"
                f"\nnames:\n  0: person\n")
    return len(mot_train), len(ch_train), lst, len(mot_val), len(ch_val)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ch = os.path.join(ROOT, "datasets", "CrowdHuman")
    ap.add_argument("--sources", nargs="+", default=sorted(glob.glob(os.path.join(ch, "CrowdHuman_train0*"))),
                    help="File zip hoac thu muc da giai nen (mac dinh: datasets/CrowdHuman/CrowdHuman_train0*)")
    ap.add_argument("--odgt", default=os.path.join(ch, "annotation_train.odgt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "datasets", "crowdhuman_yolo"))
    ap.add_argument("--min-vis", type=float, default=0.1)
    ap.add_argument("--min-size", type=float, default=4.0)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--mot-yolo", default=os.path.join(ROOT, "datasets", "mot17_yolo"))
    ap.add_argument("--repeat-mot", type=int, default=3, help="So lan lap anh MOT17 train trong danh sach train")
    ap.add_argument("--yaml", default=os.path.join(ROOT, "datasets", "mot17_ch.yaml"))
    ap.add_argument("--max-ch", type=int, default=2500,
                    help="So anh CrowdHuman toi da dua vao danh sach train (chon ngau nhien); 0 = dung het")
    ap.add_argument("--seed", type=int, default=0, help="Seed chon ngau nhien anh CrowdHuman")
    ap.add_argument("--val-ch", type=int, default=300,
                    help="So anh CrowdHuman them vao val (lay tu anh khong nam trong train); 0 = val chi MOT17")
    ap.add_argument("--yaml-only", action="store_true",
                    help="Khong chuyen doi lai anh, chi tao lai danh sach train + YAML tu crowdhuman_yolo da co")
    args = ap.parse_args()
    max_ch = args.max_ch if args.max_ch > 0 else None
    if args.yaml_only:
        n_mot, n_ch, lst, n_mv, n_cv = write_combined_yaml(args.out, args.mot_yolo, args.repeat_mot, args.yaml,
                                                           max_ch, args.seed, args.val_ch)
        print(f"Train list: {n_mot} anh MOT17 x {args.repeat_mot} + {n_ch} anh CrowdHuman = "
              f"{n_mot * args.repeat_mot + n_ch} dong -> {lst}\n"
              f"Val: {n_mv} anh MOT17 + {n_cv} anh CrowdHuman = {n_mv + n_cv} anh\n-> {args.yaml}")
        return
    if not args.sources:
        sys.exit("Khong tim thay CrowdHuman_train0* (zip hoac thu muc)")

    ann = load_odgt(args.odgt)
    img_dir = os.path.join(args.out, "images", "train")
    lbl_dir = os.path.join(args.out, "labels", "train")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    tot = {"images": 0, "kept": 0, "low_vis": 0, "small": 0, "ignore": 0, "no_ann": 0, "gray_images": 0, "restored_persons": 0}
    t0 = time.time()
    for src in args.sources:
        names, read = list_source(src)
        print(f"{os.path.basename(os.path.normpath(src))}: {len(names)} anh")
        for i, n in enumerate(names, 1):
            iid = os.path.splitext(os.path.basename(n))[0]
            if iid not in ann:
                tot["no_ann"] += 1
                continue
            img = cv2.imdecode(np.frombuffer(read(n), np.uint8), cv2.IMREAD_COLOR)
            H, W = img.shape[:2]
            labels, gray, keep, st = convert_boxes(ann[iid], W, H, args.min_vis, args.min_size)
            if gray:
                tot["restored_persons"] += paint_gray(img, gray, keep)
                tot["gray_images"] += 1
            stem = iid.replace(",", "_")  # tranh dau phay trong ten file
            cv2.imwrite(os.path.join(img_dir, stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
            with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
                f.write("\n".join(labels) + ("\n" if labels else ""))
            tot["images"] += 1
            for k in ("kept", "low_vis", "small", "ignore"):
                tot[k] += st[k]
            if i % 1000 == 0:
                print(f"  {i}/{len(names)}  ({i / (time.time() - t0):.0f} anh/s)", flush=True)

    n_mot, n_ch, lst, n_mv, n_cv = write_combined_yaml(args.out, args.mot_yolo, args.repeat_mot, args.yaml,
                                                       max_ch, args.seed, args.val_ch)
    with open(os.path.join(args.out, "convert_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "totals": tot}, f, indent=2)
    print(f"CrowdHuman: {tot['images']} anh, giu {tot['kept']} box | bo: vis<{args.min_vis}: {tot['low_vis']}, "
          f"nho: {tot['small']} | {tot['ignore']} vung bo qua duoc to xam tren {tot['gray_images']} anh"
          f" (tra lai anh goc cho {tot['restored_persons']} nguoi co nhan bi vung xam de len)"
          + (f" | {tot['no_ann']} anh khong co nhan" if tot["no_ann"] else ""))
    print(f"Train list: {n_mot} anh MOT17 x {args.repeat_mot} + {n_ch} anh CrowdHuman = "
          f"{n_mot * args.repeat_mot + n_ch} dong -> {lst}")
    print(f"Val: {n_mv} anh MOT17 + {n_cv} anh CrowdHuman = {n_mv + n_cv} anh")
    print(f"-> {args.yaml}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
