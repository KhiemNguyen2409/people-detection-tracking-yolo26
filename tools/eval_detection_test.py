"""
Danh gia DETECTION cua 12 detector (E1) tren tap TEST (khong dung de chon model):
    det_mot17_test : nua sau 7 sequence MOT17, MOI frame (2.659 anh). Nhan theo dung quy tac luc train
                     (class 1,2,7,8,12 -> person, visibility >= 0.1, canh >= 4 px).
    det_external   : PETS09-S2L1 + pexels-shopping + Bach_Khoa_1/4/5, moi frame (6.827 anh), moi box GT flag == 1.
Chi so: P, R, F1 (tai nguong conf cho F1 lon nhat, nhu Ultralytics), mAP50, mAP50-95, PR curve,
latency batch 1 (pre + inference + post, FP16, imgsz 960, trung vi 200 frame dau MOT17-04-test 1920x1080
sau 20 frame warm-up).

    python tools/eval_detection_test.py
Ket qua: results/det_test/{metrics.csv, pr_curves.npz, pr_curves.png}, runs/val_test/<det>_<set>/ (hinh cua Ultralytics)
"""
from __future__ import annotations

import configparser
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_e1 import DETS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "datasets", "det_test")
OUT = os.path.join(ROOT, "results", "det_test")
IMGSZ = 960


def _link(src, dst):
    if not os.path.exists(dst):
        try:
            os.link(src, dst)
        except OSError:
            import shutil
            shutil.copy(src, dst)


def _write_label(path, boxes, W, H, min_size=4.0):
    lines = []
    for x, y, w, h in boxes:
        x1, y1 = max(0.0, x - 1), max(0.0, y - 1)
        x2, y2 = min(float(W), x - 1 + w), min(float(H), y - 1 + h)
        if x2 - x1 < min_size or y2 - y1 < min_size:
            continue
        lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def _seqinfo(d):
    c = configparser.ConfigParser()
    c.read(os.path.join(d, "seqinfo.ini"))
    s = c["Sequence"]
    return int(s["seqLength"]), int(s["imWidth"]), int(s["imHeight"])


def build():
    """Tao 2 tap YOLO (anh = hard link). Tra ve {ten: yaml}."""
    yamls = {}
    # --- MOT17 test
    name = "mot17_test"
    img_d, lab_d = os.path.join(DS, name, "images"), os.path.join(DS, name, "labels")
    if not os.path.exists(os.path.join(DS, name, "done")):
        os.makedirs(img_d, exist_ok=True)
        os.makedirs(lab_d, exist_ok=True)
        root = os.path.join(ROOT, "datasets", "mot17_halfsplit_test")
        for seq in sorted(os.listdir(root)):
            N, W, H = _seqinfo(os.path.join(root, seq))
            gt = np.loadtxt(os.path.join(root, seq, "gt", "gt.txt"), delimiter=",", ndmin=2)
            sel = np.isin(gt[:, 7].astype(int), [1, 2, 7, 8, 12]) & (gt[:, 8] >= 0.1)
            g = gt[sel]
            for fr in range(1, N + 1):
                stem = f"{seq}_{fr:06d}"
                _link(os.path.join(root, seq, "img1", f"{fr:06d}.jpg"), os.path.join(img_d, stem + ".jpg"))
                _write_label(os.path.join(lab_d, stem + ".txt"), g[g[:, 0] == fr][:, 2:6], W, H)
        open(os.path.join(DS, name, "done"), "w").close()
    yamls[name] = os.path.join(DS, f"{name}.yaml")

    # --- external
    name = "external"
    img_d, lab_d = os.path.join(DS, name, "images"), os.path.join(DS, name, "labels")
    if not os.path.exists(os.path.join(DS, name, "done")):
        os.makedirs(img_d, exist_ok=True)
        os.makedirs(lab_d, exist_ok=True)
        for seq in ("PETS09-S2L1", "pexels-shopping"):
            d = os.path.join(ROOT, "datasets", seq)
            N, W, H = _seqinfo(d)
            gt = np.loadtxt(os.path.join(d, "gt", "gt.txt"), delimiter=",", ndmin=2)
            g = gt[gt[:, 6] == 1]
            for fr in range(1, N + 1):
                stem = f"{seq}_{fr:06d}"
                _link(os.path.join(d, "img1", f"{fr:06d}.jpg"), os.path.join(img_d, stem + ".jpg"))
                _write_label(os.path.join(lab_d, stem + ".txt"), g[g[:, 0] == fr][:, 2:6], W, H)
        for bn in ("Bach_Khoa_1", "Bach_Khoa_4", "Bach_Khoa_5"):
            bk = os.path.join(ROOT, "datasets", "Bach_Khoa_HD", bn)
            gt = np.loadtxt(os.path.join(bk, "gt", "gt.txt"), delimiter=",", ndmin=2)
            g = gt[gt[:, 6] == 1]
            cap = cv2.VideoCapture(os.path.join(bk, bn + ".mp4"))
            fr = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                fr += 1
                stem = f"{bn}_{fr:06d}"
                if not os.path.exists(os.path.join(img_d, stem + ".jpg")):
                    cv2.imwrite(os.path.join(img_d, stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                _write_label(os.path.join(lab_d, stem + ".txt"), g[g[:, 0] == fr][:, 2:6], img.shape[1], img.shape[0])
            cap.release()
        open(os.path.join(DS, name, "done"), "w").close()
    yamls[name] = os.path.join(DS, f"{name}.yaml")

    for n, y in yamls.items():
        with open(y, "w") as f:
            f.write(f"# Tap test detection, tao boi tools/eval_detection_test.py\npath: {os.path.join(DS, n)}\n"
                    f"train: images\nval: images\n\nnames:\n  0: person\n")
    return yamls


def latency(weights, classes, img_dir, n=200, warm=20):
    """Trung vi latency batch 1 tren 1 sequence co dinh kich thuoc (doi kich thuoc anh lam nhieu so do)."""
    from ultralytics import YOLO
    m = YOLO(weights)
    files = sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir))[: n + warm]
    sp = []
    for i, f in enumerate(files):
        r = m.predict(f, imgsz=IMGSZ, conf=0.1, classes=classes, quantize=16, device=0, verbose=False)[0]
        if i >= warm:
            sp.append([r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]])
    return np.median(sp, 0)


def main():
    from ultralytics import YOLO
    yamls = build()
    os.makedirs(OUT, exist_ok=True)
    rows, curves = [], {}
    for det, (w, classes) in DETS.items():
        for name, y in yamls.items():
            m = YOLO(w).val(data=y, imgsz=IMGSZ, batch=8, classes=classes, quantize=16, device=0, plots=True,
                            verbose=False, project=os.path.join(ROOT, "runs", "val_test"), name=f"{det}_{name}",
                            exist_ok=True)
            P, R = float(m.box.mp), float(m.box.mr)
            px, py = m.box.curves_results[0][0], m.box.curves_results[0][1]
            curves[f"{det}|{name}|recall"] = np.asarray(px)
            curves[f"{det}|{name}|precision"] = np.asarray(py).reshape(-1, len(px))[0]
            rows.append(dict(det=det, set=name, P=P, R=R, F1=2 * P * R / max(1e-9, P + R),
                             mAP50=float(m.box.map50), **{"mAP50-95": float(m.box.map)}))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        pre, inf, post = latency(w, classes, os.path.join(ROOT, "datasets", "mot17_halfsplit_test", "MOT17-04-test", "img1"))
        for r in rows[-len(yamls):]:
            r.update(lat_pre_ms=pre, lat_inf_ms=inf, lat_post_ms=post, lat_total_ms=pre + inf + post,
                     fps_b1=1000 / (pre + inf + post))
        print(f"  {det}: latency {pre + inf + post:.1f} ms ({inf:.1f} inference)", flush=True)
        np.savez(os.path.join(OUT, "pr_curves.npz"), **curves)
        with open(os.path.join(OUT, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    plot(curves, list(yamls))


def plot(curves, sets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"n": "#4C72B0", "s": "#55A868", "m": "#C44E52", "l": "#8172B2"}
    sty = {"coco": ":", "mot17": "--", "mot17ch": "-"}
    title = {"mot17_test": "MOT17-test (second halves)", "external": "External (PETS09, pexels, Bach_Khoa_1/4/5)"}
    fig, axes = plt.subplots(1, len(sets), figsize=(6.5 * len(sets), 5.5))
    for ax, s in zip(np.atleast_1d(axes), sets):
        for det in DETS:
            k = f"{det}|{s}|recall"
            if k not in curves:
                continue
            p = det.split("_")
            v, kind = (p[1], "coco") if p[0] == "coco" else (p[1], p[2])
            lab = {"coco": "COCO", "mot17": "FT MOT17", "mot17ch": "FT MOT17+CH"}[kind] + f" {v}"
            ax.plot(curves[k], curves[f"{det}|{s}|precision"], sty[kind], color=col[v], lw=1.6, label=lab)
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision", title=title.get(s, s))
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[-1].legend(fontsize=8, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pr_curves.png"), dpi=150)
    print("->", os.path.join(OUT, "pr_curves.png"))


if __name__ == "__main__":
    main()
