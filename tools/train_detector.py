"""
Fine-tune YOLO26 (n/s/m/l) tren 2 tap du lieu voi CUNG cau hinh augmentation -> 8 lan chay (thi nghiem E1).

    Tap "mot17"   : datasets/mot17_yolo/mot17_half.yaml   (MOT17 half split; val = MOT17 134 anh)
    Tap "mot17ch" : datasets/mot17_ch.yaml                (MOT17 x3 + 2.500 CrowdHuman; val = MOT17 134 + CrowdHuman 300)

Moi cau hinh chay trong mot TIEN TRINH RIENG (giai phong VRAM sau moi lan, loi o mot lan khong lam dung ca loat).
Nghi --cooldown giay (mac dinh 10 phut) giua 2 lan train de may nguoi.
Ket qua: runs/train/yolo26{n,s,m,l}_{mot17,mot17ch}/  (weights/best.pt, results.csv, args.yaml, train_config.json)
Tong hop: runs/train/summary.csv  (cap nhat sau moi lan chay)

Chay lai lenh se:
    - BO QUA cau hinh da xong (co file done.json),
    - TIEP TUC (resume) cau hinh dang do (co weights/last.pt nhung chua co done.json).

Vi du:
    python tools/train_detector.py                          # ca 8 cau hinh, thu tu n -> l
    python tools/train_detector.py --models n s --datasets mot17ch
    python tools/train_detector.py --dry-run                # chi in ra cac lenh se chay
    python tools/train_detector.py --models n --epochs 1 --fraction 0.02 --name-suffix _smoke   # chay thu nhanh
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASETS = {
    "mot17": os.path.join(ROOT, "datasets", "mot17_yolo", "mot17_half.yaml"),
    "mot17ch": os.path.join(ROOT, "datasets", "mot17_ch.yaml"),
}
# Batch theo model (VRAM 16 GB, imgsz 960). Ultralytics tu cong don gradient den nbs=64,
# nen batch thuc te khac nhau van cho cung batch hieu dung 64.
BATCH = {"n": 16, "s": 16, "m": 8, "l": 8}

# Augmentation chung cho MOI cau hinh (camera giam sat, nguoi dung thang).
AUGMENT = dict(
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,   # mau sac / do sang (dieu kien anh sang)
    fliplr=0.5, flipud=0.0,              # lat ngang co, lat doc khong
    degrees=0.0, shear=0.0, perspective=0.0,  # camera dat thang
    translate=0.1, scale=0.5,            # nguoi o mep khung, nguoi xa/gan
    mosaic=1.0, close_mosaic=5,          # tat mosaic 5 epoch cuoi (1/3 cua 15 epoch)
    mixup=0.0, cutmix=0.0, copy_paste=0.0,
)

# Tham so train chung.
TRAIN = dict(
    imgsz=960, epochs=15, patience=8,    # yolo26n da train 30 epoch (close_mosaic 10) truoc khi doi
    optimizer="AdamW", lr0=0.001,        # optimizer="auto" se bo qua lr0 -> dat AdamW ro rang
    seed=0, deterministic=True, workers=4, plots=True,
)


# ----------------------------------------------------------------------------- child process

def run_one(cfg: dict) -> None:
    """Chay 1 cau hinh (goi trong tien trinh con)."""
    from ultralytics import YOLO

    run_dir = os.path.join(cfg["project"], cfg["name"])
    last = os.path.join(run_dir, "weights", "last.pt")
    t0 = time.time()
    if os.path.exists(last):
        print(f"[resume] {last}", flush=True)
        YOLO(last).train(resume=True)
    else:
        kw = {k: v for k, v in cfg.items() if k not in ("model",)}
        YOLO(cfg["model"]).train(**kw)
    with open(os.path.join(run_dir, "done.json"), "w", encoding="utf-8") as f:
        json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s_this_session": round(time.time() - t0)}, f)


# ----------------------------------------------------------------------------- summary

def best_row(results_csv: str):
    """Dong co fitness cao nhat (0.1*mAP50 + 0.9*mAP50-95, giong Ultralytics chon best.pt)."""
    with open(results_csv, newline="", encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return None, 0

    def fit(r):
        return 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"])
    return max(rows, key=fit), len(rows)


def write_summary(project: str, names: list[str]) -> str:
    path = os.path.join(project, "summary.csv")
    out = []
    for name in names:
        res = os.path.join(project, name, "results.csv")
        if not os.path.exists(res):
            continue
        r, n_ep = best_row(res)
        if r is None:
            continue
        cfg_path = os.path.join(project, name, "train_config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
        out.append({
            "run": name, "model": cfg.get("variant", ""), "dataset": cfg.get("dataset", ""),
            "batch": cfg.get("batch", ""), "epochs_run": n_ep, "best_epoch": r["epoch"],
            "P": r["metrics/precision(B)"], "R": r["metrics/recall(B)"],
            "mAP50": r["metrics/mAP50(B)"], "mAP50-95": r["metrics/mAP50-95(B)"],
            "train_time_s": r.get("time", ""),
            "done": os.path.exists(os.path.join(project, name, "done.json")),
        })
    if out:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
    return path


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["n", "s", "m", "l"], choices=list(BATCH))
    ap.add_argument("--datasets", nargs="+", default=["mot17", "mot17ch"], choices=list(DATASETS))
    ap.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    ap.add_argument("--patience", type=int, default=TRAIN["patience"])
    ap.add_argument("--imgsz", type=int, default=TRAIN["imgsz"])
    ap.add_argument("--batch", type=int, help="Ghi de batch cho moi model (mac dinh theo bang BATCH)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--fraction", type=float, default=1.0, help="Ty le tap train dung (chay thu: 0.02)")
    ap.add_argument("--project", default=os.path.join(ROOT, "runs", "train"))
    ap.add_argument("--name-suffix", default="", help="Them vao ten thu muc (vd _smoke)")
    ap.add_argument("--close-mosaic", type=int, default=AUGMENT["close_mosaic"])
    ap.add_argument("--cooldown", type=int, default=600,
                    help="So giay nghi giua 2 lan train de may nguoi (mac dinh 600 = 10 phut); 0 = khong nghi")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--_one", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._one:
        run_one(json.loads(args._one))
        return

    jobs = []
    for v in args.models:
        for ds in args.datasets:
            name = f"yolo26{v}_{ds}{args.name_suffix}"
            cfg = {
                "model": os.path.join(ROOT, "models", f"yolo26{v}.pt"),
                "data": DATASETS[ds], "project": args.project, "name": name, "exist_ok": True,
                "batch": args.batch or BATCH[v], "device": args.device, "fraction": args.fraction,
                **TRAIN, "epochs": args.epochs, "patience": args.patience, "imgsz": args.imgsz,
                **AUGMENT, "close_mosaic": args.close_mosaic,
            }
            jobs.append((v, ds, name, cfg))

    names = [j[2] for j in jobs]
    print(f"{len(jobs)} cau hinh -> {args.project}")
    trained = 0
    for i, (v, ds, name, cfg) in enumerate(jobs, 1):
        run_dir = os.path.join(args.project, name)
        state = ("XONG (bo qua)" if os.path.exists(os.path.join(run_dir, "done.json"))
                 else "TIEP TUC" if os.path.exists(os.path.join(run_dir, "weights", "last.pt")) else "MOI")
        print(f"[{i}/{len(jobs)}] {name}: yolo26{v} | {ds} | batch {cfg['batch']} | imgsz {cfg['imgsz']} | "
              f"epochs {cfg['epochs']} | {state}")
        if args.dry_run or state.startswith("XONG"):
            continue
        if trained and args.cooldown > 0:
            print(f"    nghi {args.cooldown // 60} phut cho may nguoi ({time.strftime('%H:%M')})...", flush=True)
            time.sleep(args.cooldown)
        trained += 1
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "train_config.json"), "w", encoding="utf-8") as f:
            json.dump({"variant": f"yolo26{v}", "dataset": ds, **cfg}, f, indent=2)
        t0 = time.time()
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--_one", json.dumps(cfg)])
        print(f"    -> {'OK' if rc == 0 else f'LOI (exit {rc})'} sau {(time.time() - t0) / 60:.1f} phut", flush=True)
        print(f"    summary: {write_summary(args.project, names)}", flush=True)

    if not args.dry_run:
        print(f"Tong hop: {write_summary(args.project, names)}")


if __name__ == "__main__":
    main()
