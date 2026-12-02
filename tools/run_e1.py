"""
E1 - So detector voi ByteTrack CO DINH.

Detector (12): YOLO26 n/s/m/l pre-trained COCO (chi lop person) + 8 ban fine-tune (runs/train/yolo26{v}_{mot17,mot17ch}).
Tap danh gia:
    MOT17-test : nua sau 7 sequence MOT17 (datasets/mot17_halfsplit_test) - khong dung khi train
    PETS09-S2L1, pexels-shopping, Bach_Khoa_1/4/5 : video ngoai MOT17 (co GT tracking)
Chi so: HOTA/DetA/AssA, MOTA, IDF1, IDSW (tools/mot_metrics.py, theo TrackEval) + sai so dem qua vach
(tools/line_count_gt.py, vach trong tools/lines.json; chi sequence co vach va camera dung yen) + fps.

ByteTrack: tham so mac dinh Ultralytics (high 0.25, low 0.1, new 0.25, buffer 30, match 0.8, fuse_score),
detector conf 0.1, NMS IoU 0.7, imgsz 960, FP16. Giong nhau cho moi detector.

    python tools/run_e1.py                       # chay tat ca, bo qua cap (detector, seq) da co ket qua
    python tools/run_e1.py --dets coco_n ft_s_mot17ch --seqs MOT17-02-test
    python tools/run_e1.py --eval-only           # chi tinh lai chi so tu file pred da co
Ket qua: results/e1/pred/<det>/<seq>.txt, results/e1/per_seq.csv, results/e1/summary.csv, results/e1/counting.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import line_count_gt as lc  # noqa: E402
import mot_metrics as mm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e1")

DETS = {f"coco_{v}": (os.path.join(ROOT, "models", f"yolo26{v}.pt"), [0]) for v in "nsml"}
for _v in "nsml":
    for _ds in ("mot17", "mot17ch"):
        DETS[f"ft_{_v}_{_ds}"] = (os.path.join(ROOT, "runs", "train", f"yolo26{_v}_{_ds}", "weights", "best.pt"), None)


def _seq(name, group, source, gt, w, h, fps, n):
    return dict(name=name, group=group, source=source, gt=gt, w=w, h=h, fps=fps, frames=n)


def build_seqs():
    seqs = []
    t = os.path.join(ROOT, "datasets", "mot17_halfsplit_test")
    for d in sorted(os.listdir(t)):
        i = lc.read_seqinfo(os.path.join(t, d))
        seqs.append(_seq(d, "MOT17-test", os.path.join(t, d, "img1"), os.path.join(t, d, "gt", "gt.txt"),
                         i["imWidth"], i["imHeight"], i["frameRate"], i["seqLength"]))
    for d in ("PETS09-S2L1", "pexels-shopping"):
        p = os.path.join(ROOT, "datasets", d)
        i = lc.read_seqinfo(p)
        seqs.append(_seq(d, "external", os.path.join(p, "img1"), os.path.join(p, "gt", "gt.txt"),
                         i["imWidth"], i["imHeight"], i["frameRate"], i["seqLength"]))
    for bn in ("Bach_Khoa_1", "Bach_Khoa_4", "Bach_Khoa_5"):  # Bach_Khoa_7, elevator_2: khong danh gia
        bk = os.path.join(ROOT, "datasets", "Bach_Khoa_HD", bn)
        if not os.path.exists(os.path.join(bk, "gt", "gt.txt")):
            continue
        import cv2
        c = cv2.VideoCapture(os.path.join(bk, bn + ".mp4"))
        seqs.append(_seq(bn, "external", os.path.join(bk, bn + ".mp4"), os.path.join(bk, "gt", "gt.txt"),
                         int(c.get(3)), int(c.get(4)), float(c.get(5)), int(c.get(7))))
        c.release()
    return seqs


def tracker_yaml() -> str:
    import ultralytics
    src = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", "bytetrack.yaml")
    dst = os.path.join(OUT, "bytetrack_e1.yaml")
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy(src, dst)
    return dst


def run_track(weights, classes, seq, args, tyaml):
    """Chay detector + ByteTrack tren 1 sequence (model moi -> tracker moi). Tra ve (rows, n_frames, giay)."""
    from ultralytics import YOLO
    model = YOLO(weights)
    rows, n = [], 0
    t0 = time.time()
    for n, r in enumerate(model.track(seq["source"], stream=True, persist=True, tracker=tyaml, classes=classes,
                                      conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device,
                                      quantize=16, verbose=False), start=1):
        b = r.boxes
        if b is not None and b.id is not None:
            for (x1, y1, x2, y2), tid, c in zip(b.xyxy.cpu().numpy(), b.id.int().cpu().numpy(), b.conf.cpu().numpy()):
                rows.append((n, int(tid), x1, y1, x2 - x1, y2 - y1, float(c)))
    return rows, n, time.time() - t0


def count_eval(seq, pred_path, lines):
    key = seq["name"].replace("-test", "")
    key = lc.seq_key(key) if key.startswith("MOT17") else key
    if key not in lines:
        return None
    x1, y1, x2, y2 = lines[key]["line"]
    a, b = (x1 * seq["w"], y1 * seq["h"]), (x2 * seq["w"], y2 * seq["h"])
    gt = lc.count_crossings(lc.build_tracks(lc.load_mot(seq["gt"], "gt"), "bottom"), a, b)
    pd = lc.load_mot(pred_path, "pred") if os.path.getsize(pred_path) else np.zeros((0, 6))
    pr = lc.count_crossings(lc.build_tracks(pd, "bottom"), a, b) if len(pd) else []
    m, miss, extra = lc.match_events(gt, pr, frame_tol=int(round(seq["fps"])), pos_tol=0.1)
    return dict(gt=len(gt), pred=len(pr), abs_err=abs(len(pr) - len(gt)), matched=len(m), missed=len(miss),
                extra=len(extra))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets", nargs="+", default=list(DETS), choices=list(DETS))
    ap.add_argument("--seqs", nargs="+", help="Ten sequence (mac dinh: tat ca)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="0")
    ap.add_argument("--cooldown", type=int, default=0, help="Giay nghi giua 2 detector")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="Chay lai ca khi da co file pred")
    args = ap.parse_args()

    seqs = [s for s in build_seqs() if not args.seqs or s["name"] in args.seqs]
    lines = json.load(open(os.path.join(ROOT, "tools", "lines.json"), encoding="utf-8"))
    tyaml = tracker_yaml()
    timing_path = os.path.join(OUT, "timing.json")
    timing = json.load(open(timing_path)) if os.path.exists(timing_path) else {}

    # ---- tracking
    if not args.eval_only:
        ran = 0
        for k, det in enumerate(args.dets):
            w, classes = DETS[det]
            todo = [s for s in seqs if args.force or not os.path.exists(os.path.join(OUT, "pred", det, s["name"] + ".txt"))]
            if not todo:
                continue
            if ran and args.cooldown:
                print(f"  nghi {args.cooldown}s", flush=True)
                time.sleep(args.cooldown)
            ran += 1
            os.makedirs(os.path.join(OUT, "pred", det), exist_ok=True)
            for s in todo:
                rows, n, sec = run_track(w, classes, s, args, tyaml)
                p = os.path.join(OUT, "pred", det, s["name"] + ".txt")
                with open(p, "w") as f:
                    for r in rows:
                        f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},-1,-1,-1\n")
                timing.setdefault(det, {})[s["name"]] = dict(frames=n, sec=round(sec, 2))
                json.dump(timing, open(timing_path, "w"), indent=1)
                print(f"[{det}] {s['name']}: {n} frame, {n / sec:.1f} fps, {len(rows)} box", flush=True)

    # ---- danh gia
    per_seq, summary, counting = [], [], []
    for det in args.dets:
        res = {}
        for s in seqs:
            p = os.path.join(OUT, "pred", det, s["name"] + ".txt")
            if not os.path.exists(p):
                continue
            r = mm.evaluate_seq(s["gt"], p, s["frames"])
            res[s["name"]] = r
            t = timing.get(det, {}).get(s["name"], {})
            row = dict(det=det, group=s["group"], seq=s["name"], **mm.flat(r),
                       fps=round(t["frames"] / t["sec"], 1) if t.get("sec") else "")
            per_seq.append(row)
            c = count_eval(s, p, lines)
            if c:
                counting.append(dict(det=det, group=s["group"], seq=s["name"], **c))
        for grp, names in (("MOT17-test", [s["name"] for s in seqs if s["group"] == "MOT17-test"]),
                           ("external", [s["name"] for s in seqs if s["group"] == "external"])):
            got = [res[n] for n in names if n in res]
            if not got:
                continue
            fr = sum(timing.get(det, {}).get(n, {}).get("frames", 0) for n in names if n in res)
            sec = sum(timing.get(det, {}).get(n, {}).get("sec", 0) for n in names if n in res)
            cs = [c for c in counting if c["det"] == det and c["group"] == grp]
            summary.append(dict(det=det, group=grp, n_seq=len(got), **mm.flat(mm.combine(got)),
                                fps=round(fr / sec, 1) if sec else "",
                                count_gt=sum(c["gt"] for c in cs), count_pred=sum(c["pred"] for c in cs),
                                count_abs_err=sum(c["abs_err"] for c in cs), count_missed=sum(c["missed"] for c in cs),
                                count_extra=sum(c["extra"] for c in cs)))

    def dump(name, rows):
        if not rows:
            return
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
        print("->", os.path.join(OUT, name))

    dump("per_seq.csv", per_seq)
    dump("counting.csv", counting)
    dump("summary.csv", summary)


if __name__ == "__main__":
    main()
