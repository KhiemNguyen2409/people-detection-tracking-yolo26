"""
E2 - So tracker voi detector CO DINH (FT m - MOT17+CrowdHuman, runs/train/yolo26m_mot17ch/weights/best.pt,
chon theo val sau E1).

Tracker (Ultralytics 8.4, tham so MAC DINH, khong ReID): bytetrack, botsort (GMC sparseOptFlow), ocsort.
Danh gia tren MOT17-test (nua sau 7 sequence) va video ngoai (PETS09, pexels, Bach_Khoa_1/4/5).

    python tools/run_e2.py
Ket qua: results/e2/{default/<tracker>.yaml, pred/<tracker>_default/, per_seq.csv, summary.csv, counting.csv}
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mot_metrics as mm  # noqa: E402
from run_e1 import build_seqs, count_eval, run_track  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e2")
DET = os.path.join(ROOT, "runs", "train", "yolo26m_mot17ch", "weights", "best.pt")
TRACKERS = ["bytetrack", "botsort", "ocsort"]

# ----------------------------------------------------------------------------- helpers

def default_cfg(tracker):
    import ultralytics
    p = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", f"{tracker}.yaml")
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "with_reid" in cfg:
        cfg["with_reid"] = False
    return cfg


def write_cfg(cfg, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def track_and_eval(cfg_path, seqs, pred_dir, args):
    """Chay tracker tren cac seq, tra ve ({seq: ket qua}, {seq: {frames, sec}})."""
    os.makedirs(pred_dir, exist_ok=True)
    per, timing = {}, {}
    for s in seqs:
        p = os.path.join(pred_dir, s["name"] + ".txt")
        tpath = p + ".time.json"
        if not os.path.exists(p) or args.force:
            rows, n, sec = run_track(DET, None, s, args, cfg_path)
            with open(p, "w") as f:
                for r in rows:
                    f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},-1,-1,-1\n")
            json.dump({"frames": n, "sec": sec}, open(tpath, "w"))
        timing[s["name"]] = json.load(open(tpath)) if os.path.exists(tpath) else {}
        per[s["name"]] = mm.evaluate_seq(s["gt"], p, s["frames"])
    return per, timing


def dump(name, rows):
    if not rows:
        return
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    print("->", os.path.join(OUT, name), flush=True)


# ----------------------------------------------------------------------------- test

def test(trackers, args):
    seqs = build_seqs()
    lines = json.load(open(os.path.join(ROOT, "tools", "lines.json"), encoding="utf-8"))
    per_rows, sum_rows, cnt_rows = [], [], []
    for tr in trackers:
        name = f"{tr}_default"  # giu ten cu: results/e2/pred/<tracker>_default, cot 'tracker' trong csv
        cfg_path = write_cfg(default_cfg(tr), os.path.join(OUT, "default", f"{tr}.yaml"))
        pred_dir = os.path.join(OUT, "pred", name)
        per, timing = track_and_eval(cfg_path, seqs, pred_dir, args)
        cs = []
        for s in seqs:
            t = timing.get(s["name"], {})
            per_rows.append(dict(tracker=name, group=s["group"], seq=s["name"], **mm.flat(per[s["name"]]),
                                 fps=round(t["frames"] / t["sec"], 1) if t.get("sec") else ""))
            c = count_eval(s, os.path.join(pred_dir, s["name"] + ".txt"), lines)
            if c:
                cs.append(dict(tracker=name, group=s["group"], seq=s["name"], **c))
        cnt_rows += cs
        for grp in ("MOT17-test", "external"):
            names = [s["name"] for s in seqs if s["group"] == grp]
            fr = sum(timing[n].get("frames", 0) for n in names)
            sec = sum(timing[n].get("sec", 0) for n in names)
            g = [c for c in cs if c["group"] == grp]
            sum_rows.append(dict(tracker=name, group=grp, **mm.flat(mm.combine([per[n] for n in names])),
                                 fps=round(fr / sec, 1) if sec else "",
                                 count_gt=sum(c["gt"] for c in g), count_pred=sum(c["pred"] for c in g),
                                 count_abs_err=sum(c["abs_err"] for c in g),
                                 count_missed=sum(c["missed"] for c in g), count_extra=sum(c["extra"] for c in g)))
        print(f"[{name}] xong", flush=True)
        dump("per_seq.csv", per_rows)
        dump("counting.csv", cnt_rows)
        dump("summary.csv", sum_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trackers", nargs="+", default=TRACKERS, choices=TRACKERS)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    test(args.trackers, args)


if __name__ == "__main__":
    main()
