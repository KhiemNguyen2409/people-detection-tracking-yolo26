"""
Tinh groundtruth dem nguoi qua vach (line-crossing) tu file tracking dinh dang MOTChallenge,
va (tuy chon) so sanh voi ket qua tracker cua nhom.

Y tuong:
    MOT17/MOT20 co GT tracking (box + ID tung nguoi tung frame) nhung KHONG co GT "so nguoi qua vach".
    Ta dat mot vach ao, lay quy dao diem chan (bottom-center) cua moi ID trong gt.txt,
    dem ID nao cat qua vach -> do la count GT chinh xac.
    Chay CUNG quy tac dem do tren file output cua tracker -> so sanh duoc:
        - sai so dem (|pred - gt|)
        - so lan dem dung / bo sot / dem thua (dem trung do ID switch, false track)

Dinh dang MOT (moi dong):
    GT  : frame, id, left, top, width, height, flag, class, visibility
    Pred: frame, id, left, top, width, height, conf, -1, -1, -1

Vach: 2 diem, toa do CHUAN HOA (0..1) theo kich thuoc anh, vd "0,0.6,1,0.6" = vach ngang o 60% chieu cao.
Chieu "in"  = di tu phia ben trai sang ben phai cua vector A->B (trong he toa do anh, y huong xuong).
     "out" = chieu nguoc lai.
     Voi vach ngang A=(0,y) -> B=(1,y): "in" = di tu tren xuong duoi.

Vi du:
    # Chi tinh GT dem cho 1 sequence
    python tools/line_count_gt.py --seq datasets/MOT17/train/MOT17-04-FRCNN --line 0,0.55,1,0.55

    # Dung vach da cau hinh san trong tools/lines_mot17.json
    python tools/line_count_gt.py --seq datasets/MOT17/train/MOT17-04-FRCNN --lines-json tools/lines_mot17.json

    # So sanh voi output tracker (MOT format)
    python tools/line_count_gt.py --seq datasets/MOT17/train/MOT17-04-FRCNN --lines-json tools/lines_mot17.json \
        --pred results/bytetrack/MOT17-04-FRCNN.txt

    # Xuat anh preview (frame dau + vach + quy dao GT) de kiem tra vi tri vach
    python tools/line_count_gt.py --seq ... --line ... --preview out/preview_04.jpg
"""

from __future__ import annotations

import argparse
import configparser
import csv
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict

import numpy as np


# ----------------------------------------------------------------------------- IO

def read_seqinfo(seq_dir: str) -> dict:
    cfg = configparser.ConfigParser()
    path = os.path.join(seq_dir, "seqinfo.ini")
    if not cfg.read(path):
        raise FileNotFoundError(f"Khong tim thay {path}")
    s = cfg["Sequence"]
    return {
        "name": s.get("name"),
        "imDir": s.get("imDir", "img1"),
        "frameRate": float(s.get("frameRate", 30)),
        "seqLength": int(s.get("seqLength", 0)),
        "imWidth": int(s.get("imWidth")),
        "imHeight": int(s.get("imHeight")),
        "imExt": s.get("imExt", ".jpg"),
    }


def load_mot(path: str, kind: str, min_vis: float = 0.0) -> np.ndarray:
    """Tra ve mang (N, 6): frame, id, left, top, w, h. Loc theo kind."""
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    if data.size == 0:
        return np.zeros((0, 6))
    if kind == "gt":
        keep = data[:, 6] == 1  # flag==1: entry duoc tinh khi danh gia
        if is_mot16_gt(data):
            # MOT16/17/20: col 8 = class (1 = pedestrian), col 9 = visibility
            keep &= data[:, 7] == 1
            if data.shape[1] > 8:
                keep &= data[:, 8] >= min_vis
        # MOT15 (vd PETS09-S2L1): col 8-10 la toa do the gioi, khong co class -> chi loc flag
        data = data[keep]
    return data[:, :6]


def is_mot16_gt(data: np.ndarray) -> bool:
    """Phan biet GT MOT16/17/20 (class nguyen 1..12, visibility 0..1) voi MOT15 (toa do the gioi)."""
    if data.shape[1] < 9:
        return False
    cls, vis = data[:, 7], data[:, 8]
    return bool(np.all(cls == np.round(cls)) and np.all((cls >= 1) & (cls <= 12))
                and np.all((vis >= 0) & (vis <= 1)))


def build_tracks(data: np.ndarray, ref: str) -> dict[int, np.ndarray]:
    """id -> mang (T, 3): frame, x, y cua diem tham chieu, sap xep theo frame."""
    if ref == "bottom":
        x = data[:, 2] + data[:, 4] / 2.0
        y = data[:, 3] + data[:, 5]
    elif ref == "center":
        x = data[:, 2] + data[:, 4] / 2.0
        y = data[:, 3] + data[:, 5] / 2.0
    else:
        raise ValueError(ref)
    pts = np.stack([data[:, 0], x, y], axis=1)
    tracks: dict[int, list] = defaultdict(list)
    for tid, row in zip(data[:, 1].astype(int), pts):
        tracks[tid].append(row)
    return {tid: np.array(sorted(rows, key=lambda r: r[0])) for tid, rows in tracks.items()}


# ----------------------------------------------------------------------------- geometry

def side(a, b, p) -> float:
    """>0: p nam ben phai vector a->b (toa do anh, y xuong); <0: ben trai."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def seg_intersect_t(a, b, p, q):
    """Neu doan pq cat doan ab, tra ve vi tri cat theo tham so t in [0,1] tren ab; nguoc lai None."""
    r = (b[0] - a[0], b[1] - a[1])
    s = (q[0] - p[0], q[1] - p[1])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    ap = (p[0] - a[0], p[1] - a[1])
    t = (ap[0] * s[1] - ap[1] * s[0]) / den
    u = (ap[0] * r[1] - ap[1] * r[0]) / den
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return t
    return None


# ----------------------------------------------------------------------------- counting

@dataclass
class Crossing:
    id: int
    frame: int          # frame dau tien sau khi da sang phia ben kia
    direction: str      # "in" | "out"
    t: float            # vi tri cat tren vach (0 = A, 1 = B)


def count_crossings(tracks: dict[int, np.ndarray], a, b, once_per_direction: bool = True) -> list[Crossing]:
    """
    Dem su kien cat vach.
    once_per_direction=True: moi ID chi duoc dem toi da 1 lan "in" va 1 lan "out"
    (chong dem lap khi box rung qua lai quanh vach). Ap dung GIONG NHAU cho GT va pred.
    """
    events: list[Crossing] = []
    for tid, tr in tracks.items():
        last_side = 0.0
        last_pt = None
        seen_dirs = set()
        for f, x, y in tr:
            s = side(a, b, (x, y))
            if s == 0:
                continue
            if last_pt is not None and np.sign(s) != np.sign(last_side):
                t = seg_intersect_t(a, b, last_pt, (x, y))
                if t is not None:
                    d = "in" if s > 0 else "out"
                    if not (once_per_direction and d in seen_dirs):
                        events.append(Crossing(int(tid), int(f), d, float(t)))
                        seen_dirs.add(d)
            last_side, last_pt = s, (x, y)
    events.sort(key=lambda e: e.frame)
    return events


def summarize(events: list[Crossing]) -> dict:
    n_in = sum(e.direction == "in" for e in events)
    n_out = sum(e.direction == "out" for e in events)
    return {"in": n_in, "out": n_out, "total": n_in + n_out}


def match_events(gt: list[Crossing], pred: list[Crossing], frame_tol: int, pos_tol: float):
    """
    Ghep su kien GT <-> pred (cung chieu, |frame| <= frame_tol, |t| <= pos_tol), greedy theo do lech frame.
    Tra ve (matches, missed_gt, extra_pred).
        missed_gt  = bo sot (nguoi that qua vach nhung he thong khong dem)
        extra_pred = dem thua (dem trung do ID switch / false track)
    """
    cands = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            if g.direction != p.direction:
                continue
            df = abs(g.frame - p.frame)
            dt = abs(g.t - p.t)
            if df <= frame_tol and dt <= pos_tol:
                cands.append((df + dt, i, j))
    cands.sort()
    used_g, used_p, matches = set(), set(), []
    for _, i, j in cands:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        matches.append((gt[i], pred[j]))
    missed = [g for i, g in enumerate(gt) if i not in used_g]
    extra = [p for j, p in enumerate(pred) if j not in used_p]
    return matches, missed, extra


# ----------------------------------------------------------------------------- preview

def draw_preview(seq_dir, info, tracks, a, b, events, out_path):
    import cv2

    img_path = os.path.join(seq_dir, info["imDir"], f"{1:06d}{info['imExt']}")
    img = cv2.imread(img_path)
    if img is None:
        print(f"[!] Khong doc duoc {img_path} (chua tai anh?) -> ve tren nen den", file=sys.stderr)
        img = np.zeros((info["imHeight"], info["imWidth"], 3), np.uint8)
    crossed = {e.id for e in events}
    for tid, tr in tracks.items():
        pts = tr[:, 1:3].astype(np.int32).reshape(-1, 1, 2)
        color = (0, 200, 255) if tid in crossed else (160, 160, 160)
        cv2.polylines(img, [pts], False, color, 2 if tid in crossed else 1)
    A = tuple(int(v) for v in a)
    B = tuple(int(v) for v in b)
    cv2.line(img, A, B, (0, 0, 255), 4)
    h, w = img.shape[:2]
    for label, P in (("A", A), ("B", B)):
        pos = (min(max(P[0], 5), w - 40), min(max(P[1] - 10, 35), h - 10))
        cv2.putText(img, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    s = summarize(events)
    cv2.putText(img, f"{info['name']}  GT in={s['in']} out={s['out']} total={s['total']}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, img)
    print(f"Preview: {out_path}")


# ----------------------------------------------------------------------------- main

def seq_key(name: str) -> str:
    """MOT17-04-FRCNN -> MOT17-04 (GT giong nhau giua DPM/FRCNN/SDP)."""
    parts = name.split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else name


def parse_line(s: str):
    v = [float(x) for x in s.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("--line can 4 so: x1,y1,x2,y2 (chuan hoa 0..1)")
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True, help="Thu muc sequence (chua seqinfo.ini, gt/gt.txt)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--line", type=parse_line, help="x1,y1,x2,y2 chuan hoa 0..1")
    g.add_argument("--lines-json", help="JSON {\"MOT17-04\": [x1,y1,x2,y2], ...}")
    ap.add_argument("--gt", help="Duong dan gt.txt (mac dinh <seq>/gt/gt.txt)")
    ap.add_argument("--pred", help="File output tracker (MOT format) de so sanh")
    ap.add_argument("--ref", choices=["bottom", "center"], default="bottom", help="Diem tham chieu cua box")
    ap.add_argument("--min-vis", type=float, default=0.0, help="Bo box GT co visibility < nguong")
    ap.add_argument("--all-crossings", action="store_true",
                    help="Dem moi lan cat vach (mac dinh: moi ID toi da 1 lan moi chieu)")
    ap.add_argument("--frame-tol", type=float, default=1.0, help="Dung sai ghep su kien, don vi GIAY")
    ap.add_argument("--pos-tol", type=float, default=0.1, help="Dung sai vi tri tren vach (ty le 0..1)")
    ap.add_argument("--preview", help="Luu anh preview vach + quy dao GT")
    ap.add_argument("--events-csv", help="Luu danh sach su kien GT ra CSV")
    ap.add_argument("--json-out", help="Luu ket qua tong hop ra JSON")
    args = ap.parse_args()

    info = read_seqinfo(args.seq)
    W, H = info["imWidth"], info["imHeight"]

    if args.line:
        ln = args.line
    else:
        with open(args.lines_json, encoding="utf-8") as f:
            lines = json.load(f)
        key = seq_key(info["name"])
        ln = lines.get(info["name"]) or lines.get(key)
        if ln is None:
            sys.exit(f"Khong co vach cho {info['name']} / {key} trong {args.lines_json}")
        if isinstance(ln, dict):
            ln = ln["line"]
    a = (ln[0] * W, ln[1] * H)
    b = (ln[2] * W, ln[3] * H)

    gt_path = args.gt or os.path.join(args.seq, "gt", "gt.txt")
    once = not args.all_crossings
    gt_tracks = build_tracks(load_mot(gt_path, "gt", args.min_vis), args.ref)
    gt_events = count_crossings(gt_tracks, a, b, once)
    gt_sum = summarize(gt_events)

    result = {
        "sequence": info["name"],
        "line_norm": ln,
        "ref_point": args.ref,
        "n_gt_ids": len(gt_tracks),
        "gt": gt_sum,
    }
    print(f"== {info['name']}  ({W}x{H}, {info['seqLength']} frames @ {info['frameRate']:.0f} fps)")
    print(f"   Vach (norm): {ln}   diem tham chieu: {args.ref}")
    print(f"   GT: {len(gt_tracks)} ID  ->  in={gt_sum['in']}  out={gt_sum['out']}  total={gt_sum['total']}")

    if args.pred:
        pr_tracks = build_tracks(load_mot(args.pred, "pred"), args.ref)
        pr_events = count_crossings(pr_tracks, a, b, once)
        pr_sum = summarize(pr_events)
        ftol = int(round(args.frame_tol * info["frameRate"]))
        matches, missed, extra = match_events(gt_events, pr_events, ftol, args.pos_tol)
        n_gt = max(gt_sum["total"], 1)
        cmp_ = {
            "pred": pr_sum,
            "count_error_total": pr_sum["total"] - gt_sum["total"],
            "abs_error_total": abs(pr_sum["total"] - gt_sum["total"]),
            "rel_error_total": abs(pr_sum["total"] - gt_sum["total"]) / n_gt,
            "count_error_in": pr_sum["in"] - gt_sum["in"],
            "count_error_out": pr_sum["out"] - gt_sum["out"],
            "matched": len(matches),
            "missed": len(missed),
            "extra": len(extra),
            "miss_rate": len(missed) / n_gt,
            "duplicate_or_false_rate": len(extra) / max(pr_sum["total"], 1),
            "count_precision": len(matches) / max(pr_sum["total"], 1),
            "count_recall": len(matches) / n_gt,
        }
        result["compare"] = cmp_
        print(f"   Pred: {len(pr_tracks)} ID -> in={pr_sum['in']}  out={pr_sum['out']}  total={pr_sum['total']}")
        print(f"   Sai so dem: {cmp_['count_error_total']:+d}  (|e|/GT = {cmp_['rel_error_total']:.1%})")
        print(f"   Ghep su kien (tol {args.frame_tol}s, {args.pos_tol:.0%} vach): dung={len(matches)}  "
              f"bo sot={len(missed)} ({cmp_['miss_rate']:.1%})  dem thua/trung={len(extra)} "
              f"({cmp_['duplicate_or_false_rate']:.1%})")

    if args.events_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.events_csv)), exist_ok=True)
        with open(args.events_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "frame", "direction", "t"])
            w.writeheader()
            for e in gt_events:
                w.writerow(asdict(e))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    if args.preview:
        draw_preview(args.seq, info, gt_tracks, a, b, gt_events, args.preview)


if __name__ == "__main__":
    main()
