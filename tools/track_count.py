"""
Dem nguoi qua vach tren mot video / thu muc anh: YOLO26 detect -> tracker (ByteTrack/BoT-SORT/OC-SORT)
-> dem foot point cua moi ID cat qua vach (cung quy tac dem voi tools/line_count_gt.py).

    python tools/track_count.py --source video.mp4 --line 0.5 0.0 0.5 1.0
    python tools/track_count.py --source datasets/PETS09-S2L1/img1 --line-key PETS09-S2L1 --tracker botsort
    python tools/track_count.py --source frames/ --weights runs/train/yolo26m_mot17ch/weights/best.pt

--line x1 y1 x2 y2: hai dau vach, toa do chuan hoa theo kich thuoc anh (0..1). Huong "in"/"out" xac dinh
theo phia cua foot point so voi vector A -> B.
Ra: <out>/tracks.txt (dinh dang MOTChallenge) va <out>/crossings.csv (id, frame, huong, vi tri tren vach).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import line_count_gt as lc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="Video, thu muc anh hoac duong dan anh")
    ap.add_argument("--weights", default="yolo26m.pt",
                    help="Weights detector (mac dinh: YOLO26m COCO, tu tai; ban fine-tune: runs/train/.../best.pt)")
    ap.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "botsort", "ocsort"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    g.add_argument("--line-key", help="Ten vach trong tools/lines.json")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "track_count"))
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.line_key:
        lines = json.load(open(os.path.join(ROOT, "tools", "lines.json"), encoding="utf-8"))
        args.line = lines[args.line_key]["line"]

    model = YOLO(args.weights)
    coco = len(model.names) > 1  # model COCO: chi giu lop person (0)
    rows, size, n_frames = [], None, 0
    results = model.track(args.source, stream=True, persist=True, tracker=f"{args.tracker}.yaml",
                          classes=[0] if coco else None, conf=args.conf, imgsz=args.imgsz,
                          device=args.device, quantize=16, verbose=False)
    for fr, r in enumerate(results, start=1):
        size, n_frames = r.orig_shape, fr  # orig_shape = (H, W)
        b = r.boxes
        if b is None or b.id is None:
            continue
        for (x1, y1, x2, y2), tid, c in zip(b.xyxy.cpu().numpy(), b.id.int().cpu().numpy(), b.conf.cpu().numpy()):
            rows.append((fr, int(tid), x1, y1, x2 - x1, y2 - y1, float(c)))
    if size is None:
        sys.exit("Khong doc duoc frame nao tu --source")

    H, W = size
    x1, y1, x2, y2 = args.line
    a, b = (x1 * W, y1 * H), (x2 * W, y2 * H)
    data = np.array([r[:6] for r in rows], dtype=float).reshape(-1, 6)
    events = lc.count_crossings(lc.build_tracks(data, "bottom"), a, b) if len(data) else []

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "tracks.txt"), "w") as f:
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},-1,-1,-1\n")
    with open(os.path.join(args.out, "crossings.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "frame", "direction", "t_on_line"])
        for e in events:
            w.writerow([e.id, e.frame, e.direction, round(e.t, 3)])
    print(f"frames: {n_frames}, tracks: {len({r[1] for r in rows})}, crossings: {lc.summarize(events)}")
    print("->", args.out)


if __name__ == "__main__":
    main()
