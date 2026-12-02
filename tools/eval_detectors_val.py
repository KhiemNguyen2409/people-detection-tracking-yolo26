"""
Danh gia lai best.pt cua 8 cau hinh tren CUNG cac tap val de so sanh cong bang
(trong luc train, cau hinh mot17 dung val 134 anh MOT17, cau hinh mot17ch dung val 434 anh MOT17+CrowdHuman).

    python tools/eval_detectors_val.py            # -> runs/train/val_compare.csv
"""
import csv
import os

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALS = {
    "val_mot17": os.path.join(ROOT, "datasets", "mot17_yolo", "mot17_half.yaml"),
    "val_mot17ch": os.path.join(ROOT, "datasets", "mot17_ch.yaml"),
}
RUNS = [f"yolo26{v}_{d}" for v in "nsml" for d in ("mot17", "mot17ch")]


def main(imgsz=960, project=os.path.join(ROOT, "runs", "train")):
    rows = []
    for run in RUNS:
        w = os.path.join(project, run, "weights", "best.pt")
        if not os.path.exists(w):
            continue
        for vname, yaml in VALS.items():
            m = YOLO(w).val(data=yaml, imgsz=imgsz, batch=8, split="val", plots=False, verbose=False,
                            project=os.path.join(ROOT, "runs", "val"), name=f"{run}_{vname}", exist_ok=True)
            p, r, m50, m5095 = m.box.mp, m.box.mr, m.box.map50, m.box.map
            rows.append(dict(run=run, val=vname, P=round(p, 4), R=round(r, 4), mAP50=round(m50, 4),
                             **{"mAP50-95": round(m5095, 4)}, ms_per_img=round(m.speed["inference"], 2)))
            print(rows[-1], flush=True)
    out = os.path.join(project, "val_compare.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("->", out)


if __name__ == "__main__":
    main()
