import json, sys, time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Image as IPImage, display
from PIL import Image

ROOT = Path.cwd().parent if Path.cwd().name == "demo" else Path.cwd()
sys.path.insert(0, str(ROOT / "tools"))
import line_count_gt as lc  # bo dem qua vach dung trong danh gia
from ultralytics import YOLO

DATA = ROOT / "datasets"                          # PETS09-S2L1, Bach_Khoa_HD, ...
W_FT = ROOT / "weights" / "yolo26m_mot17ch.pt"    # YOLO26m fine-tune MOT17 + CrowdHuman
W_COCO = ROOT / "models" / "yolo26m.pt"           # YOLO26m COCO pretrained (khong co thi Ultralytics tu tai)
if not W_COCO.exists():
    W_COCO = "yolo26m.pt"
LINES = json.load(open(ROOT / "tools" / "lines.json", encoding="utf-8"))
OUT = ROOT / "demo" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = 0 if torch.cuda.is_available() else "cpu"
print("Thiet bi:", torch.cuda.get_device_name(0) if DEVICE == 0 else "CPU")
print("Weights fine-tune:", W_FT, "| ton tai:", W_FT.exists())

# ---------- Ham dung chung ----------
def iter_frames(source, start=1, n=None):
    # Doc frame tu thu muc anh (img1/000001.jpg ...) hoac file video / webcam (so 0).
    p = Path(str(source))
    if p.is_dir():
        files = sorted(p.glob("*.jpg")) + sorted(p.glob("*.png"))
        files = files[start - 1:] if n is None else files[start - 1:start - 1 + n]
        for i, f in enumerate(files, start=start):
            yield i, cv2.imread(str(f))
    else:
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
        i = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            i += 1
            if i < start:
                continue
            if n is not None and i >= start + n:
                break
            yield i, im
        cap.release()


class LineCounter:
    # Dem online, cung quy tac voi lc.count_crossings: foot point cua 1 ID doi phia vach va doan noi
    # 2 vi tri lien tiep cat doan AB; moi ID dem toi da 1 lan cho moi huong.
    def __init__(self, a, b):
        self.a, self.b, self.last, self.seen, self.events = a, b, {}, {}, []

    def update(self, frame, tid, p):
        s = lc.side(self.a, self.b, p)
        if s == 0:
            return
        if tid in self.last:
            ls, lp = self.last[tid]
            if np.sign(s) != np.sign(ls) and lc.seg_intersect_t(self.a, self.b, lp, p) is not None:
                d = "in" if s > 0 else "out"
                if d not in self.seen.setdefault(tid, set()):
                    self.seen[tid].add(d)
                    self.events.append((frame, tid, d))
        self.last[tid] = (s, p)

    def counts(self):
        n_in = sum(e[2] == "in" for e in self.events)
        return {"in": n_in, "out": len(self.events) - n_in, "total": len(self.events)}


def color(tid):
    rng = np.random.default_rng(int(tid) * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def draw(im, boxes, ids, trails, a, b, counter, flash):
    t = max(2, im.shape[1] // 640)
    cv2.line(im, a, b, (40, 40, 230), 2 * t)
    for (x1, y1, x2, y2), tid in zip(boxes.astype(int), ids):
        c = color(tid)
        cv2.rectangle(im, (x1, y1), (x2, y2), c, t)
        cv2.putText(im, str(tid), (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, c, t)
        pts = np.array(trails[tid][-30:], np.int32)
        if len(pts) > 1:
            cv2.polylines(im, [pts], False, c, t)
    k = counter.counts()
    txt = f"IN {k['in']}   OUT {k['out']}   TOTAL {k['total']}"
    cv2.rectangle(im, (0, 0), (int(330 * t / 1.5), int(36 * t / 1.5) + 8), (0, 0, 0), -1)
    cv2.putText(im, txt, (8, int(26 * t / 1.5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (0, 255, 255) if flash else (255, 255, 255), t)
    return im


def run_pipeline(source, line, weights=W_FT, tracker="bytetrack", start=1, n=None, conf=0.1, imgsz=960,
                 save_as=None, gif_step=3, gif_width=640):
    # Detect + track + dem; tra ve dict ket qua. save_as="ten" -> ghi outputs/ten.gif va ten.mp4.
    model = YOLO(str(weights))                    # model moi -> tracker moi (khong mang ID tu lan chay truoc)
    classes = [0] if len(model.names) > 1 else None  # model COCO: chi lop person
    counter, trails, gif, writer = None, {}, [], None
    ids_all, t_model, n_frames = set(), 0.0, 0
    for fr, im in iter_frames(source, start, n):
        H, W = im.shape[:2]
        if counter is None:
            a = (int(line[0] * W), int(line[1] * H)); b = (int(line[2] * W), int(line[3] * H))
            counter = LineCounter(a, b)
            if save_as:
                writer = cv2.VideoWriter(str(OUT / f"{save_as}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
        t0 = time.perf_counter()
        r = model.track(im, persist=True, tracker=f"{tracker}.yaml", classes=classes, conf=conf, imgsz=imgsz,
                        device=DEVICE, verbose=False)[0]
        t_model += time.perf_counter() - t0
        n_frames += 1
        boxes, ids = np.zeros((0, 4)), []
        if r.boxes is not None and r.boxes.id is not None:
            boxes, ids = r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist()
        before = len(counter.events)
        for (x1, y1, x2, y2), tid in zip(boxes, ids):
            p = ((x1 + x2) / 2, y2)  # foot point
            trails.setdefault(tid, []).append(p)
            counter.update(fr, tid, p)
            ids_all.add(tid)
        if save_as:
            vis = draw(im.copy(), boxes, ids, trails, a, b, counter, len(counter.events) > before)
            writer.write(vis)
            if (n_frames - 1) % gif_step == 0:
                h = int(vis.shape[0] * gif_width / vis.shape[1])
                gif.append(Image.fromarray(cv2.cvtColor(cv2.resize(vis, (gif_width, h)), cv2.COLOR_BGR2RGB)))
    if writer:
        writer.release()
    if gif:
        gif[0].save(OUT / f"{save_as}.gif", save_all=True, append_images=gif[1:], duration=80, loop=0, optimize=True)
    return dict(counts=counter.counts(), events=counter.events, n_ids=len(ids_all), frames=n_frames,
                fps=n_frames / t_model if t_model else 0.0, line_px=(counter.a, counter.b))


def gt_counts(seq_dir, line_px, start=1, n=None):
    # So luot qua vach tu ground truth (gt/gt.txt), cung bo dem.
    gt = lc.load_mot(str(Path(seq_dir) / "gt" / "gt.txt"), "gt")
    hi = gt[:, 0].max() if n is None else start + n - 1
    gt = gt[(gt[:, 0] >= start) & (gt[:, 0] <= hi)]
    ev = lc.count_crossings(lc.build_tracks(gt, "bottom"), *line_px)
    return lc.summarize(ev)

img_path = DATA / "Bach_Khoa_HD" / "Bach_Khoa_5" / "img1" / "000900.jpg"
im = cv2.imread(str(img_path))
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, (name, w) in zip(axes, [("COCO pretrained", W_COCO), ("Fine-tune MOT17+CH", W_FT)]):
    m = YOLO(str(w))
    r = m.predict(im, classes=[0] if len(m.names) > 1 else None, conf=0.25, imgsz=960, device=DEVICE, verbose=False)[0]
    ax.imshow(cv2.cvtColor(r.plot(labels=False, line_width=2), cv2.COLOR_BGR2RGB))
    ax.set_title(f"{name}: {len(r.boxes)} người (conf ≥ 0.25)")
    ax.axis("off")
plt.tight_layout(); plt.show()

seq = DATA / "PETS09-S2L1"
res = run_pipeline(seq / "img1", LINES["PETS09-S2L1"]["line"], tracker="bytetrack", save_as="pets09_bytetrack")
print(f"Du doan: {res['counts']}  |  GT: {gt_counts(seq, res['line_px'])}")
print(f"{res['frames']} frame, {res['n_ids']} ID, toc do detector + tracker: {res['fps']:.1f} FPS")
display(IPImage(filename=str(OUT / "pets09_bytetrack.gif")))

seq = DATA / "Bach_Khoa_HD" / "Bach_Khoa_4"
res = run_pipeline(seq / "img1", LINES["Bach_Khoa_4"]["line"], tracker="bytetrack", save_as="bk4_bytetrack", gif_step=4)
print(f"Du doan: {res['counts']}  |  GT: {gt_counts(seq, res['line_px'])}")
print(f"{res['frames']} frame, {res['n_ids']} ID, toc do: {res['fps']:.1f} FPS")
display(IPImage(filename=str(OUT / "bk4_bytetrack.gif")))

seq = DATA / "Bach_Khoa_HD" / "Bach_Khoa_4"
line = LINES["Bach_Khoa_4"]["line"]
rows = []
for tr in ["bytetrack", "botsort", "ocsort"]:
    r = run_pipeline(seq / "img1", line, tracker=tr)
    rows.append((tr, r["counts"]["in"], r["counts"]["out"], r["counts"]["total"], r["n_ids"], round(r["fps"], 1)))
gt = gt_counts(seq, r["line_px"])
print(f"{'Tracker':10s} {'IN':>4s} {'OUT':>4s} {'TOTAL':>6s} {'#ID':>5s} {'FPS':>6s}")
for t in rows:
    print(f"{t[0]:10s} {t[1]:4d} {t[2]:4d} {t[3]:6d} {t[4]:5d} {t[5]:6.1f}")
print(f"{'GT':10s} {gt['in']:4d} {gt['out']:4d} {gt['total']:6d}")

SOURCE = DATA / "pexels-shopping" / "img1"   # vd: r"D:\video\cua_thay.mp4" hoac 0 (webcam)
LINE = LINES["pexels-shopping"]["line"]      # vd: [0.5, 0.0, 0.5, 1.0]
N = 300

res = run_pipeline(SOURCE, LINE, tracker="bytetrack", n=N, save_as="custom")
print(f"Dem: {res['counts']}  |  {res['frames']} frame, {res['n_ids']} ID, {res['fps']:.1f} FPS")
print("Video ket qua:", OUT / "custom.mp4")
display(IPImage(filename=str(OUT / "custom.gif")))