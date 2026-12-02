# People counting with YOLO26 and multi-object tracking

[English](#english) · [Tiếng Việt](#tiếng-việt)

```
video frame → YOLO26 (person) → tracker (ByteTrack / BoT-SORT / OC-SORT) → foot point crosses line → in / out
```

---

## English

Counting people who cross a virtual line in camera video, following the tracking-by-detection approach.
Course project for Digital Signal Processing (semester 261, Ho Chi Minh City University of Technology – VNU-HCM).
The repository contains the pipeline from detector fine-tuning to tracking and counting, plus the tools used to
evaluate detection, tracking and counting.

### Main results

| | MOT17-test | External (5 videos) |
|---|---|---|
| mAP50-95, YOLO26m fine-tuned on MOT17 + CrowdHuman | 0.663 | 0.453 |
| HOTA, YOLO26m · MOT17+CH + ByteTrack | 0.565 | 0.557 |
| HOTA, YOLO26m · MOT17+CH + BoT-SORT | 0.590 | 0.559 |

Counting on 8 videos with a counting line (89 ground-truth crossings), ByteTrack: 97 predicted crossings, total
absolute error 16, miss rate 10%, duplicate rate 18%. The pipeline runs at 35–51 FPS on an RTX 3080 Laptop GPU
(960 px input, FP16).

### Installation

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

COCO weights (`yolo26n/s/m/l.pt`) go in `models/` (or let Ultralytics download them).
The fine-tuned weights `weights/yolo26m_mot17ch.pt` are not stored in the repository because of their size
(see Releases if available).

### Structure

```
tools/
  mot17_to_yolo.py        MOT17 → YOLO, temporal half split (train / val / MOT17-test)
  crowdhuman_to_yolo.py   CrowdHuman → YOLO, MOT17 ×3 + 2,500 CrowdHuman images
  train_detector.py       fine-tune YOLO26 n/s/m/l on MOT17 and MOT17+CH
  eval_detectors_val.py   compare the 8 fine-tuned models on the same validation set
  track_count.py          detect + track + count line crossings on any video / image folder
  eval_detection_test.py  P, R, F1, mAP50, mAP50-95, PR curves, latency
  run_e1.py               E1: 12 detectors + ByteTrack (HOTA, IDF1, IDSW, counting, FPS)
  run_e2.py               E2: ByteTrack / BoT-SORT / OC-SORT on the selected detector
  mot_metrics.py          HOTA, CLEAR (MOTA, IDSW), IDF1 – re-implementation following TrackEval
  line_count_gt.py        foot-point line-crossing counter, matching of GT ↔ predicted crossings
  lines.json              counting line per video (normalised coordinates 0..1)
demo/demo.ipynb           demo notebook
```

### Usage

**Count people in a video**

```bash
python tools/track_count.py --source video.mp4 --line 0.5 0.0 0.5 1.0 \
       --weights weights/yolo26m_mot17ch.pt --tracker bytetrack
```

Outputs: `runs/track_count/tracks.txt` (MOTChallenge format) and `crossings.csv` (ID, frame, in/out direction).

**Training**

```bash
python tools/mot17_to_yolo.py --export-test          # needs MOT17 in datasets/MOT17/train
python tools/crowdhuman_to_yolo.py                   # needs CrowdHuman in datasets/CrowdHuman
python tools/train_detector.py --models m --datasets mot17ch
python tools/train_detector.py --models n --epochs 1 --fraction 0.004 --name-suffix _smoke   # quick test
```

**Evaluation**

```bash
python tools/eval_detection_test.py
python tools/run_e1.py
python tools/run_e2.py
```

Evaluation data needs MOTChallenge-format ground truth (`<seq>/gt/gt.txt`, `seqinfo.ini`, `img1/`) in
`datasets/` (MOT17 half split, PETS09-S2L1, pexels-shopping, our own videos).

### Demo notebook

`demo/demo.ipynb` runs the whole pipeline and shows the results inline (animated GIF, plus an MP4 in
`demo/outputs/`).

| Part | Content |
|---|---|
| 0 | Setup: load the models, helper functions (online line counter using the same rule as `line_count_gt.py`) |
| 1 | Detection: COCO pretrained vs. fine-tuned YOLO26m on a crowded frame |
| 2 | Tracking + counting on PETS09-S2L1, compared with ground truth |
| 3 | Tracking + counting on our campus video (Bach Khoa 4) |
| 4 | ByteTrack vs. BoT-SORT vs. OC-SORT on the same video (counts, number of IDs, FPS) |
| 5 | Any video: set `SOURCE` (video file, image folder, or `0` for webcam) and `LINE = [x1, y1, x2, y2]` |

Requirements: a CUDA GPU (CPU works but is slow), `weights/yolo26m_mot17ch.pt`, and for parts 1–4 the
sequences in `datasets/` (`PETS09-S2L1`, `Bach_Khoa_HD/Bach_Khoa_4`, `Bach_Khoa_HD/Bach_Khoa_5`,
`pexels-shopping`). Open the notebook in VS Code or Jupyter, select the `.venv` kernel and run the cells in order;
part 0 must run first, the other parts are independent. The full notebook takes about 8 minutes on an
RTX 3080 Laptop. Results from our run: PETS09 15 counted vs. 15 ground truth; Bach Khoa 4 23–24 vs. 24.

### Team

Nguyễn Gia Khiêm, Nguyễn Hoàng Nam Anh, Nguyễn Văn Minh, Nguyễn Phúc Hoan – supervisor: Đặng Nguyên Châu.

---

## Tiếng Việt

Đếm người qua vạch ảo từ video camera theo mô hình tracking-by-detection.
Bài tập lớn môn Xử lý số tín hiệu (HK261, Trường Đại học Bách Khoa – ĐHQG TP.HCM). Repo gồm pipeline
từ fine-tune detector đến tracking và counting, cùng các tool đánh giá detection, tracking và đếm.

### Kết quả chính

| | MOT17-test | External (5 video) |
|---|---|---|
| mAP50-95, YOLO26m fine-tune MOT17 + CrowdHuman | 0.663 | 0.453 |
| HOTA, YOLO26m · MOT17+CH + ByteTrack | 0.565 | 0.557 |
| HOTA, YOLO26m · MOT17+CH + BoT-SORT | 0.590 | 0.559 |

Đếm trên 8 video có vạch (89 lượt qua vạch GT), ByteTrack: 97 lượt dự đoán, tổng sai số 16, miss rate 10%,
duplicate rate 18%. Pipeline chạy 35–51 FPS trên RTX 3080 Laptop (ảnh 960 px, FP16).

### Cài đặt

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Weights YOLO26 COCO (`yolo26n/s/m/l.pt`) đặt trong `models/` (hoặc để Ultralytics tự tải).
Weights fine-tune `weights/yolo26m_mot17ch.pt` không nằm trong repo vì dung lượng (xem mục Releases nếu có).

### Cấu trúc

```
tools/
  mot17_to_yolo.py        MOT17 → YOLO, chia half split theo thời gian (train / val / MOT17-test)
  crowdhuman_to_yolo.py   CrowdHuman → YOLO, ghép MOT17 ×3 + 2.500 ảnh CrowdHuman
  train_detector.py       fine-tune YOLO26 n/s/m/l trên MOT17 và MOT17+CH
  eval_detectors_val.py   so 8 mô hình fine-tune trên cùng tập val
  track_count.py          detect + track + đếm qua vạch cho video / thư mục ảnh bất kỳ
  eval_detection_test.py  P, R, F1, mAP50, mAP50-95, PR curve, latency
  run_e1.py               E1: 12 detector + ByteTrack (HOTA, IDF1, IDSW, đếm, FPS)
  run_e2.py               E2: ByteTrack / BoT-SORT / OC-SORT trên detector đã chọn
  mot_metrics.py          HOTA, CLEAR (MOTA, IDSW), IDF1 – cài đặt lại theo TrackEval
  line_count_gt.py        đếm qua vạch bằng foot point, ghép sự kiện đếm GT ↔ dự đoán
  lines.json              vạch đếm của từng video (toạ độ chuẩn hoá 0..1)
demo/demo.ipynb           notebook demo
```

### Sử dụng

**Đếm người trên một video**

```bash
python tools/track_count.py --source video.mp4 --line 0.5 0.0 0.5 1.0 \
       --weights weights/yolo26m_mot17ch.pt --tracker bytetrack
```

Kết quả: `runs/track_count/tracks.txt` (định dạng MOTChallenge) và `crossings.csv` (ID, frame, hướng in/out).

**Huấn luyện**

```bash
python tools/mot17_to_yolo.py --export-test          # cần MOT17 tại datasets/MOT17/train
python tools/crowdhuman_to_yolo.py                   # cần CrowdHuman tại datasets/CrowdHuman
python tools/train_detector.py --models m --datasets mot17ch
python tools/train_detector.py --models n --epochs 1 --fraction 0.004 --name-suffix _smoke   # chạy thử
```

**Đánh giá**

```bash
python tools/eval_detection_test.py
python tools/run_e1.py
python tools/run_e2.py
```

Dữ liệu đánh giá cần có ground truth theo định dạng MOTChallenge (`<seq>/gt/gt.txt`, `seqinfo.ini`, `img1/`)
trong `datasets/` (MOT17 half split, PETS09-S2L1, pexels-shopping, video tự quay).

### Notebook demo

`demo/demo.ipynb` chạy toàn bộ pipeline và hiển thị kết quả ngay trong notebook (ảnh GIF động, kèm file MP4 trong
`demo/outputs/`).

| Phần | Nội dung |
|---|---|
| 0 | Cài đặt: nạp model, các hàm dùng chung (bộ đếm qua vạch online, cùng quy tắc với `line_count_gt.py`) |
| 1 | Detection: YOLO26m COCO pretrained so với bản fine-tune trên một frame đông người |
| 2 | Tracking + counting trên PETS09-S2L1, so với ground truth |
| 3 | Tracking + counting trên video tự quay tại campus (Bach Khoa 4) |
| 4 | So sánh ByteTrack, BoT-SORT và OC-SORT trên cùng video (số đếm, số ID, FPS) |
| 5 | Video bất kỳ: đặt `SOURCE` (file video, thư mục ảnh, hoặc `0` cho webcam) và `LINE = [x1, y1, x2, y2]` |

Yêu cầu: GPU CUDA (CPU vẫn chạy được nhưng chậm), file `weights/yolo26m_mot17ch.pt`, và với phần 1–4 là các
sequence trong `datasets/` (`PETS09-S2L1`, `Bach_Khoa_HD/Bach_Khoa_4`, `Bach_Khoa_HD/Bach_Khoa_5`,
`pexels-shopping`). Mở notebook bằng VS Code hoặc Jupyter, chọn kernel `.venv` và chạy lần lượt các cell; phần 0
phải chạy trước, các phần còn lại độc lập với nhau. Chạy toàn bộ mất khoảng 8 phút trên RTX 3080 Laptop. Kết quả
lần chạy của nhóm: PETS09 đếm 15 so với GT 15; Bach Khoa 4 đếm 23–24 so với GT 24.

### Nhóm thực hiện

Nguyễn Gia Khiêm, Nguyễn Hoàng Nam Anh, Nguyễn Văn Minh, Nguyễn Phúc Hoan – GVHD: Đặng Nguyên Châu.
