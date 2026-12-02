# People counting with YOLO26 and multi-object tracking

Đếm người qua vạch ảo từ video camera theo mô hình tracking-by-detection:

```
video frame → YOLO26 (person) → tracker (ByteTrack / BoT-SORT / OC-SORT) → foot point cắt vạch → in / out
```

Bài tập lớn môn Xử lý số tín hiệu (HK261, Trường Đại học Bách Khoa – ĐHQG TP.HCM). Repo gồm pipeline
từ fine-tune detector đến tracking và counting, cùng các tool đánh giá detection, tracking và đếm.

## Kết quả chính

| | MOT17-test | External (5 video) |
|---|---|---|
| mAP50-95, YOLO26m fine-tune MOT17 + CrowdHuman | 0.663 | 0.453 |
| HOTA, YOLO26m · MOT17+CH + ByteTrack | 0.565 | 0.557 |
| HOTA, YOLO26m · MOT17+CH + BoT-SORT | 0.590 | 0.559 |

Đếm trên 8 video có vạch (89 lượt qua vạch GT), ByteTrack: 97 lượt dự đoán, tổng sai số 16, miss rate 10%,
duplicate rate 18%. Pipeline chạy 35–51 FPS trên RTX 3080 Laptop (ảnh 960 px, FP16).

## Cài đặt

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Weights YOLO26 COCO (`yolo26n/s/m/l.pt`) đặt trong `models/` (hoặc để Ultralytics tự tải).
Weights fine-tune `weights/yolo26m_mot17ch.pt` không nằm trong repo vì dung lượng (xem mục Releases nếu có).

## Cấu trúc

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

## Sử dụng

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

**Demo**: mở `demo/demo.ipynb`, chọn kernel `.venv` và chạy lần lượt các cell.

## Nhóm thực hiện

Nguyễn Gia Khiêm, Nguyễn Hoàng Nam Anh, Nguyễn Văn Minh, Nguyễn Phúc Hoan – GVHD: Đặng Nguyên Châu.
