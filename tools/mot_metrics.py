"""
Chi so tracking HOTA / CLEAR (MOTA) / Identity (IDF1), cai dat lai theo dung thuat toan cua TrackEval
(Luiten et al., github.com/JonathonLuiten/TrackEval), dung `lap` thay scipy cho bai toan ghep cap.

    - HOTA: trung binh tren 19 nguong alpha = 0.05..0.95 (DetA, AssA, LocA, HOTA).
    - CLEAR: nguong IoU 0.5, uu tien giu cap ghep cua frame truoc (giong TrackEval) -> MOTA, MOTP, IDSW, MT/PT/ML.
    - Identity: ghep ID toan cuc (IoU >= 0.5) -> IDF1, IDP, IDR.
    - Tien xu ly MOT17 (giong MotChallenge2DBox): box du doan khop (IoU >= 0.5, Hungarian) voi GT lop distractor
      (2 person_on_vehicle, 7 static_person, 8 distractor, 12 reflection) bi bo; GT chi giu lop 1 va flag != 0.
      Voi GT khong phai MOT16/17 (PETS09, video tu gan nhan) moi box GT co flag == 1 deu la pedestrian.

    python tools/mot_metrics.py --gt <gt.txt> --pred <pred.txt>        # in ket qua 1 sequence
    python tools/mot_metrics.py --selftest                              # GT vs GT phai ra 1.0
"""
from __future__ import annotations

import argparse
import os
import sys

import lap
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from line_count_gt import is_mot16_gt  # noqa: E402

EPS = np.finfo("float").eps
ALPHAS = np.arange(0.05, 0.99, 0.05)  # 19 nguong
DISTRACTOR = (2, 7, 8, 12)


# ----------------------------------------------------------------------------- utils

def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    out = np.zeros_like(inter)
    m = union > 0 + EPS
    out[m] = inter[m] / union[m]
    return out


def max_assign(score: np.ndarray):
    """Ghep cap toi da tong diem (tuong duong scipy linear_sum_assignment(-score)). Tra ve (rows, cols)."""
    if score.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    _, x, _ = lap.lapjv(-score.astype(np.float64), extend_cost=True)
    rows = np.where(x >= 0)[0]
    return rows, x[rows]


# ----------------------------------------------------------------------------- data

def load_sequence(gt_path: str, pred_path: str, num_frames: int | None = None) -> dict:
    """Doc GT + pred, tien xu ly, tra ve du lieu theo tung frame (ID danh lai 0..N-1)."""
    gt = np.loadtxt(gt_path, delimiter=",", ndmin=2)
    pred = np.loadtxt(pred_path, delimiter=",", ndmin=2) if os.path.getsize(pred_path) > 0 else np.zeros((0, 6))
    mot16 = is_mot16_gt(gt)
    g_cls = gt[:, 7].astype(int) if mot16 else np.ones(len(gt), int)
    g_flag = gt[:, 6]
    T = int(max(gt[:, 0].max(initial=0), pred[:, 0].max(initial=0), num_frames or 0))

    g_by_t = [np.where(gt[:, 0].astype(int) == t)[0] for t in range(1, T + 1)]
    p_by_t = [np.where(pred[:, 0].astype(int) == t)[0] for t in range(1, T + 1)]

    gt_ids, tr_ids, sims = [], [], []
    n_removed = 0
    for gi, pi in zip(g_by_t, p_by_t):
        g_box, p_box = gt[gi, 2:6], pred[pi, 2:6]
        keep_p = np.ones(len(pi), bool)
        if mot16 and len(gi) and len(pi):
            s = iou_xywh(g_box, p_box)
            s[s < 0.5 - EPS] = 0
            r, c = max_assign(s)
            ok = s[r, c] > 0 + EPS
            r, c = r[ok], c[ok]
            distr = np.isin(g_cls[gi][r], DISTRACTOR)
            keep_p[c[distr]] = False
            n_removed += int(distr.sum())
        keep_g = (g_flag[gi] != 0) & (g_cls[gi] == 1)
        gi, pi = gi[keep_g], pi[keep_p]
        gt_ids.append(gt[gi, 1].astype(int))
        tr_ids.append(pred[pi, 1].astype(int))
        sims.append(iou_xywh(gt[gi, 2:6], pred[pi, 2:6]))

    # danh lai ID lien tuc
    for ids in (gt_ids, tr_ids):
        uniq = np.unique(np.concatenate(ids)) if any(len(x) for x in ids) else np.zeros(0, int)
        lut = {v: k for k, v in enumerate(uniq)}
        for k in range(len(ids)):
            ids[k] = np.array([lut[v] for v in ids[k]], int)
    n_gt_ids = 1 + max((x.max() for x in gt_ids if len(x)), default=-1)
    n_tr_ids = 1 + max((x.max() for x in tr_ids if len(x)), default=-1)
    return dict(gt_ids=gt_ids, tr_ids=tr_ids, sims=sims, n_gt_ids=n_gt_ids, n_tr_ids=n_tr_ids,
                n_gt_dets=sum(len(x) for x in gt_ids), n_tr_dets=sum(len(x) for x in tr_ids),
                n_removed_distractor=n_removed)


# ----------------------------------------------------------------------------- HOTA

def hota_seq(d: dict) -> dict:
    A = len(ALPHAS)
    TP, FN, FP, LocA = (np.zeros(A) for _ in range(4))
    ng, nt = d["n_gt_ids"], d["n_tr_ids"]
    if d["n_tr_dets"] == 0:
        FN[:] = d["n_gt_dets"]
        return _hota_final(dict(HOTA_TP=TP, HOTA_FN=FN, HOTA_FP=FP, AssA=np.zeros(A), AssRe=np.zeros(A),
                                AssPr=np.zeros(A), LocA=np.ones(A)))
    if d["n_gt_dets"] == 0:
        FP[:] = d["n_tr_dets"]
        return _hota_final(dict(HOTA_TP=TP, HOTA_FN=FN, HOTA_FP=FP, AssA=np.zeros(A), AssRe=np.zeros(A),
                                AssPr=np.zeros(A), LocA=np.ones(A)))

    potential = np.zeros((ng, nt))
    gt_cnt, tr_cnt = np.zeros((ng, 1)), np.zeros((1, nt))
    for g, t, s in zip(d["gt_ids"], d["tr_ids"], d["sims"]):
        if len(g) and len(t):
            denom = s.sum(0)[None, :] + s.sum(1)[:, None] - s
            siou = np.zeros_like(s)
            m = denom > 0 + EPS
            siou[m] = s[m] / denom[m]
            potential[g[:, None], t[None, :]] += siou
        gt_cnt[g] += 1
        tr_cnt[0, t] += 1
    gas = potential / (gt_cnt + tr_cnt - potential)

    matches = [np.zeros((ng, nt)) for _ in range(A)]
    for g, t, s in zip(d["gt_ids"], d["tr_ids"], d["sims"]):
        if len(g) == 0:
            FP += len(t)
            continue
        if len(t) == 0:
            FN += len(g)
            continue
        score = gas[g[:, None], t[None, :]] * s
        r, c = max_assign(score)
        for a, alpha in enumerate(ALPHAS):
            ok = s[r, c] >= alpha - EPS
            ar, ac = r[ok], c[ok]
            n = len(ar)
            TP[a] += n
            FN[a] += len(g) - n
            FP[a] += len(t) - n
            if n:
                LocA[a] += s[ar, ac].sum()
                matches[a][g[ar], t[ac]] += 1

    AssA, AssRe, AssPr = np.zeros(A), np.zeros(A), np.zeros(A)
    for a in range(A):
        mc = matches[a]
        AssA[a] = (mc * (mc / np.maximum(1, gt_cnt + tr_cnt - mc))).sum() / max(1, TP[a])
        AssRe[a] = (mc * (mc / np.maximum(1, gt_cnt))).sum() / max(1, TP[a])
        AssPr[a] = (mc * (mc / np.maximum(1, tr_cnt))).sum() / max(1, TP[a])
    LocA = np.maximum(EPS, LocA) / np.maximum(EPS, TP)
    return _hota_final(dict(HOTA_TP=TP, HOTA_FN=FN, HOTA_FP=FP, AssA=AssA, AssRe=AssRe, AssPr=AssPr, LocA=LocA))


def _hota_final(r: dict) -> dict:
    TP, FN, FP = r["HOTA_TP"], r["HOTA_FN"], r["HOTA_FP"]
    r["DetRe"] = TP / np.maximum(1, TP + FN)
    r["DetPr"] = TP / np.maximum(1, TP + FP)
    r["DetA"] = TP / np.maximum(1, TP + FN + FP)
    r["HOTA"] = np.sqrt(r["DetA"] * r["AssA"])
    return r


def hota_combine(rs: list[dict]) -> dict:
    out = {k: sum(r[k] for r in rs) for k in ("HOTA_TP", "HOTA_FN", "HOTA_FP")}
    tp = out["HOTA_TP"]
    for k in ("AssA", "AssRe", "AssPr"):
        out[k] = sum(r[k] * r["HOTA_TP"] for r in rs) / np.maximum(1, tp)
    out["LocA"] = np.maximum(EPS, sum(r["LocA"] * r["HOTA_TP"] for r in rs)) / np.maximum(EPS, tp)
    return _hota_final(out)


# ----------------------------------------------------------------------------- CLEAR

def clear_seq(d: dict, thr: float = 0.5) -> dict:
    ng = d["n_gt_ids"]
    r = dict(CLR_TP=0, CLR_FN=0, CLR_FP=0, IDSW=0, MOTP_sum=0.0)
    gt_cnt, gt_matched = np.zeros(ng), np.zeros(ng)
    prev_tr = np.full(ng, np.nan)
    prev_step_tr = np.full(ng, np.nan)
    for g, t, s in zip(d["gt_ids"], d["tr_ids"], d["sims"]):
        if len(g) == 0:
            r["CLR_FP"] += len(t)
            continue
        if len(t) == 0:
            r["CLR_FN"] += len(g)
            gt_cnt[g] += 1
            continue
        gt_cnt[g] += 1
        score = 1000.0 * (t[None, :] == prev_step_tr[g][:, None]) + s
        score[s < thr - EPS] = 0
        rr, cc = max_assign(score)
        ok = score[rr, cc] > 0 + EPS
        rr, cc = rr[ok], cc[ok]
        mg, mt = g[rr], t[cc]
        prev = prev_tr[mg]
        r["IDSW"] += int(np.sum(~np.isnan(prev) & (mt != prev)))
        gt_matched[mg] += 1
        prev_tr[mg] = mt
        prev_step_tr[:] = np.nan
        prev_step_tr[mg] = mt
        n = len(mg)
        r["CLR_TP"] += n
        r["CLR_FN"] += len(g) - n
        r["CLR_FP"] += len(t) - n
        if n:
            r["MOTP_sum"] += float(s[rr, cc].sum())
    has = gt_cnt > 0
    ratio = gt_matched[has] / gt_cnt[has]
    r["MT"] = int(np.sum(ratio > 0.8))
    r["ML"] = int(np.sum(ratio < 0.2))
    r["PT"] = int(has.sum()) - r["MT"] - r["ML"]
    return _clear_final(r)


def _clear_final(r: dict) -> dict:
    n_gt = r["CLR_TP"] + r["CLR_FN"]
    r["MOTA"] = (r["CLR_TP"] - r["CLR_FP"] - r["IDSW"]) / max(1, n_gt)
    r["MOTP"] = r["MOTP_sum"] / max(1, r["CLR_TP"])
    r["CLR_Re"] = r["CLR_TP"] / max(1, n_gt)
    r["CLR_Pr"] = r["CLR_TP"] / max(1, r["CLR_TP"] + r["CLR_FP"])
    return r


def clear_combine(rs: list[dict]) -> dict:
    keys = ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "MOTP_sum", "MT", "ML", "PT")
    return _clear_final({k: sum(r[k] for r in rs) for k in keys})


# ----------------------------------------------------------------------------- Identity

def identity_seq(d: dict, thr: float = 0.5) -> dict:
    ng, nt = d["n_gt_ids"], d["n_tr_ids"]
    pot = np.zeros((ng, nt))
    for g, t, s in zip(d["gt_ids"], d["tr_ids"], d["sims"]):
        if len(g) and len(t):
            mg, mt = np.nonzero(s >= thr)
            np.add.at(pot, (g[mg], t[mt]), 1)
    rr, cc = max_assign(pot)
    idtp = int(pot[rr, cc].sum()) if len(rr) else 0
    return _id_final(dict(IDTP=idtp, IDFN=d["n_gt_dets"] - idtp, IDFP=d["n_tr_dets"] - idtp))


def _id_final(r: dict) -> dict:
    r["IDR"] = r["IDTP"] / max(1, r["IDTP"] + r["IDFN"])
    r["IDP"] = r["IDTP"] / max(1, r["IDTP"] + r["IDFP"])
    r["IDF1"] = r["IDTP"] / max(1, r["IDTP"] + 0.5 * r["IDFP"] + 0.5 * r["IDFN"])
    return r


def identity_combine(rs: list[dict]) -> dict:
    return _id_final({k: sum(r[k] for r in rs) for k in ("IDTP", "IDFN", "IDFP")})


# ----------------------------------------------------------------------------- API

def evaluate_seq(gt_path: str, pred_path: str, num_frames: int | None = None) -> dict:
    d = load_sequence(gt_path, pred_path, num_frames)
    return dict(hota=hota_seq(d), clear=clear_seq(d), identity=identity_seq(d),
                n_gt_ids=d["n_gt_ids"], n_tr_ids=d["n_tr_ids"], n_removed_distractor=d["n_removed_distractor"])


def combine(results: list[dict]) -> dict:
    return dict(hota=hota_combine([r["hota"] for r in results]),
                clear=clear_combine([r["clear"] for r in results]),
                identity=identity_combine([r["identity"] for r in results]),
                n_gt_ids=sum(r["n_gt_ids"] for r in results), n_tr_ids=sum(r["n_tr_ids"] for r in results))


def flat(r: dict) -> dict:
    """Bang so gon de ghi CSV (HOTA/DetA/AssA/LocA = trung binh tren alpha)."""
    h, c, i = r["hota"], r["clear"], r["identity"]
    return dict(HOTA=float(h["HOTA"].mean()), DetA=float(h["DetA"].mean()), AssA=float(h["AssA"].mean()),
                LocA=float(h["LocA"].mean()), MOTA=c["MOTA"], MOTP=c["MOTP"], IDF1=i["IDF1"], IDP=i["IDP"],
                IDR=i["IDR"], IDSW=c["IDSW"], FP=c["CLR_FP"], FN=c["CLR_FN"], MT=c["MT"], ML=c["ML"],
                GT_IDs=r["n_gt_ids"], Pred_IDs=r["n_tr_ids"])


def _selftest():
    import tempfile
    rng = np.random.default_rng(0)
    rows = []
    for tid in range(1, 6):
        x, y = rng.uniform(0, 500, 2)
        for f in range(1, 101):
            rows.append([f, tid, x + 3 * f, y + f, 40, 100, 1, 1, 1.0])
    gt = np.array(rows)
    with tempfile.TemporaryDirectory() as td:
        gp, pp = os.path.join(td, "gt.txt"), os.path.join(td, "pred.txt")
        np.savetxt(gp, gt, delimiter=",", fmt="%.3f")
        np.savetxt(pp, gt[:, :7], delimiter=",", fmt="%.3f")
        f = flat(evaluate_seq(gp, pp))
        print("GT vs GT:", {k: round(v, 4) for k, v in f.items()})
        assert abs(f["HOTA"] - 1) < 1e-9 and abs(f["MOTA"] - 1) < 1e-9 and abs(f["IDF1"] - 1) < 1e-9
        # doi ID cua track 1 tu frame 51 -> 1 IDSW, IDF1 giam
        p = gt[:, :7].copy()
        p[(p[:, 1] == 1) & (p[:, 0] > 50), 1] = 99
        np.savetxt(pp, p, delimiter=",", fmt="%.3f")
        f = flat(evaluate_seq(gp, pp))
        print("1 ID switch:", {k: round(v, 4) for k, v in f.items()})
        assert f["IDSW"] == 1 and abs(f["MOTA"] - (500 - 1) / 500) < 1e-9 and abs(f["IDF1"] - 0.9) < 1e-9
        # bo track 2 -> FN 100
        p = gt[gt[:, 1] != 2][:, :7]
        np.savetxt(pp, p, delimiter=",", fmt="%.3f")
        f = flat(evaluate_seq(gp, pp))
        print("mat 1 track:", {k: round(v, 4) for k, v in f.items()})
        assert f["FN"] == 100 and abs(f["MOTA"] - 0.8) < 1e-9 and abs(f["DetA"] - 0.8) < 1e-9
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt")
    ap.add_argument("--pred")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in flat(evaluate_seq(a.gt, a.pred)).items()})
