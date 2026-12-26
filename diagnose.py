"""
Smart Medical Assistant - Du doan benh + Loi khuyen (Bai 3: Suy luan logic / He chuyen gia)

Quy trinh:
    Trieu chung --> [Mo hinh ML] --> Top-3 benh + xac suat
                --> [Bang loi khuyen] tra cuu precautions cua benh du doan
                --> [He luat IF-THEN] canh bao cap cuu / thieu thong tin

Can chay train_evaluate.py truoc (de co results/best_model.joblib va results/test_set.csv).

Vi du:
    # Chay tren tap Test (dung ra ket qua + luu file CSV)
    python diagnose.py --precaution data/symptom_precaution.csv --test-file results/test_set.csv

    # Nhap trieu chung truc tiep
    python diagnose.py --precaution data/symptom_precaution.csv --symptoms itching skin_rash nodal_skin_eruptions
"""
import argparse
import difflib
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DISCLAIMER = "Luu y: ket qua chi mang tinh tham khao hoc thuat, khong thay the chan doan cua bac si."


# ----------------------------------------------------------------------
# 1. HE LUAT (IF-THEN). Moi luat: (ten, dieu kien(trieu_chung, benh, do_tin_cay), thong bao)
#    Day la luat MINH HOA cho bai hoc; neu dung that can chuyen gia y te kiem chung.
# ----------------------------------------------------------------------
MIN_CONF = 0.40  # nguong R3, chinh bang --min-conf (xac suat cua mo hinh 41 lop thuong khong cao)

RULES = [
    (
        "R1 - Nghi ngờ đột quỵ",
        lambda sym, dis, conf: bool(sym & {"weakness_of_one_body_side", "slurred_speech", "altered_sensorium"}),
        "Có dấu hiệu thần kinh nghiêm trọng (yếu nửa người, nói ngọng, rối loạn ý thức): đến cơ sở cấp cứu ngay.",
        {"weakness_of_one_body_side", "slurred_speech", "altered_sensorium"},
    ),
    (
        "R2 - Đau ngực kèm khó thở",
        lambda sym, dis, conf: {"chest_pain", "breathlessness"} <= sym,
        "Đau ngực kèm khó thở: cần đi cấp cứu hoặc gọi 115 ngay.",
        {"chest_pain", "breathlessness"},
    ),
    (
        "R3 - Độ tin cậy thấp",
        lambda sym, dis, conf: conf < MIN_CONF,
        "Mô hình chưa chắc chắn (xác suất dự đoán thấp): hãy khai báo thêm triệu chứng hoặc gặp bác sĩ.",
        set(),
    ),
]


def apply_rules(present, disease, conf, known_symptoms):
    """Suy dien tien: kiem tra lan luot cac luat, tra ve danh sach canh bao da kich hoat."""
    return [msg for name, cond, msg, _ in RULES if cond(present, disease, conf)]


# ----------------------------------------------------------------------
# 2. BANG LOI KHUYEN
# ----------------------------------------------------------------------
def norm(s):
    """Chuan hoa ten benh de noi 2 bo du lieu: bo hoa/thuong, dau cau, khoang trang thua."""
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def load_table(path):
    """Doc bang 'benh -> danh sach noi dung' (cot dau = ten benh, cac cot con lai = noi dung)."""
    if not path:
        return {}
    df = pd.read_csv(path)
    table = {}
    for _, row in df.iterrows():
        vals = [str(v).strip() for v in row.iloc[1:] if pd.notna(v) and str(v).strip()]
        table[norm(row.iloc[0])] = vals
    return table


def lookup(table, disease):
    key = norm(disease)
    if key in table:
        return table[key]
    close = difflib.get_close_matches(key, table.keys(), n=1, cutoff=0.8)  # cho phep lech chinh ta nhe
    return table[close[0]] if close else None


# ----------------------------------------------------------------------
# 3. DU DOAN
# ----------------------------------------------------------------------
def predict_top_k(model, le, X, k=3):
    """Tra ve (ten_benh, diem) cua top-k benh.
    - Mo hinh co predict_proba: diem la xac suat that.
    - Mo hinh khong co (vd SVC mac dinh): xep hang theo decision_function, diem = NaN.
      KHONG tu che 'xac suat' bang softmax(decision_function): voi SVC dang 'ovr' cac diem la so phieu
      (40, 39, 38...) nen softmax luon ra ~63% cho moi ca. Bat probability=True cung khong nen vi
      Platt scaling tren lop chi vai mau lam Top-3 te di va lech voi predict()."""
    if hasattr(model, "predict_proba"):
        P = model.predict_proba(X)
        idx = np.argsort(-P, axis=1)[:, :k]
        probs = np.take_along_axis(P, idx, axis=1)
    else:
        D = model.decision_function(X)
        idx = np.argsort(-D, axis=1)[:, :k]
        probs = np.full(idx.shape, np.nan)
    names = le.classes_[model.classes_[idx]]
    return names, probs


def pct(p, digits=0):
    """Dinh dang xac suat; 'n/a' neu mo hinh khong co xac suat that."""
    return "n/a" if p is None or np.isnan(p) else f"{p:.{digits}%}"


def pretty_sym(s):
    return s.replace("_", " ")


# ----------------------------------------------------------------------
# 4. CHUONG TRINH CHINH
# ----------------------------------------------------------------------
def main():
    global MIN_CONF
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/best_model.joblib")
    ap.add_argument("--precaution", default="", help="(tuy chon) CSV loi khuyen: cot 1 = ten benh, cac cot sau = 4 loi khuyen")
    ap.add_argument("--description", default="", help="(tuy chon) CSV mo ta benh: cot 1 = ten benh, cot 2 = mo ta")
    ap.add_argument("--test-file", default="", help="CSV trieu chung 0/1 (vd results/test_set.csv)")
    ap.add_argument("--target", default="prognosis", help="Ten cot nhan benh trong test-file (neu co)")
    ap.add_argument("--symptoms", nargs="*", default=[], help="Nhap truc tiep ten trieu chung")
    ap.add_argument("--min-conf", type=float, default=MIN_CONF, help="Nguong xac suat cho luat R3")
    ap.add_argument("--only-wrong", action="store_true", help="Chi in chi tiet cac ca du doan SAI")
    ap.add_argument("--n", type=int, default=5, help="So ca in ra man hinh (file CSV van luu tat ca)")
    ap.add_argument("--out", default="results/predictions_with_advice.csv")
    args = ap.parse_args()
    MIN_CONF = args.min_conf

    bundle = joblib.load(args.model)
    model, le, symptoms = bundle["model"], bundle["label_encoder"], bundle["symptoms"]
    precautions = load_table(args.precaution)
    descriptions = load_table(args.description)

    # Kiem tra do phu cua bang loi khuyen so voi cac benh cua mo hinh
    if precautions:
        missing = [d for d in le.classes_ if lookup(precautions, d) is None]
        print(f"[KB] Bang loi khuyen phu {len(le.classes_) - len(missing)}/{len(le.classes_)} benh cua mo hinh")
        if missing:
            print(f"[KB] Khong tim thay loi khuyen cho: {missing}  -> kiem tra lai ten benh trong file CSV")
    else:
        print("[KB] Khong co --precaution: chi kiem tra du doan benh, chua in loi khuyen")
    for name, _, _, needed in RULES:
        lack = needed - set(symptoms)
        if lack:
            print(f"[Rule] {name}: bo qua mot phan vi bo du lieu khong co cot {sorted(lack)}")

    # --- Chuan bi dau vao ---
    truth = None
    if args.symptoms:
        unknown = [s for s in args.symptoms if s not in symptoms]
        for s in unknown:
            print(f"[Loi] Khong co trieu chung '{s}'. Co phai: {difflib.get_close_matches(s, symptoms, n=3)}")
        if unknown:
            raise SystemExit(1)
        x = np.zeros((1, len(symptoms)), dtype=int)
        x[0, [symptoms.index(s) for s in args.symptoms]] = 1
        X = x
    elif args.test_file:
        df = pd.read_csv(args.test_file)
        df.columns = df.columns.str.strip()
        if args.target in df.columns:
            truth = df[args.target].astype(str).str.strip().values
        X = df.reindex(columns=symptoms, fill_value=0).fillna(0).astype(int).values
    else:
        raise SystemExit("Hay dung --test-file <file.csv> hoac --symptoms <ten_trieu_chung ...>")

    names, probs = predict_top_k(model, le, X, k=3)

    # --- Ket hop: du doan + loi khuyen + luat ---
    records, shown = [], 0
    for i in range(len(X)):
        present = {symptoms[j] for j in np.flatnonzero(X[i])}
        disease, conf = names[i, 0], float(probs[i, 0])
        advice = lookup(precautions, disease) or []
        alerts = apply_rules(present, disease, conf, symptoms)
        rec = {
            "true_label": truth[i] if truth is not None else "",
            "symptoms": "; ".join(sorted(present)),
            "pred_1": names[i, 0], "prob_1": round(conf, 4),
            "pred_2": names[i, 1], "prob_2": round(float(probs[i, 1]), 4),
            "pred_3": names[i, 2], "prob_3": round(float(probs[i, 2]), 4),
            "alerts": " | ".join(alerts),
        }
        for k in range(4):
            rec[f"precaution_{k + 1}"] = advice[k] if k < len(advice) else ""
        records.append(rec)

        is_wrong = truth is not None and names[i, 0] != truth[i]
        if shown < args.n and (is_wrong or not args.only_wrong or truth is None):  # --only-wrong chi co nghia khi co nhan thuc te
            shown += 1
            print(f"\n=== Ca {i + 1} {'(DU DOAN SAI)' if is_wrong else ''}===")
            print("Trieu chung :", ", ".join(pretty_sym(s) for s in sorted(present)))
            if truth is not None:
                print("Thuc te     :", truth[i])
            print(f"Du doan     : {disease}  ({pct(conf)})")
            print("Top-3       :", "; ".join(f"{n} ({pct(p)})" for n, p in zip(names[i], probs[i])))
            desc = lookup(descriptions, disease)
            if desc:
                print("Mo ta       :", " ".join(desc))
            if precautions:
                print("Loi khuyen  :" if advice else "Loi khuyen  : (khong co du lieu)")
                for k, a in enumerate(advice, 1):
                    print(f"   {k}. {a}")
            for a in alerts:
                print("   [!] CANH BAO:", a)

    res = pd.DataFrame(records)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False, encoding="utf-8-sig")

    if truth is not None:
        top1 = (res["pred_1"] == res["true_label"]).mean()
        top3 = res.apply(lambda r: r["true_label"] in (r["pred_1"], r["pred_2"], r["pred_3"]), axis=1).mean()
        n_wrong = int((res["pred_1"] != res["true_label"]).sum())
        print(f"\n[Tong ket] {len(res)} ca | Top-1 dung: {top1:.1%} | Top-3 dung: {top3:.1%} | Sai Top-1: {n_wrong} ca")
        if n_wrong:
            print("[Cac cap hay nham nhat] (thuc te -> du doan)")
            wrong_pairs = res[res["pred_1"] != res["true_label"]].groupby(["true_label", "pred_1"]).size()
            for (t, p_), c in wrong_pairs.sort_values(ascending=False).head(5).items():
                print(f"   {t} -> {p_}: {c} ca")
    print(f"[Luu] {args.out}")
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
