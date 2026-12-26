"""
Smart Medical Assistant - Kiem tra mo hinh da hoc duoc gi

Doc results/best_model.joblib va cho biet:
  1. Thong tin chung cua mo hinh
  2. Tong the: trieu chung nao quan trong nhat (mo hinh cay / rung ngau nhien)
  3. Tung benh: trieu chung nao 'day' mo hinh ve phia benh do nhat (mo hinh tuyen tinh / Naive Bayes)
  4. Giai thich 1 ca cu the (--explain), va xuat toan bo bang trong so ra CSV

Vi du:
    python inspect_model.py
    python inspect_model.py --disease dengue --top 10
    python inspect_model.py --explain itching skin_rash
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def pretty(s):
    return s.replace("_", " ")


def get_weights(model):
    """Tra ve (ma tran trong so [n_benh, n_trieu_chung], ten loai trong so) hoac (None, None)."""
    n_classes = len(model.classes_)
    coef = getattr(model, "coef_", None)
    if coef is not None and coef.ndim == 2 and coef.shape[0] == n_classes:
        return coef, "he so (logit)"  # Logistic Regression, LDA
    flp = getattr(model, "feature_log_prob_", None)
    if flp is not None and flp.shape[0] == n_classes:
        return flp - flp.mean(axis=0), "do dac trung (log ti le so voi cac benh khac)"  # Bernoulli NB
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/best_model.joblib")
    ap.add_argument("--top", type=int, default=6, help="So trieu chung hang dau cho moi benh")
    ap.add_argument("--disease", default="", help="Chi xem cac benh co ten chua chuoi nay (khong phan biet hoa thuong)")
    ap.add_argument("--explain", nargs="*", default=[], help="Giai thich 1 ca: liet ke ten trieu chung")
    ap.add_argument("--out", default="results/model_weights.csv")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, le, symptoms = bundle["model"], bundle["label_encoder"], bundle["symptoms"]
    classes = le.classes_[model.classes_]

    # ---- 1. Thong tin chung ----
    print("=== 1. THONG TIN CHUNG ===")
    print(f"Loai mo hinh      : {type(model).__name__}")
    print(f"So benh (dau ra)  : {len(classes)}")
    print(f"So trieu chung    : {len(symptoms)}")
    params = {k: v for k, v in model.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))}
    print("Sieu tham so      :", ", ".join(f"{k}={v}" for k, v in list(params.items())[:8]))

    # ---- 2. Do quan trong tong the (mo hinh cay) ----
    imp = getattr(model, "feature_importances_", None)
    if imp is not None:
        print("\n=== 2. TRIEU CHUNG QUAN TRONG NHAT (toan he thong) ===")
        for j in np.argsort(-imp)[:15]:
            print(f"  {pretty(symptoms[j]):<32} {imp[j]:.4f}")

    # ---- 3. Trong so tung benh ----
    W, wname = get_weights(model)
    if W is None and imp is None:
        print(
            "\nMo hinh nay (KNN / SVM RBF / MLP / Boosting...) khong co trong so doc truc tiep.\n"
            "Hay hieu hanh vi cua no qua diagnose.py (xem cac ca du doan sai) va bang stress test."
        )
    if W is not None:
        print(f"\n=== 3. TRIEU CHUNG DAC TRUNG CUA TUNG BENH  [{wname}] ===")
        for c, d in enumerate(classes):
            if args.disease and args.disease.lower() not in d.lower():
                continue
            top = np.argsort(-W[c])[: args.top]
            print(f"- {d}: " + ", ".join(f"{pretty(symptoms[j])} ({W[c, j]:+.2f})" for j in top))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(W, index=classes, columns=symptoms).to_csv(args.out, encoding="utf-8-sig")
        print(f"\n[Luu] Toan bo bang trong so (benh x trieu chung): {args.out}")

    # ---- 4. Giai thich 1 ca cu the ----
    if args.explain:
        unknown = [s for s in args.explain if s not in symptoms]
        if unknown:
            raise SystemExit(f"Khong co trieu chung: {unknown}")
        if W is None or not hasattr(model, "intercept_"):
            raise SystemExit("--explain hien chi ho tro mo hinh tuyen tinh (Logistic Regression, LDA).")
        x = np.zeros(len(symptoms))
        x[[symptoms.index(s) for s in args.explain]] = 1
        z = W @ x + model.intercept_
        order = np.argsort(-z)[:3]
        print("\n=== 4. GIAI THICH CA: " + ", ".join(args.explain) + " ===")
        print("Diem (logit) cao nhat:", "; ".join(f"{classes[c]} ({z[c]:+.2f})" for c in order))
        a, b = order[0], order[1]
        print(f"\nDong gop cua tung trieu chung: '{classes[a]}' so voi '{classes[b]}'")
        for s in args.explain:
            j = symptoms.index(s)
            print(f"  {pretty(s):<30} {W[a, j]:+.2f}  vs  {W[b, j]:+.2f}   (chenh {W[a, j] - W[b, j]:+.2f})")
        print(f"  {'(he so tu do / intercept)':<30} {model.intercept_[a]:+.2f}  vs  {model.intercept_[b]:+.2f}")


if __name__ == "__main__":
    main()
