"""
Smart Medical Assistant - So sanh 10 mo hinh x 5 do do tren bo du lieu
"Disease Prediction Based on Symptoms" (41 benh, 132 trieu chung).

Cach chay:
    pip install pandas numpy scikit-learn matplotlib joblib
    python train_evaluate.py --data data/Training.csv

Quy trinh:
    1. Doc du lieu, loai dong trung (tranh ro ri du lieu giua train va test)
    2. Chia Train / Test = 80 / 20, phan tang (stratified) theo benh
    3. Tren tap Train: 5-fold cross-validation de so sanh 10 mo hinh (vai tro validation)
    4. Huan luyen lai tren toan bo Train, danh gia MOT LAN tren tap Test
    5. Stress test: lam nhieu tap Test bang cach xoa ngau nhien trieu chung
    6. Luu ket qua (CSV), ma tran nham lan, ca 10 bundle mo hinh va mo hinh tot nhat (.joblib)
"""
import argparse
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

TARGET = "prognosis"  # ten cot nhan (benh) trong Training.csv
SEED = 42
METRICS = ["Accuracy", "Precision", "Recall", "F1", "Top3_Acc"]


# ----------------------------------------------------------------------
# 1. 10 MO HINH
# ----------------------------------------------------------------------
def build_models():
    """Tra ve dict {ten: mo hinh chua huan luyen}. Du lieu nhi phan nen khong can chuan hoa."""
    return {
        "01_LogisticRegression": LogisticRegression(max_iter=2000),
        "02_LDA": LinearDiscriminantAnalysis(),
        "03_BernoulliNB": BernoulliNB(),
        "04_KNN": KNeighborsClassifier(n_neighbors=5, metric="hamming"),
        "05_DecisionTree": DecisionTreeClassifier(random_state=SEED),
        "06_RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "07_ExtraTrees": ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "08_SVM_RBF": SVC(kernel="rbf", C=10, gamma="scale"),
        "09_HistGradBoosting": HistGradientBoostingClassifier(max_iter=100, min_samples_leaf=2, learning_rate=0.1, random_state=SEED),
        "10_MLP_NeuralNet": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=2000, random_state=SEED),
    }


# ----------------------------------------------------------------------
# 2. 5 DO DO DANH GIA
# ----------------------------------------------------------------------
def get_scores(model, X, n_classes):
    """Diem so cho tung benh (xac suat hoac decision_function), can cho Top-3 accuracy.
    Dat ve ma tran (n, n_classes) de an toan khi mot benh vang mat trong tap train."""
    raw = model.predict_proba(X) if hasattr(model, "predict_proba") else model.decision_function(X)
    full = np.full((X.shape[0], n_classes), -1e9)
    full[:, model.classes_] = raw
    return full


def evaluate(model, X, y, n_classes):
    pred = model.predict(X)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro", zero_division=0),
        "Recall": recall_score(y, pred, average="macro", zero_division=0),
        "F1": f1_score(y, pred, average="macro", zero_division=0),
        "Top3_Acc": top_k_accuracy_score(
            y, get_scores(model, X, n_classes), k=3, labels=np.arange(n_classes)
        ),
    }


# ----------------------------------------------------------------------
# 3. DU LIEU
# ----------------------------------------------------------------------
def load_data(path, keep_duplicates):
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # bo cot rong thua
    df.columns = df.columns.str.strip()
    df[TARGET] = df[TARGET].astype(str).str.strip()

    n_raw, n_dup = len(df), int(df.duplicated().sum())
    print(f"[Data] {n_raw} dong, {df.shape[1] - 1} trieu chung, {df[TARGET].nunique()} benh")
    print(f"[Data] So dong trung lap: {n_dup} ({n_dup / n_raw:.1%})")
    if keep_duplicates:
        print("[Data] GIU dong trung -> ket qua se bi 'phong' (ro ri du lieu), chi dung de so sanh")
    else:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"[Data] Sau khi loai trung con {len(df)} dong duy nhat")

    X = df.drop(columns=[TARGET]).astype(int).values
    return X, df[TARGET].values, list(df.drop(columns=[TARGET]).columns)


def add_noise(X, p, rng):
    """Mo phong benh nhan chi khai bao thieu: moi trieu chung '1' bi xoa voi xac suat p
    (luon giu lai it nhat 1 trieu chung)."""
    Xn = X.copy()
    Xn[(rng.random(X.shape) < p) & (X == 1)] = 0
    for i in np.where(Xn.sum(axis=1) == 0)[0]:
        ones = np.flatnonzero(X[i] == 1)
        if len(ones):
            Xn[i, rng.choice(ones)] = 1
    return Xn


def pretty(df_num):
    """Dinh dang 'mean ± std' cho bang CV."""
    out = pd.DataFrame({"Model": df_num["Model"]})
    for m in METRICS:
        out[m] = df_num[f"{m}_mean"].map("{:.4f}".format) + " ± " + df_num[f"{m}_std"].map("{:.4f}".format)
    return out


# ----------------------------------------------------------------------
# 4. CHUONG TRINH CHINH
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Training.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--keep-duplicates", action="store_true", help="Khong loai dong trung (de so sanh)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    X, y_text, symptoms = load_data(args.data, args.keep_duplicates)
    le = LabelEncoder()
    y = le.fit_transform(y_text)
    n_classes = len(le.classes_)

    # --- Kiem tra truoc khi chia: stratify can moi benh co it nhat 2 dong ---
    counts = np.bincount(y, minlength=n_classes)
    if counts.min() < 2:
        rare = list(le.classes_[counts < 2])
        raise SystemExit(
            f"[Loi] Sau khi loai dong trung, cac benh sau chi con 1 dong: {rare}. "
            "Khong the chia Train/Test phan tang. Hay kiem tra du lieu hoac them du lieu cho cac benh nay."
        )

    # --- Chia Train / Test (phan tang theo benh) ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=SEED
    )
    print(f"[Split] Train = {len(X_train)} dong | Test = {len(X_test)} dong")

    # --- Buoc A: 5-fold CV tren tap Train (chon mo hinh) ---
    min_count = int(np.bincount(y_train, minlength=n_classes)[np.bincount(y_train, minlength=n_classes) > 0].min())
    n_splits = max(2, min(5, min_count))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    print(f"\n=== A. {n_splits}-fold Cross-Validation tren tap Train ===")
    if n_splits < 5:
        print(f"[Luu y] Benh it mau nhat trong Train chi co {min_count} dong nen chi chay duoc {n_splits}-fold CV; "
              "do lech chuan (±) se lon, hay than trong khi so sanh cac mo hinh gan nhau.")

    cv_rows = []
    for name, model in build_models().items():
        folds = [
            evaluate(clone(model).fit(X_train[tr], y_train[tr]), X_train[va], y_train[va], n_classes)
            for tr, va in skf.split(X_train, y_train)
        ]
        f = pd.DataFrame(folds)
        row = {"Model": name}
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = f[m].mean(), f[m].std()
        cv_rows.append(row)
        print(f"  {name:<24} F1 = {row['F1_mean']:.4f} ± {row['F1_std']:.4f}")

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(out / "cv_results.csv", index=False)
    best_name = cv_df.loc[cv_df["F1_mean"].idxmax(), "Model"]  # chon theo CV, KHONG nhin tap Test
    print("\n" + pretty(cv_df).to_string(index=False))
    print(f"\n-> Mo hinh tot nhat theo CV (F1 macro): {best_name}")

    # --- Buoc B: huan luyen tren toan bo Train, danh gia 1 lan tren Test ---
    # Luu rieng tung bundle vao results/models de ung dung Streamlit co the chon 1/10 mo hinh.
    print("\n=== B. Danh gia tren tap Test ===")
    models_out = out / "models"
    models_out.mkdir(parents=True, exist_ok=True)
    fitted, test_rows = {}, []
    for name, model in build_models().items():
        t0 = time.time()
        m = model.fit(X_train, y_train)
        train_time = time.time() - t0
        row = {"Model": name, **evaluate(m, X_test, y_test, n_classes), "Train_time_s": train_time}
        fitted[name] = m
        test_rows.append(row)

        # Bundle dung chung voi app.py va diagnose.py.
        bundle = {
            "model": m,
            "label_encoder": le,
            "symptoms": symptoms,
            "model_name": name,
        }
        model_file = models_out / f"{name}.joblib"
        joblib.dump(bundle, model_file)
        print(f"  Da luu {model_file}")

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(out / "test_results.csv", index=False)
    print(test_df.round(4).to_string(index=False))

    # Luu dung tap Test (trieu chung + nhan thuc te) de demo co the nap ca mau.
    test_set_df = pd.DataFrame(X_test, columns=symptoms)
    test_set_df[TARGET] = le.inverse_transform(y_test)
    test_set_df.to_csv(out / "test_set.csv", index=False, encoding="utf-8-sig")

    # --- Buoc C: stress test voi trieu chung bi thieu ---
    print("\n=== C. Stress test: Accuracy khi bo ngau nhien trieu chung (TB 10 lan) ===")
    rng = np.random.default_rng(SEED)
    drop_rates = [0.0, 0.2, 0.4, 0.6]
    stress_rows = []
    for name, m in fitted.items():
        row = {"Model": name}
        for p in drop_rates:
            accs = [accuracy_score(y_test, m.predict(add_noise(X_test, p, rng))) for _ in range(10 if p else 1)]
            row[f"drop_{int(p * 100)}%"] = np.mean(accs)
        stress_rows.append(row)
    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(out / "stress_test.csv", index=False)
    print(stress_df.round(4).to_string(index=False))

    # --- Ma tran nham lan + luu mo hinh tot nhat ---
    best = fitted[best_name]
    cm = confusion_matrix(y_test, best.predict(X_test), labels=np.arange(n_classes))
    fig, ax = plt.subplots(figsize=(14, 12))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(le.classes_, rotation=90, fontsize=6)
    ax.set_yticklabels(le.classes_, fontsize=6)
    ax.set_xlabel("Du doan")
    ax.set_ylabel("Thuc te")
    ax.set_title(f"Confusion matrix - {best_name}")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    joblib.dump(
        {
            "model": best,
            "label_encoder": le,
            "symptoms": symptoms,
            "model_name": best_name,
        },
        out / "best_model.joblib",
    )
    print(f"\nDa luu 10 mo hinh vao '{models_out}/'")
    print(f"Da luu mo hinh duoc chon theo CV vao '{out / 'best_model.joblib'}'")
    print(f"Da luu ket qua vao thu muc '{out}/'")


if __name__ == "__main__":
    main()
