"""Smart Medical Assistant · Modern Clinical UI (3 màn hình).

Khởi động: streamlit run app.py
Mô hình: results/models/*.joblib hoặc results/best_model.joblib
Ứng dụng học thuật, không thay thế tư vấn y tế.
"""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import brief_plan as bp
import care_plans as cp
import diagnose as dg
import vi_labels as vi

BASE = Path(__file__).resolve().parent
st.set_page_config(
    page_title="Smart Medical Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

SYMPTOM_GROUPS = {
    "🌡️ Toàn thân & Sốt": [
        "high_fever", "mild_fever", "chills", "shivering",
        "fatigue", "sweating", "headache", "malaise",
    ],
    "🫁 Hô hấp & Tai Mũi Họng": [
        "cough", "breathlessness", "chest_pain", "runny_nose",
        "congestion", "throat_irritation", "continuous_sneezing", "phlegm",
    ],
    "🤢 Tiêu hóa & Gan mật": [
        "stomach_pain", "abdominal_pain", "nausea", "vomiting",
        "diarrhoea", "acidity", "loss_of_appetite", "yellowish_skin",
    ],
    "🩺 Da liễu & Thần kinh": [
        "itching", "skin_rash", "joint_pain", "muscle_pain",
        "dizziness", "neck_pain", "back_pain", "swelling_joints",
    ],
}


@st.cache_data(show_spinner=False)
def load_asset(name: str) -> str:
    path = BASE / "assets" / name
    if not path.is_file():
        return ""
    src = path.read_bytes()
    return "data:image/webp;base64," + base64.b64encode(src).decode("ascii")


@st.cache_resource(show_spinner=False)
def load_model(path: str, stamp: float):
    # Chỉ mở các bundle có nguồn gốc tin cậy: joblib dùng pickle.
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_table(path: str, stamp: float):
    return dg.load_table(path)


@st.cache_data(show_spinner=False)
def load_csv(path: str, stamp: float):
    return pd.read_csv(path)


def stamp(path: str | Path) -> float:
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return 0.0


def discover_models(directory: str) -> list[Path]:
    root = Path(directory).expanduser()
    if not root.is_absolute():
        root = BASE / root
    if root.is_file():
        return [root] if root.suffix in {".joblib", ".pkl", ".pickle"} else []
    if not root.is_dir():
        return []
    models_dir = root / "models"
    subdir = models_dir if models_dir.is_dir() else root
    models = sorted(
        (x for x in subdir.rglob("*") if x.suffix.lower() in {".joblib", ".pkl", ".pickle"}),
        key=lambda x: str(x).lower(),
    )
    if len(models) > 1:
        models = [x for x in models if x.name != "best_model.joblib"]
    return models


def html_safe(v) -> str:
    return escape(str(v), quote=True)


def fmt_prob(prob) -> str:
    return "Không có xác suất" if prob is None else f"{prob:.1%}"


def reset_symptoms():
    st.session_state["symptoms_selected"] = []
    for k in ("analysis_result", "sample_truth", "sample_symptoms"):
        st.session_state.pop(k, None)


def toggle_symptom(code: str):
    """Thêm hoặc bỏ nhanh triệu chứng qua callback trước khi multiselect dựng lại."""
    selected = list(st.session_state.get("symptoms_selected", []))
    if code in selected:
        selected.remove(code)
    else:
        selected.append(code)
    st.session_state["symptoms_selected"] = selected


def load_test_sample(df: pd.DataFrame, feature_names: list[str]):
    """Nạp triệu chứng qua callback trước khi multiselect được dựng lại.

    Không gán session_state["symptoms_selected"] trong nhánh if st.button
    nằm phía dưới multiselect: Streamlit cấm sửa trạng thái widget
    sau khi widget có cùng key được khởi tạo trong lượt chạy hiện tại.
    """
    index = int(st.session_state.get("test_sample_index", 0))
    if not 0 <= index < len(df):
        st.session_state["sample_load_error"] = "Mã ca mẫu không hợp lệ."
        return
    row = df.iloc[index]
    usable = [s for s in feature_names if s in df.columns]
    # CSV có thể dùng giá trị 1, 1.0 hoặc chuỗi "1" cho triệu chứng có mặt.
    values = pd.to_numeric(row[usable], errors="coerce").fillna(0)
    chosen = [s for s in usable if float(values[s]) == 1.0]
    st.session_state["symptoms_selected"] = chosen
    st.session_state["sample_truth"] = str(row.get("prognosis", ""))
    st.session_state["sample_symptoms"] = set(chosen)
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("sample_load_error", None)


def navigate(page: str):
    st.session_state["_go_page"] = page
    st.rerun()


def predict(model, le, symptoms: list[str], chosen: list[str], model_path: str, model_name: str, kb: dict):
    x = np.zeros((1, len(symptoms)), dtype=np.int8)
    idx = {s: i for i, s in enumerate(symptoms)}
    x[0, [idx[s] for s in chosen]] = 1
    names, probs = dg.predict_top_k(model, le, x, k=3)
    ranked = []
    for disease, prob in zip(names[0], probs[0]):
        probability = float(prob)
        ranked.append({"name": str(disease), "prob": probability if np.isfinite(probability) else None})
    top = ranked[0]
    present = set(chosen)
    alerts = []
    for name, cond, msg, _ in dg.RULES:
        check_prob = top["prob"] if top["prob"] is not None else float("nan")
        if cond(present, top["name"], check_prob):
            alerts.append({"rule": name, "message": msg, "emergency": not name.startswith("R3")})
    if "coma" in present:
        alerts.append({
            "rule": "Dấu hiệu nguy hiểm",
            "message": "Rối loạn ý thức nghiêm trọng: cần hỗ trợ cấp cứu ngay.",
            "emergency": True,
        })
    return {
        "ranked": ranked,
        "symptoms": list(chosen),
        "alerts": alerts,
        "advice": dg.lookup(kb, top["name"]) or [],
        "model_name": model_name,
        "model_path": str(Path(model_path).resolve()),
        "model_stamp": stamp(model_path),
        "truth": (st.session_state.get("sample_truth", "") if st.session_state.get("sample_symptoms") == present else ""),
    }


def explain_case(model, le, symptoms: list[str], chosen: list[str], top_disease: str):
    """Trích xuất mức đóng góp của các triệu chứng đã chọn nếu mô hình hỗ trợ."""
    if model is None or le is None or not chosen:
        return [], ""
    try:
        classes = list(le.classes_[model.classes_])
        if top_disease not in classes:
            return [], ""
        c_idx = classes.index(top_disease)
        sym_idx = {s: i for i, s in enumerate(symptoms)}

        coef = getattr(model, "coef_", None)
        if coef is not None and coef.ndim == 2 and coef.shape[0] == len(classes):
            row = coef[c_idx]
            items = [(s, float(row[sym_idx[s]])) for s in chosen if s in sym_idx]
            items.sort(key=lambda item: abs(item[1]), reverse=True)
            return items[:6], "Trọng số tuyến tính (logit)"

        flp = getattr(model, "feature_log_prob_", None)
        if flp is not None and flp.shape[0] == len(classes):
            row = flp[c_idx] - flp.mean(axis=0)
            items = [(s, float(row[sym_idx[s]])) for s in chosen if s in sym_idx]
            items.sort(key=lambda item: abs(item[1]), reverse=True)
            return items[:6], "Độ đặc trưng log-tỉ lệ"

        imp = getattr(model, "feature_importances_", None)
        if imp is not None and len(imp) == len(symptoms):
            items = [(s, float(imp[sym_idx[s]])) for s in chosen if s in sym_idx]
            items.sort(key=lambda item: item[1], reverse=True)
            return items[:6], "Độ quan trọng đặc trưng toàn cục"
    except Exception:
        return [], ""
    return [], ""


def emergency(result: dict) -> bool:
    return any(a["emergency"] for a in result.get("alerts", []))


def alerts_ui(result: dict):
    for item in result.get("alerts", []):
        msg = f"**{item['rule']}:** {item['message']}"
        if item["emergency"]:
            st.error(msg)
        else:
            st.warning(msg)


def notice():
    st.markdown(
        '<div class="info-strip">⚠️ <strong>Lưu ý an toàn:</strong> Mọi kết quả dự đoán chỉ mang tính tham khảo học thuật, '
        'bạn nên gặp bác sĩ chuyên khoa để được thăm khám và tư vấn chính xác. Kết quả AI không xác định chắc chắn bệnh, '
        'không phải đơn thuốc và không thay thế chẩn đoán y khoa. Nếu có dấu hiệu nguy hiểm hoặc tình trạng xấu đi, '
        'hãy liên hệ cơ sở y tế ngay.</div>'
        '<div class="app-footer">SMART MEDICAL ASSISTANT · CLINICAL AI RESEARCH DEMO</div>',
        unsafe_allow_html=True,
    )


def pills(symptom_codes: list[str]) -> str:
    return "".join(f'<span class="bubble">• {html_safe(vi.symptom_label(s))}</span>' for s in symptom_codes)


def ranked_panel(ranked: list[dict] | None, title: str = "Top 3 kết quả dự đoán"):
    lines = [
        '<div class="pro-panel">',
        '<div class="pro-panel-head"><div class="pro-panel-icon">📊</div>'
        f'<div><div class="pro-panel-title">{html_safe(title)}</div>'
        '<div class="pro-panel-caption">Xếp hạng từ mô hình học máy · Không phải chẩn đoán xác nhận</div></div></div>',
    ]
    if not ranked:
        lines.append('<div class="empty-state-pro">✨ Kết quả phân tích sẽ hiển thị tại đây sau khi bạn chọn triệu chứng và nhấn nút dự đoán.</div>')
    else:
        tier_cls = ("rank-first", "rank-second", "rank-third")
        for i, item in enumerate(ranked, start=1):
            val = item["prob"]
            width = max(0, min(100, round(100 * val, 1))) if val is not None else 0
            row_cls = tier_cls[i - 1] if i <= 3 else ""
            lines.append(
                f'<div class="rank-row {row_cls}">'
                f'<div class="rank-num">{i}</div>'
                f'<div class="rank-name">{html_safe(vi.disease_label(item["name"]))}</div>'
                f'<div class="rank-track"><div class="rank-fill" style="width:{width:.1f}%"></div></div>'
                f'<div class="rank-percent">{f"{val:.1%}" if val is not None else "—"}</div></div>'
            )
        if any(x["prob"] is None for x in ranked):
            lines.append('<p class="card-muted">Mô hình này không xuất xác suất trực tiếp. Thứ hạng được sắp xếp theo điểm quyết định.</p>')
    lines.append("</div>")
    st.markdown("".join(lines), unsafe_allow_html=True)


def prob_gauge_svg(prob: float | None) -> str:
    radius = 40
    circumference = 2 * np.pi * radius
    if prob is None:
        dash = circumference * 0.72
        label = "#1"
        sub = "Xếp hạng đầu"
    else:
        clamped = max(0.0, min(1.0, float(prob)))
        dash = circumference * clamped
        label = f"{clamped:.0%}"
        sub = "Điểm mô hình"
    return (
        '<div class="diag-gauge-box">'
        '<svg width="104" height="104" viewBox="0 0 104 104" aria-hidden="true">'
        '<defs><linearGradient id="medGaugeGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#0d9488"/><stop offset="100%" stop-color="#2563eb"/>'
        '</linearGradient></defs>'
        '<circle cx="52" cy="52" r="40" fill="none" stroke="#e2e8f0" stroke-width="9"/>'
        f'<circle cx="52" cy="52" r="40" fill="none" stroke="url(#medGaugeGrad)" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="{dash:.1f} {circumference:.1f}" '
        'transform="rotate(-90 52 52)"/>'
        f'<text x="52" y="55" text-anchor="middle" font-size="20" font-weight="800" fill="#0f172a">{html_safe(label)}</text>'
        '</svg>'
        f'<div class="diag-gauge-caption">{html_safe(sub)}</div>'
        '</div>'
    )


def metrics_row(model_name: str, selected_count: int, accuracy: float | None):
    acc = f"{accuracy:.1%}" if accuracy is not None else "—"
    acc_sub = "Đánh giá trên tập Test" if accuracy is not None else "Chưa có dữ liệu Test"
    st.markdown(
        f'<div class="metric-row">'
        f'<div class="metric-card"><div class="metric-icon">🎯</div><div class="metric-label">Accuracy mô hình</div><div class="metric-value">{acc}</div><div class="card-muted">{acc_sub}</div></div>'
        f'<div class="metric-card purple"><div class="metric-icon">🧠</div><div class="metric-label">Mô hình đang chọn</div><div class="metric-value">{html_safe(model_name.replace("_", " "))}</div></div>'
        f'<div class="metric-card peach"><div class="metric-icon">🩺</div><div class="metric-label">Triệu chứng đã chọn</div><div class="metric-value">{selected_count}</div><div class="card-muted">Trên 132 đặc trưng</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def heading(title: str, subtitle: str):
    st.markdown(
        f'<div class="section-heading">{html_safe(title)}</div>'
        f'<div class="section-sub">{html_safe(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def card(title: str, subtitle: str, icon: str, points: list[str] | tuple[str, ...], theme: str = "") -> str:
    li = "".join(
        f'<div class="plan-bullet"><span class="plan-dot">✓</span><span>{html_safe(point).rstrip(".")}.</span></div>'
        for point in points if point
    )
    return (
        f'<div class="plan-card {theme}"><div class="plan-card-head"><div class="plan-card-icon">{html_safe(icon)}</div>'
        f'<div class="plan-card-title">{html_safe(title)}</div></div><div class="plan-card-desc">{html_safe(subtitle)}</div>{li}</div>'
    )


# CSS và hình nền sidebar
style = (BASE / "assets" / "styles.css").read_text(encoding="utf-8")
sidebar_photo = load_asset("sidebar_hospital.webp")
if sidebar_photo:
    style += f'\n:root {{--sidebar-hospital: url("{sidebar_photo}");}}'
st.html(f"<style>\n{style}\n</style>")

PAGES = ("🩺 Chẩn đoán", "📊 Kết quả", "📋 Kế hoạch điều trị")
if "current_page" not in st.session_state:
    st.session_state["current_page"] = PAGES[0]
if "_go_page" in st.session_state:
    st.session_state["current_page"] = st.session_state.pop("_go_page")
if "symptoms_selected" not in st.session_state:
    st.session_state["symptoms_selected"] = []

with st.sidebar:
    st.markdown(
        '<div class="med-brand"><div class="med-logo">✚</div>'
        '<div><div class="med-brand-title">Smart Medical<br>Assistant</div>'
        '<div class="med-brand-sub">AI HEALTH PLATFORM</div></div></div>',
        unsafe_allow_html=True,
    )
    sidebar_status_slot = st.empty()
    st.markdown('<div class="side-label">ĐIỀU HƯỚNG HỆ THỐNG</div>', unsafe_allow_html=True)
    page = st.radio("Điều hướng", PAGES, key="current_page", label_visibility="collapsed")
    with st.expander("⚙️ Cấu hình mô hình AI", expanded=False):
        root_dir = st.text_input("Thư mục mô hình", "results")
        models = discover_models(root_dir)
        best_path = (BASE / root_dir / "best_model.joblib") if not Path(root_dir).is_absolute() else (Path(root_dir) / "best_model.joblib")
        selected_default = 0
        if best_path.is_file() and models:
            try:
                best_info = load_model(str(best_path), stamp(best_path))
                best_name = str(best_info.get("model_name", "")) if isinstance(best_info, dict) else ""
                selected_default = next((i for i, path in enumerate(models) if path.stem == best_name), 0)
            except Exception:
                pass
        options = [str(x) for x in models] + ["✎ Nhập đường dẫn khác"]
        selected_model = st.selectbox(
            "Chọn mô hình",
            options,
            index=selected_default,
            format_func=lambda s: s if s.startswith("✎") else Path(s).stem.replace("_", " · "),
        )
        custom_path = st.text_input("Đường dẫn file mô hình", "results/best_model.joblib") if selected_model.startswith("✎") else selected_model
        model_path = Path(custom_path).expanduser()
        if not model_path.is_absolute():
            model_path = BASE / model_path
        kb_setting = st.text_input("Tệp lời khuyên", "data/symptom_precaution.csv")
        test_setting = st.text_input("Tệp ca Test", "results/test_set.csv")
        dg.MIN_CONF = st.slider("Ngưỡng cảnh báo R3", 0.05, 0.90, 0.40, 0.05)
        st.caption(f"Đã phát hiện {len(models)} mô hình · Có thể chọn 1 trong 10 sau huấn luyện.")
    st.markdown(
        '<div class="side-footer">🔬 Hệ thống hỗ trợ nghiên cứu AI, không dùng để tự chẩn đoán hay kê đơn thuốc.</div>',
        unsafe_allow_html=True,
    )

kb_file = Path(kb_setting).expanduser()
if not kb_file.is_absolute():
    kb_file = BASE / kb_file
test_file = Path(test_setting).expanduser()
if not test_file.is_absolute():
    test_file = BASE / test_file
if not test_file.is_file() and test_setting.strip().replace("\\", "/") == "results/test_set.csv":
    fallback_test = BASE / "data" / "Testing.csv"
    if fallback_test.is_file():
        test_file = fallback_test
kb = load_table(str(kb_file), stamp(kb_file)) if kb_file.is_file() else {}

bundle = None
if model_path.is_file():
    try:
        bundle = load_model(str(model_path), stamp(model_path))
        if not isinstance(bundle, dict) or not {"model", "label_encoder", "symptoms"}.issubset(bundle):
            st.error("Cấu trúc mô hình không hợp lệ. Bundle phải có model, label_encoder và symptoms.")
            bundle = None
    except Exception as exc:
        st.error(f"Không tải được mô hình: {exc}")

if bundle:
    model = bundle["model"]
    le = bundle["label_encoder"]
    symptoms = list(bundle["symptoms"])
    model_name = str(bundle.get("model_name", model_path.stem))
    sidebar_status_slot.markdown(
        f'<div class="side-status"><span class="side-dot"></span>AI Sẵn sàng · {html_safe(model_name.replace("_", " "))}</div>',
        unsafe_allow_html=True,
    )
else:
    model, le = None, None
    training_file = BASE / "data" / "Training.csv"
    if training_file.is_file():
        symptoms = [
            x.strip()
            for x in pd.read_csv(training_file, nrows=0).columns
            if x.strip() != "prognosis" and not x.startswith("Unnamed")
        ]
    else:
        symptoms = list(vi.SYMPTOM_VI)
    model_name = "Chưa có mô hình"
    sidebar_status_slot.markdown(
        '<div class="side-status"><span class="side-dot preview"></span>Chế độ xem trước giao diện</div>',
        unsafe_allow_html=True,
    )

st.session_state["symptoms_selected"] = [
    s for s in st.session_state.get("symptoms_selected", []) if s in symptoms
]

unknown = [s for s in symptoms if s not in vi.SYMPTOM_VI]
if unknown:
    st.warning(f"Chưa dịch {len(unknown)} triệu chứng của mô hình. Vui lòng bổ sung nhãn tiếng Việt trước khi sử dụng.")

accuracy = None
performance_file = BASE / "results" / "test_results.csv"
if performance_file.is_file() and bundle is not None:
    try:
        test_scores = load_csv(str(performance_file), stamp(performance_file))
        match = test_scores[test_scores["Model"].astype(str) == model_name]
        if not match.empty:
            val = float(match.iloc[0]["Accuracy"])
            accuracy = val if np.isfinite(val) and 0 <= val <= 1 else None
    except (ValueError, KeyError, TypeError):
        pass

hero_titles = {
    PAGES[0]: ("Chẩn đoán hỗ trợ bằng <em>AI</em>", "Khai báo triệu chứng lâm sàng để AI phân tích, xếp hạng khả năng bệnh và kiểm tra các dấu hiệu cảnh báo."),
    PAGES[1]: ("Kết quả <em>phân tích AI</em>", "Hiển thị nhóm bệnh xếp hạng cao nhất, phân tích triệu chứng đóng góp và đối chiếu hệ luật an toàn."),
    PAGES[2]: ("Kế hoạch điều trị <em>thông minh</em>", "Phương án chăm sóc tổng quát, ưu tiên ban đầu, lộ trình theo dõi và thời điểm cần gặp bác sĩ."),
}
hero_title, hero_desc = hero_titles[page]
hero_art = load_asset("hero_treatment_clean.webp" if page == PAGES[2] else "hero_diagnosis.webp")
hero_style = "med-hero med-hero-treatment" if page == PAGES[2] else "med-hero"
hero_img_html = f'<img src="{hero_art}" alt="Minh họa y tế thông minh" />' if hero_art else ""
st.markdown(
    f'<div class="{hero_style}">{hero_img_html}'
    f'<div class="med-hero-body"><div class="eyebrow-hero"><span class="hero-symbol">✚</span> HỆ THỐNG HỖ TRỢ CHẨN ĐOÁN Y TẾ & LẬP KẾ HOẠCH ĐIỀU TRỊ THÔNG MINH</div>'
    f'<h1>{hero_title}</h1><p>{html_safe(hero_desc)}</p>'
    f'<div class="hero-pills"><span>✦ {len(symptoms)} Triệu chứng &amp; 41 Bệnh lý</span>'
    f'<span>◉ 10 Mô hình AI &amp; 5 Độ đo</span><span>🛡️ Hệ luật cảnh báo IF-THEN</span></div></div></div>',
    unsafe_allow_html=True,
)

stage = PAGES.index(page)
step_names = (
    ("Khai báo triệu chứng", "Tìm kiếm & chọn nhanh"),
    ("Kết quả phân tích", "Top 3 & Giải thích AI"),
    ("Kế hoạch chăm sóc", "Lộ trình & Tái khám"),
)
step_html = ['<div class="med-progress">']
for i, (name, hint) in enumerate(step_names):
    state = "current" if i == stage else ("complete" if i < stage else "")
    badge = "✓" if i < stage else f"{i + 1:02d}"
    step_html.append(
        f'<div class="med-step {state}"><div class="med-step-number">{badge}</div>'
        f'<div><div class="med-step-title">{name}</div><div class="med-step-detail">{hint}</div></div></div>'
    )
step_html.append("</div>")
st.markdown("".join(step_html), unsafe_allow_html=True)

if not bundle:
    st.info("📁 Chưa có mô hình đã huấn luyện. Bạn vẫn có thể trải nghiệm giao diện. Để chạy dự đoán thật, hãy chạy `python train_evaluate.py --data data/Training.csv` hoặc chép file `.joblib` vào `results/models/`.")

if page == PAGES[0]:
    left, right = st.columns([1.26, 1], gap="large")
    with left:
        heading("🩺 1. Khai báo triệu chứng", "Tìm kiếm trực tiếp hoặc chọn nhanh theo nhóm triệu chứng phổ biến")
        st.multiselect(
            "Tìm và chọn triệu chứng",
            options=symptoms,
            key="symptoms_selected",
            format_func=vi.symptom_label,
            placeholder="Ví dụ: sốt cao, ho, đau họng, đau đầu, khó thở…",
        )
        chosen = list(st.session_state["symptoms_selected"])
        chosen_set = set(chosen)

        readiness_pct = min(100, int(len(chosen) / 4 * 100))
        readiness_note = (
            "Sẵn sàng phân tích tốt" if len(chosen) >= 3
            else ("Nên chọn thêm 1–2 triệu chứng để tăng độ phân biệt" if chosen else "Chưa chọn triệu chứng nào")
        )
        st.markdown(
            f'<div class="readiness-bar-wrap">'
            f'<div class="readiness-head"><span>Độ đầy đủ thông tin đầu vào ({len(chosen)} triệu chứng)</span><span>{html_safe(readiness_note)}</span></div>'
            f'<div class="readiness-track"><div class="readiness-fill" style="width:{readiness_pct}%"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-kicker"><span>⚡ Chọn nhanh theo nhóm triệu chứng</span></div>', unsafe_allow_html=True)
        group_tabs = st.tabs(list(SYMPTOM_GROUPS.keys()))
        symptom_pool = set(symptoms)
        for tab, (group_name, codes) in zip(group_tabs, SYMPTOM_GROUPS.items()):
            with tab:
                valid_codes = [c for c in codes if c in symptom_pool]
                cols = st.columns(2, gap="small")
                for idx_btn, code in enumerate(valid_codes):
                    is_on = code in chosen_set
                    label = f"{'✓ ' if is_on else '+ '}{vi.symptom_label(code)}"
                    with cols[idx_btn % 2]:
                        st.button(
                            label,
                            key=f"quick_{group_name}_{code}",
                            type="primary" if is_on else "secondary",
                            use_container_width=True,
                            on_click=toggle_symptom,
                            args=(code,),
                        )

        st.markdown(f'<div class="section-kicker"><span>Triệu chứng đã chọn ({len(chosen)})</span></div>', unsafe_allow_html=True)
        if chosen:
            st.markdown(f'<div class="pro-panel" style="padding:14px 16px;">{pills(chosen)}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-state-pro">Hãy tìm triệu chứng ở ô phía trên hoặc nhấn các thẻ chọn nhanh theo nhóm.</div>', unsafe_allow_html=True)

        c1, c2 = st.columns([2.1, 1], gap="small")
        with c1:
            if st.button("✦ Phân tích chẩn đoán bằng AI  →", type="primary", use_container_width=True, disabled=not chosen or model is None):
                try:
                    result = predict(model, le, symptoms, chosen, str(model_path), model_name, kb)
                except Exception as exc:
                    st.error(f"Không thể dự đoán: {exc}")
                else:
                    st.session_state["analysis_result"] = result
                    navigate(PAGES[1])
        with c2:
            st.button("↺ Xóa tất cả", on_click=reset_symptoms, use_container_width=True)

        st.write("")
        with st.expander("🧪 Nạp ca thử nghiệm từ tập Test (tùy chọn)", expanded=False):
            if test_file.is_file():
                df = load_csv(str(test_file), stamp(test_file))
                st.caption(f"Đang sử dụng: `{test_file.relative_to(BASE) if test_file.is_relative_to(BASE) else test_file}` ({len(df)} ca)")
                if len(df):
                    if "test_sample_index" in st.session_state:
                        current_index = int(st.session_state["test_sample_index"])
                        if not 0 <= current_index < len(df):
                            st.session_state["test_sample_index"] = 0
                    st.number_input(
                        "Mã số ca mẫu (từ 0)",
                        min_value=0,
                        max_value=len(df) - 1,
                        value=0,
                        step=1,
                        key="test_sample_index",
                    )
                    st.button(
                        "Nạp ca thử nghiệm",
                        use_container_width=True,
                        on_click=load_test_sample,
                        args=(df, symptoms),
                    )
                    if st.session_state.get("sample_load_error"):
                        st.error(st.session_state["sample_load_error"])
            else:
                st.caption("Cần có results/test_set.csv (được tạo sau khi huấn luyện).")

    with right:
        metrics_row(model_name, len(chosen), accuracy)
        has_proba = bool(model is not None and hasattr(model, "predict_proba"))
        st.markdown(
            f'<div class="model-strip">'
            f'<span class="model-chip {"ok" if bundle else "warn"}">{"● Đã nạp bundle" if bundle else "○ Chưa có mô hình"}</span>'
            f'<span class="model-chip">{"✓ Xuất xác suất Top-3" if has_proba else "≡ Xếp hạng theo điểm"}</span>'
            f'<span class="model-chip">Ngưỡng R3: {dg.MIN_CONF:.0%}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        previous = st.session_state.get("analysis_result")
        ranked_panel(previous["ranked"] if previous else None, title="Dự đoán từ lần phân tích gần nhất")
        if previous:
            if st.button("Xem chi tiết kết quả gần nhất →", use_container_width=True):
                navigate(PAGES[1])
        else:
            st.markdown(
                '<div class="pro-panel">'
                '<div class="pro-panel-head"><div class="pro-panel-icon">🧭</div>'
                '<div><div class="pro-panel-title">Quy trình suy luận của hệ thống</div>'
                '<div class="pro-panel-caption">Kết hợp Machine Learning và Hệ chuyên gia</div></div></div>'
                '<div class="plan-bullet"><span class="plan-dot">1</span><span>Mã hóa triệu chứng thành vector nhị phân 132 chiều.</span></div>'
                '<div class="plan-bullet"><span class="plan-dot">2</span><span>Mô hình AI xếp hạng Top 3 bệnh có xác suất hoặc điểm cao nhất.</span></div>'
                '<div class="plan-bullet"><span class="plan-dot">3</span><span>Hệ luật IF-THEN kiểm tra dấu hiệu cấp cứu &amp; lập kế hoạch chăm sóc.</span></div>'
                '</div>',
                unsafe_allow_html=True,
            )

elif page == PAGES[1]:
    result = st.session_state.get("analysis_result")
    if not result:
        st.markdown(
            '<div class="empty-state-pro">📊 Chưa có kết quả phân tích. Vui lòng chọn triệu chứng ở màn hình Chẩn đoán rồi nhấn nút phân tích.</div>',
            unsafe_allow_html=True,
        )
        if st.button("← Chuyển đến Chẩn đoán", type="primary"):
            navigate(PAGES[0])
    else:
        if str(model_path.resolve()) != result["model_path"] or stamp(model_path) != result["model_stamp"]:
            st.warning("Đã đổi mô hình sau lần phân tích trước. Kết quả hiển thị thuộc mô hình đã dùng khi dự đoán.")
        if result.get("truth"):
            st.info(f"🧪 Ca mẫu trong tập Test · Nhãn thực tế tham khảo: **{vi.disease_label(result['truth'])}**")

        alerts_ui(result)
        first = result["ranked"][0]
        urgent = emergency(result)
        brief_preview = bp.get_brief(first["name"], force_urgent=urgent)

        prob_val = first["prob"]
        if urgent or brief_preview.kind == "urgent":
            tier_text, tier_cls = "Ưu tiên đánh giá y tế", "rose"
        elif prob_val is not None and prob_val < dg.MIN_CONF:
            tier_text, tier_cls = "Độ tin cậy thấp (R3)", "amber"
        else:
            tier_text, tier_cls = "Kết quả xếp hạng #1", "teal"

        st.markdown(
            f'<div class="diag-spotlight">'
            f'<div>'
            f'<div class="diag-badge-row">'
            f'<span class="diag-pill">KẾT QUẢ AI XẾP HẠNG ĐẦU · CHƯA XÁC NHẬN</span>'
            f'<span class="diag-pill {tier_cls}">{html_safe(tier_text)}</span>'
            f'</div>'
            f'<div class="diag-title">{html_safe(vi.disease_label(first["name"]))}</div>'
            f'<div class="diag-meta">'
            f'<span>🧠 Mô hình: <strong>{html_safe(result["model_name"].replace("_", " "))}</strong></span>'
            f'<span>🏥 Chuyên khoa: <strong>{html_safe(brief_preview.clinician)}</strong></span>'
            f'<span>🩺 Đầu vào: <strong>{len(result["symptoms"])} triệu chứng</strong></span>'
            f'</div>'
            f'</div>'
            f'{prob_gauge_svg(prob_val)}'
            f'</div>',
            unsafe_allow_html=True,
        )

        lc, rc = st.columns([1.12, 0.88], gap="large")
        with lc:
            ranked_panel(result["ranked"], title="Phân tích chẩn đoán phân biệt (Top 3)")
            st.caption("Lưu ý: Điểm mô hình, kể cả khi có xác suất, không tương đương xác suất mắc bệnh ngoài thực tế.")

            # Kiểm toán các luật an toàn IF-THEN
            present_set = set(result["symptoms"])
            r1_hit = bool(present_set & {"weakness_of_one_body_side", "slurred_speech", "altered_sensorium"}) or ("coma" in present_set)
            r2_hit = {"chest_pain", "breathlessness"} <= present_set
            r3_hit = prob_val is not None and prob_val < dg.MIN_CONF
            st.markdown(
                '<div class="pro-panel">'
                '<div class="pro-panel-head"><div class="pro-panel-icon">🛡️</div>'
                '<div><div class="pro-panel-title">Kiểm tra hệ luật lâm sàng (IF-THEN)</div>'
                '<div class="pro-panel-caption">Sàng lọc tự động các dấu hiệu nguy hiểm và ngưỡng tin cậy</div></div></div>'
                '<div class="rule-audit-grid">'
                f'<div class="rule-card {"triggered" if r1_hit else "safe"}">R1 · Thần kinh &amp; Ý thức<br>{"⚠️ Có dấu hiệu cảnh báo" if r1_hit else "✓ Không kích hoạt"}</div>'
                f'<div class="rule-card {"triggered" if r2_hit else "safe"}">R2 · Đau ngực + Khó thở<br>{"⚠️ Có dấu hiệu cảnh báo" if r2_hit else "✓ Không kích hoạt"}</div>'
                f'<div class="rule-card {"warn" if r3_hit else "safe"}">R3 · Ngưỡng tin cậy ({dg.MIN_CONF:.0%})<br>{"⚠️ Dưới ngưỡng" if r3_hit else ("✓ Đạt ngưỡng" if prob_val is not None else "— Không xuất xác suất")}</div>'
                '</div></div>',
                unsafe_allow_html=True,
            )

        with rc:
            st.markdown(
                '<div class="pro-panel"><div class="pro-panel-head"><div class="pro-panel-icon">🩺</div>'
                '<div><div class="pro-panel-title">Triệu chứng đầu vào</div>'
                f'<div class="pro-panel-caption">Tổng cộng {len(result["symptoms"])} triệu chứng được ghi nhận</div></div></div>'
                + pills(result["symptoms"])
                + '</div>',
                unsafe_allow_html=True,
            )

            xai_items, xai_mode = explain_case(model, le, symptoms, result["symptoms"], first["name"])
            if xai_items and str(model_path.resolve()) == result["model_path"]:
                max_abs = max((abs(v) for _, v in xai_items), default=1.0) or 1.0
                rows_html = []
                for sym_code, val in xai_items:
                    pct_bar = max(8, min(100, round(abs(val) / max_abs * 100)))
                    neg_cls = "neg" if val < 0 else ""
                    rows_html.append(
                        f'<div class="xai-row">'
                        f'<div class="xai-name">{html_safe(vi.symptom_label(sym_code))}</div>'
                        f'<div class="xai-track"><div class="xai-fill {neg_cls}" style="width:{pct_bar}%"></div></div>'
                        f'<div class="xai-val">{val:+.2f}</div>'
                        f'</div>'
                    )
                st.markdown(
                    '<div class="pro-panel"><div class="pro-panel-head"><div class="pro-panel-icon">🔍</div>'
                    '<div><div class="pro-panel-title">Giải thích đóng góp triệu chứng</div>'
                    f'<div class="pro-panel-caption">{html_safe(xai_mode)} đối với bệnh xếp hạng #1</div></div></div>'
                    + "".join(rows_html)
                    + '</div>',
                    unsafe_allow_html=True,
                )

        c1, c2 = st.columns(2, gap="small")
        with c1:
            if st.button("← Chỉnh sửa triệu chứng", use_container_width=True):
                navigate(PAGES[0])
        with c2:
            if st.button("📋 Lập kế hoạch điều trị thông minh →", type="primary", use_container_width=True):
                navigate(PAGES[2])

elif page == PAGES[2]:
    result = st.session_state.get("analysis_result")
    if not result:
        st.markdown(
            '<div class="empty-state-pro">📋 Chưa có kết quả phân tích. Hãy khai báo triệu chứng và chạy mô hình trước khi xem kế hoạch chăm sóc tham khảo.</div>',
            unsafe_allow_html=True,
        )
        if st.button("← Bắt đầu chẩn đoán", type="primary"):
            navigate(PAGES[0])
    else:
        top = result["ranked"][0]
        urgent = emergency(result)
        brief = bp.get_brief(top["name"], force_urgent=urgent)
        disease_name = vi.disease_label(top["name"])
        score_text = fmt_prob(top["prob"])
        raw_symptoms = [vi.symptom_label(s) for s in result["symptoms"]]
        visible_symptoms = raw_symptoms[:5]
        symptom_tags = "".join(f'<span class="tp-tag">{html_safe(label)}</span>' for label in visible_symptoms)
        if len(raw_symptoms) > 5:
            symptom_tags += f'<span class="tp-tag tp-more">+{len(raw_symptoms) - 5} khác</span>'

        st.markdown(
            f'<div class="tp-diagnosis">'
            f'<div class="tp-diagnosis-icon">🩺</div>'
            f'<div class="tp-diagnosis-primary">'
            f'<div class="tp-eyebrow">BỆNH DO AI GỢI Ý · CHƯA ĐƯỢC BÁC SĨ XÁC NHẬN</div>'
            f'<div class="tp-diagnosis-title">{html_safe(disease_name)}</div>'
            f'<div class="tp-score">🎯 Điểm dự đoán của mô hình: <strong>{html_safe(score_text)}</strong></div>'
            f'<div class="tp-subnote">Diễn tiến tham khảo: {html_safe(brief.horizon)}</div>'
            f'</div>'
            f'<div class="tp-diagnosis-symptoms"><div class="tp-symptom-heading">📋 Triệu chứng đã khai báo ({len(raw_symptoms)})</div><div class="tp-tags">{symptom_tags}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if urgent or brief.kind == "urgent":
            st.error("⚠️ Có dấu hiệu hoặc bệnh nghi ngờ cần đánh giá y tế khẩn cấp. Hãy đến cơ sở y tế hoặc liên hệ 115 nếu tình trạng đang cấp tính. Lộ trình dưới đây là các giai đoạn chăm sóc *tại cơ sở y tế*, không phải lịch tự điều trị tại nhà.")
        alerts_ui(result)

        st.markdown('<div class="tp-kicker">KẾ HOẠCH CHĂM SÓC THAM KHẢO</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="tp-main-cards">'
            + card("Phương án điều trị chung", "Hướng chăm sóc và xử trí tổng quát", "🏡", brief.general, "tp-general")
            + card("Kế hoạch điều trị ban đầu", "Các ưu tiên trong giai đoạn đầu", "🗓️", brief.initial, "violet tp-initial")
            + card("Tái khám & Theo dõi", "Thời điểm và dấu hiệu cần đánh giá lại", "🩺", (brief.followup, brief.followup_note), "orange tp-followup")
            + '</div>',
            unsafe_allow_html=True,
        )

        milestones = "".join(
            f'<div class="tp-step"><div class="tp-step-dot">{i + 1 if i else "✓"}</div>'
            f'<div class="tp-step-card"><div class="tp-step-title">{html_safe(label)}</div>'
            f'<div class="tp-step-description">{html_safe(description)}</div></div></div>'
            for i, (label, description) in enumerate(brief.milestones[:3])
        )
        left, right = st.columns([1.25, 1], gap="medium")
        with left:
            tab_road, tab_daily = st.tabs(["📈 Lộ trình 3 chặng", "📅 Nhật ký mẫu theo ngày (1–14)"])
            with tab_road:
                st.markdown(
                    '<div class="tp-timeline-panel"><div class="tp-panel-title">📈 Lộ trình theo dõi <span>(tham khảo)</span></div>'
                    '<div class="tp-timeline">' + milestones + '</div>'
                    '<div class="tp-footnote">Thời gian và diễn tiến phụ thuộc nguyên nhân, mức độ bệnh và hướng dẫn từ bác sĩ.</div></div>',
                    unsafe_allow_html=True,
                )
            with tab_daily:
                full_plan = cp.URGENT_ASSESSMENT if urgent else cp.get_plan(top["name"])
                selected_day = st.slider("Chọn ngày trong khung theo dõi (1–14)", 1, 14, 1, key="tp_day_slider")
                day_info = cp.day_details(full_plan, selected_day)
                st.markdown(
                    f'<div class="tp-timeline-panel">'
                    f'<div class="tp-panel-title">Ngày {day_info["day"]}: {html_safe(day_info["label"])} <span>· {html_safe(day_info["stage"])}</span></div>'
                    f'<div class="tp-subnote"><strong>Mục tiêu:</strong> {html_safe(day_info["purpose"])} · <strong>Nhiệm vụ riêng:</strong> {html_safe(day_info["checkpoint"])}</div>'
                    f'<div class="tp-day-grid">'
                    f'<div class="tp-day-box"><b>🌅 Buổi sáng</b>{html_safe(day_info["morning"])}</div>'
                    f'<div class="tp-day-box"><b>☀️ Buổi chiều</b>{html_safe(day_info["afternoon"])}</div>'
                    f'<div class="tp-day-box"><b>🌙 Buổi tối</b>{html_safe(day_info["evening"])}</div>'
                    f'</div>'
                    f'<div class="tp-footnote">{html_safe(full_plan.scope)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        with right:
            checked_count = sum(1 for i in range(4) if st.session_state.get(f"tp_monitor_{i}", False))
            st.markdown(
                f'<div class="tp-monitor-header"><span>✅ Việc cần theo dõi hôm nay</span>'
                f'<span class="tp-monitor-pill">{checked_count}/4 đã ghi nhận</span></div>',
                unsafe_allow_html=True,
            )
            monitor_cols = st.columns(2, gap="small")
            monitor_labels = ["Triệu chứng", "Ăn uống", "Giấc ngủ", "Mức độ cải thiện"]
            for i, item in enumerate(monitor_labels):
                with monitor_cols[i % 2]:
                    st.checkbox(
                        item,
                        key=f"tp_monitor_{i}",
                        help="Đánh dấu nếu đã ghi nhận hôm nay. Dấu tích không xác nhận bệnh đã khỏi.",
                    )
            st.caption(f"Nên ghi nhận: {brief.watch}")
            st.markdown(
                f'<div class="tp-clinician">🏥 Chuyên khoa tham khảo: <strong>{html_safe(brief.clinician)}</strong></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="tp-watchout"><b>⚠️ Cần đánh giá sớm:</b> {html_safe(brief.warning)}</div>',
                unsafe_allow_html=True,
            )

        if result.get("advice"):
            advice_content = "".join(
                f'<div class="tp-advice-item"><span>✓</span><div>{html_safe(item)}</div></div>'
                for item in result["advice"]
            )
            st.markdown(
                f'<div class="tp-advice-panel">'
                f'<div class="tp-panel-title">💡 Lời khuyên chăm sóc tham khảo</div>'
                f'<p>Các khuyến nghị hỗ trợ từ bảng dữ liệu (vui lòng tham khảo ý kiến bác sĩ trước khi áp dụng).</p>'
                f'<div class="tp-advice-grid">{advice_content}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        report = bp.as_text(
            disease_name,
            raw_symptoms,
            brief,
            [x["message"] for x in result.get("alerts", [])],
        )
        if result.get("advice"):
            report += "\n\nLỜI KHUYÊN THAM KHẢO TỪ BẢNG DỮ LIỆU\n" + "\n".join(f"- {s}" for s in result["advice"])

        c1, c2, c3 = st.columns([1, 1.2, 1], gap="small")
        with c1:
            if st.button("← Quay lại kết quả", use_container_width=True):
                navigate(PAGES[1])
        with c2:
            st.download_button(
                "⬇️ Tải kế hoạch (.txt)",
                data=report.encode("utf-8-sig"),
                file_name="ke_hoach_cham_soc_tham_khao.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with c3:
            if st.button("🔄 Phân tích ca khác →", use_container_width=True):
                navigate(PAGES[0])

notice()
