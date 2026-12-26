"""Giao diện tóm tắt kế hoạch từ dữ liệu giáo dục care_plans.py.

Không kê đơn, không tự ước tính thời gian chữa khỏi. Khoảng tái khám chỉ hiển thị
khi đã có trong hướng dẫn chăm sóc dự án; các bệnh khác theo lịch bác sĩ.
"""
from dataclasses import dataclass
import care_plans as cp


@dataclass(frozen=True)
class BriefPlan:
    general: tuple[str, ...]
    initial: tuple[str, ...]
    followup: str
    followup_note: str
    horizon: str
    watch: str
    warning: str
    clinician: str
    kind: str
    milestones: tuple[tuple[str, str], ...]


FOLLOW_UP = {
    "Common Cold": ("Khoảng 7–14 ngày nếu chưa cải thiện", "Đến khám sớm hơn nếu khó thở, đau ngực hoặc sốt kéo dài."),
    "Gastroenteritis": ("Nếu triệu chứng vẫn kéo dài sau vài ngày", "Không trì hoãn khám nếu không uống/giữ được nước hoặc có dấu mất nước."),
    "Dengue": ("Theo lịch theo dõi sát của bác sĩ", "Nguy cơ có thể tăng khi bắt đầu hạ sốt; không tự chờ hết 14 ngày."),
    "Pneumonia": ("Theo hẹn sau khi bắt đầu điều trị", "Trao đổi lại với nơi khám nếu sốt hoặc khó thở không giảm như bác sĩ dự kiến."),
    "Urinary tract infection": ("Liên hệ nếu không cải thiện sau 48 giờ", "Thời điểm này dành cho việc đánh giá lại triệu chứng, không phải tự thay đổi thuốc."),
    "Acne": ("Sau vài tuần theo lịch bác sĩ", "Hiệu quả thường cần nhiều tuần–tháng; không kết luận chỉ sau vài ngày."),
    "Tuberculosis": ("Tái khám và xét nghiệm theo chuyên khoa lao", "Tiếp tục đầy đủ phác đồ; không tự ngừng thuốc khi thấy đỡ."),
    "Hepatitis C": ("Theo lịch xét nghiệm và tái khám chuyên khoa", "Mốc theo dõi phụ thuộc phác đồ và tình trạng gan."),
    "Hypoglycemia": ("Được đánh giá ngay nếu đang có triệu chứng", "Cần kế hoạch phòng tái phát và kiểm tra nguyên nhân với bác sĩ."),
    "Malaria": ("Cần thăm khám sớm, theo lịch điều trị", "Không tự chờ triệu chứng giảm; lịch tái khám phụ thuộc kết quả xét nghiệm."),
}


def get_brief(disease: str, *, force_urgent: bool = False) -> BriefPlan:
    p = cp.URGENT_ASSESSMENT if force_urgent else cp.get_plan(disease)
    urgent = force_urgent or p.kind == "urgent"
    if urgent:
        general = (
            "Cần được nhân viên y tế đánh giá và xử trí tại cơ sở y tế.",
            "Điều trị và theo dõi biến chứng theo chỉ định chuyên khoa.",
            "Sau khi ổn định, trao đổi kế hoạch phục hồi và chăm sóc tiếp theo.",
        )
        initial = (
            "Giai đoạn đầu: cung cấp thời điểm khởi phát và triệu chứng cho ê-kíp y tế.",
            "Khi ổn định: bác sĩ đánh giá đáp ứng, nguy cơ biến chứng và khả năng phục hồi.",
        )
        followup = "Theo lịch xuất viện hoặc chuyên khoa"
        followup_note = "Lịch tái khám được quyết định từ tình trạng thực tế; nếu có dấu hiệu nguy hiểm cấp tính, cần hỗ trợ y tế ngay."
        milestones = (("Ban đầu", "Đánh giá và điều trị tại cơ sở y tế"),
                      ("Khi ổn định", "Theo dõi đáp ứng, phòng biến chứng"),
                      ("Sau điều trị", "Tái khám, phục hồi theo chỉ định"))
    else:
        general = (p.goal.rstrip("."), p.afternoon.rstrip("."), p.evening.rstrip("."))
        initial = (p.phases[0].action.rstrip("."), p.phases[1].action.rstrip("."))
        followup, followup_note = FOLLOW_UP.get(disease, (
            ("Theo lịch bác sĩ chuyên khoa" if p.kind == "chronic" else "Theo lịch khám và mức độ cải thiện"),
            ("Điều trị và theo dõi có thể kéo dài; bác sĩ quyết định mốc xét nghiệm, tái khám."
             if p.kind == "chronic" else
             "Khám sớm nếu không cải thiện hoặc triệu chứng tăng; không áp dụng một mốc ngày chung cho mọi người.")))
        if p.kind == "chronic":
            milestones = (("Bước 1", "Đánh giá tình trạng, xét nghiệm khi cần"),
                          ("Bước 2", "Thực hiện kế hoạch bác sĩ, theo dõi đáp ứng"),
                          ("Bước 3", "Tái khám định kỳ, điều chỉnh khi cần"))
        else:
            milestones = (("Bắt đầu", p.phases[0].purpose),
                          ("Theo dõi sớm", p.phases[1].purpose),
                          ("Tái đánh giá", p.phases[2].purpose))
    return BriefPlan(tuple(general), tuple(initial), followup, followup_note,
                     p.horizon, p.watch, p.escalation, p.clinician, p.kind,
                     tuple(milestones))


def as_text(disease_label: str, symptoms: list[str], plan: BriefPlan, alerts: list[str]) -> str:
    lines = ["SMART MEDICAL ASSISTANT", "KẾ HOẠCH CHĂM SÓC / ĐIỀU TRỊ THAM KHẢO",
             "Dùng cho mục đích học thuật, không phải chỉ định y tế cá nhân.",
             f"Kết quả AI xếp hạng đầu (chưa xác nhận): {disease_label}",
             f"Triệu chứng: {', '.join(symptoms)}", f"Diễn tiến thường gặp: {plan.horizon}",
             f"Chuyên khoa phù hợp: {plan.clinician}", "", "1. PHƯƠNG ÁN ĐIỀU TRỊ CHUNG"]
    lines += [f"- {s}" for s in plan.general]
    lines += ["", "2. KẾ HOẠCH BAN ĐẦU"] + [f"- {s}" for s in plan.initial]
    lines += ["", "3. TÁI KHÁM", plan.followup, plan.followup_note,
              "", f"Theo dõi: {plan.watch}", f"Dấu hiệu cần được đánh giá sớm: {plan.warning}"]
    if alerts:
        lines += ["", "CẢNH BÁO ĐƯỢC KÍCH HOẠT:"] + alerts
    lines += ["", "Kết quả và lịch này không thay thế khám, chẩn đoán và quyết định điều trị của bác sĩ."]
    return "\n".join(lines)
