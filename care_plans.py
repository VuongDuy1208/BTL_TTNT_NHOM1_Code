"""Lộ trình giáo dục & theo dõi bệnh (không phải phác đồ điều trị).

Nguồn dữ liệu gốc của dự án chỉ có tên bệnh và 4 lời khuyên; các mốc thời gian
bên dưới là thông tin tổng quan / mốc tổ chức chăm sóc, KHÔNG tính toán từ AI.
Mọi điều trị bằng thuốc, thủ thuật, thời điểm tái khám do nhân viên y tế quyết định.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Phase:
    end: int
    title: str
    purpose: str
    action: str


@dataclass(frozen=True)
class Plan:
    kind: str            # mild, review, chronic, urgent
    horizon: str         # khoảng thời gian điển hình, hay ghi không xác định
    scope: str           # giải thích ý nghĩa 14 ngày của lịch
    clinician: str
    goal: str
    morning: str
    afternoon: str
    evening: str
    watch: str
    escalation: str
    phases: tuple[Phase, ...]
    source: tuple[str, ...] = ()


def phases(d1, d3, d7, d14):
    """Bốn giai đoạn có mục tiêu và hành động riêng. tuple (tên, mục tiêu, việc chính)."""
    return tuple(Phase(end, *data) for end, data in zip((1, 3, 7, 14), (d1, d3, d7, d14)))


def plan(kind, horizon, scope, clinician, goal, daily, watch, escalation, steps, sources=()):
    return Plan(kind, horizon, scope, clinician, goal, *daily, watch, escalation, phases(*steps), tuple(sources))


# Kế hoạch chăm sóc giáo dục, mục tiêu & các mốc theo dõi KHÔNG PHẢI chỉ định điều trị.
# Nhiều bệnh cần chẩn đoán và theo dõi liên tục; 14 ngày = khung để người dùng ghi nhật ký.
PLANS = {
    "Common Cold": plan("mild", "Thường cải thiện sau khoảng 7–14 ngày", "Lịch tự chăm sóc và theo dõi tối đa 14 ngày; không bảo đảm khỏi vào ngày 14.", "Bác sĩ đa khoa nếu kéo dài hoặc nặng lên", "Giảm khó chịu, nghỉ ngơi và theo dõi xu hướng cải thiện", (
        "Ghi mức độ nghẹt mũi, đau họng và nhiệt độ nếu có sốt; uống nước phù hợp.",
        "Nghỉ ngơi; có thể dùng nước muối sinh lý để vệ sinh mũi theo hướng dẫn.",
        "Đánh giá ho, giấc ngủ và khả năng sinh hoạt; chuẩn bị nghỉ đủ giấc."),
        "Sốt, ho, đau họng, nghẹt mũi và khả năng ăn uống.", "Khó thở, đau ngực, sốt kéo dài hoặc triệu chứng không cải thiện.", (
        ("Ngày khởi đầu", "Ghi rõ triệu chứng ban đầu.", "Ưu tiên nghỉ ngơi, theo dõi sốt và uống nước."),
        ("48–72 giờ đầu", "Đánh giá triệu chứng nào tăng, giảm.", "Kiểm tra sốt và khả năng uống nước; hạn chế tiếp xúc để giảm lây lan."),
        ("Ngày 4–7", "Tìm dấu hiệu cải thiện từng ngày.", "Duy trì vệ sinh mũi, tay và nghỉ ngơi; hỏi nhân viên y tế nếu tình trạng xấu đi."),
        ("Ngày 8–14", "Kiểm tra tiến trình hồi phục.", "Nếu ho/sốt kéo dài, tái đánh giá nguyên nhân với bác sĩ.")
    ), ("https://www.nhs.uk/conditions/common-cold/",)),

    "Gastroenteritis": plan("mild", "Thường vài ngày; tiêu chảy đôi khi kéo dài 5–7 ngày", "Theo dõi 14 ngày để xác nhận hồi phục, không mặc định kéo dài 14 ngày.", "Bác sĩ đa khoa nếu mất nước hoặc kéo dài", "Duy trì đủ dịch và nhận biết mất nước", (
        "Ghi số lần đi ngoài, nôn và khả năng giữ nước.", "Uống từng ngụm nhỏ thường xuyên; nghỉ và ăn nhẹ khi có thể.",
        "Theo dõi tiểu tiện, tình trạng mệt và vệ sinh tay trước khi nghỉ."),
        "Nôn, tiêu chảy, nước tiểu và khả năng giữ nước.", "Không giữ được nước, lừ đừ, dấu mất nước, phân có máu hoặc đau bụng dữ dội.", (
        ("Ngày đầu", "Nhận biết nguy cơ mất nước.", "Ghi số lần nôn/tiêu chảy; trao đổi bác sĩ nếu không uống được."),
        ("Ngày 2–3", "Đánh giá lượng nước và mức độ dung nạp thức ăn.", "Ăn khi có thể; giữ vệ sinh tay và tránh lây nhiễm."),
        ("Ngày 4–7", "Kiểm tra có đỡ dần không.", "Nếu tiêu chảy kéo dài hoặc nặng lên, cần được khám lại."),
        ("Ngày 8–14", "Xác nhận đã hồi phục hay cần đánh giá thêm.", "Nếu vẫn có triệu chứng, không tiếp tục tự theo dõi vô thời hạn.")
    ), ("https://www.nhs.uk/symptoms/diarrhoea-and-vomiting/",)),

    "Allergy": plan("review", "Thời gian tùy tác nhân; có thể tái phát", "14 ngày giúp ghi nhận yếu tố khởi phát, không phải thời gian chữa khỏi.", "Dị ứng – Miễn dịch hoặc bác sĩ đa khoa", "Nhận diện tác nhân và giảm phơi nhiễm", (
        "Ghi vị trí ngứa, phát ban và tác nhân tiếp xúc gần đây.", "Tránh các tác nhân đã biết, giữ môi trường sạch theo khả năng.",
        "Đối chiếu triệu chứng với thức ăn, môi trường và sinh hoạt trong ngày."),
        "Ngứa, mề đay, sưng, ho và mối liên hệ với tác nhân.", "Sưng lưỡi/môi/họng, khò khè hoặc khó thở cần cấp cứu.", (
        ("Ngày 1", "Sàng lọc dấu hiệu phản ứng nghiêm trọng.", "Ghi thuốc/thức ăn/môi trường đã tiếp xúc; báo bác sĩ khi nghi ngờ dị ứng."),
        ("Ngày 2–3", "Rà soát các yếu tố khởi phát.", "Ghi nhật ký triệu chứng và yếu tố nghi ngờ."),
        ("Ngày 4–7", "Đánh giá tần suất tái phát.", "Trao đổi chuyên gia nếu chưa rõ nguyên nhân hoặc triệu chứng kéo dài."),
        ("Ngày 8–14", "Tổng hợp nhật ký tác nhân.", "Chốt biện pháp tránh tác nhân đã được xác nhận với bác sĩ.")
    )),

    "Dengue": plan("review", "Thường 1–2 tuần theo dõi cấp tính; giai đoạn nguy cơ có thể xuất hiện khi hạ sốt", "14 ngày là khung theo dõi minh họa, việc tái khám/xét nghiệm do bác sĩ quyết định.", "Bác sĩ hoặc cơ sở y tế có khả năng theo dõi sốt xuất huyết", "Theo dõi sát dấu cảnh báo trong suốt thời gian bệnh", (
        "Ghi sốt, mạch và khả năng uống/tiểu tiện; làm theo lịch kiểm tra y tế.",
        "Nghỉ ngơi; chỉ bù dịch theo khả năng dung nạp và hướng dẫn của nhân viên y tế.",
        "Rà soát đau bụng, nôn, chảy máu, lừ đừ và thời điểm hạ sốt."),
        "Ngày khởi sốt, nhiệt độ, nước tiểu, đau bụng, nôn, xuất huyết.",
        "Đau bụng nhiều, nôn liên tục, chảy máu, lừ đừ, lạnh tay chân hoặc khó thở: đến viện ngay.", (
        ("Ngày đầu", "Cần xác nhận và phân tầng nguy cơ.", "Đi khám để bác sĩ xác định cách theo dõi và xét nghiệm khi cần."),
        ("Ngày 2–3", "Theo dõi sát diễn biến sốt và tình trạng dịch.", "Tái đánh giá theo hẹn, theo dõi nước tiểu và dấu mất nước."),
        ("Ngày 4–7", "Cảnh giác đặc biệt khi sốt bắt đầu giảm.", "Không coi hạ sốt là đã an toàn; bác sĩ đánh giá dấu cảnh báo và xét nghiệm."),
        ("Ngày 8–14", "Theo dõi hồi phục khi đã được xác nhận ổn định.", "Đánh giá khả năng ăn uống, sức lực, và tái khám theo hướng dẫn.")
    ), ("https://www.cdc.gov/dengue/hcp/clinical-care/index.html",)),

    "Pneumonia": plan("review", "Thường cải thiện trong 2–4 tuần sau điều trị; ho và mệt có thể kéo dài hơn", "14 ngày chỉ ghi nhận giai đoạn đầu; điều trị và thời gian hồi phục cần bác sĩ đánh giá.", "Bác sĩ nội/hô hấp", "Theo dõi đáp ứng điều trị và mức độ khó thở", (
        "Ghi sốt, ho, nhịp thở và mức khó thở khi sinh hoạt.", "Nghỉ; uống nước phù hợp; dùng thuốc chỉ theo đơn đã được kê.",
        "Ghi diễn biến ho/đờm, mệt và kết quả theo dõi được bác sĩ dặn."),
        "Khó thở, sốt, đau ngực, ho và mức hoạt động.", "Khó thở tăng, lú lẫn, đau ngực nặng, tím tái hoặc không cải thiện theo hẹn.", (
        ("Ngày 1", "Cần khám để xác nhận mức độ nặng.", "Thực hiện đánh giá lâm sàng và phác đồ điều trị do bác sĩ chỉ định."),
        ("Ngày 2–3", "Kiểm tra đáp ứng ban đầu.", "Liên hệ bác sĩ nếu sốt/khó thở không cải thiện như dự kiến."),
        ("Ngày 4–7", "Theo dõi tiến trình giảm sốt và ho.", "Tuân thủ hướng dẫn điều trị; nghỉ ngơi và tránh khói thuốc."),
        ("Ngày 8–14", "Đánh giá khả năng hồi phục và nhu cầu tái khám.", "Theo dõi sức chịu đựng khi hoạt động nhẹ theo hướng dẫn bác sĩ.")
    ), ("https://www.nhs.uk/conditions/pneumonia/",)),

    "Urinary tract infection": plan("review", "Nhiều trường hợp cải thiện trong vài ngày sau điều trị thích hợp", "14 ngày là lịch theo dõi; thời gian dùng thuốc do bác sĩ quyết định.", "Bác sĩ đa khoa/tiết niệu", "Theo dõi giảm tiểu buốt và phát hiện nhiễm trùng tiến triển", (
        "Ghi số lần đi tiểu, cảm giác rát và nhiệt độ nếu có sốt.", "Uống nước phù hợp; thực hiện đúng hướng dẫn điều trị đã nhận.",
        "Ghi đau hông lưng, sốt hoặc bất thường mới."),
        "Tiểu buốt, tiểu gấp, sốt, đau hông lưng.", "Sốt cao, rét run, đau hông lưng, nôn hoặc không cải thiện sau 48 giờ cần khám gấp.", (
        ("Ngày 1", "Xác định nhiễm trùng và đối tượng nguy cơ.", "Trao đổi bác sĩ về xét nghiệm, điều trị và những yếu tố cần lưu ý."),
        ("Ngày 2–3", "Kiểm tra cải thiện sau hướng xử trí.", "Liên hệ nơi khám nếu không đỡ trong 48 giờ hoặc xấu đi."),
        ("Ngày 4–7", "Theo dõi triệu chứng còn sót.", "Hoàn tất hướng dẫn điều trị đúng đơn; không tự kéo dài hay đổi thuốc."),
        ("Ngày 8–14", "Xác nhận hết triệu chứng hoặc tái khám.", "Hỏi bác sĩ nếu có tiểu máu/triệu chứng tái phát.")
    ), ("https://www.nhs.uk/conditions/urinary-tract-infections-utis/",)),

    "Acne": plan("chronic", "Cải thiện thường cần 2–3 tháng hoặc lâu hơn", "14 ngày đầu là giai đoạn hình thành thói quen, không phải lúc khỏi mụn.", "Bác sĩ da liễu nếu mụn viêm nhiều, đau hoặc để sẹo", "Chăm sóc da đều đặn, tránh kích ứng và theo dõi chậm", (
        "Rửa mặt nhẹ nhàng; theo đúng chỉ dẫn sản phẩm đã được chuyên gia đồng ý.",
        "Không cạy nặn mụn; tránh chạm tay lên mặt và sản phẩm gây kích ứng.",
        "Làm sạch dịu nhẹ, quan sát khô đỏ và ghi sản phẩm mới đã dùng."),
        "Mụn viêm mới, mức đỏ, khô rát và dấu để sẹo.", "Mụn nang đau nhiều, sẹo hoặc kích ứng nặng cần khám chuyên khoa.", (
        ("Ngày 1", "Ghi nhận tình trạng da ban đầu.", "Chọn quy trình chăm sóc nhẹ nhàng, tránh thay quá nhiều sản phẩm."),
        ("Ngày 2–3", "Đánh giá mức dung nạp.", "Quan sát đỏ/rát, duy trì chăm sóc dịu nhẹ."),
        ("Ngày 4–7", "Củng cố thói quen đều đặn.", "Không nặn mụn, ghi tình trạng viêm mới nếu xuất hiện."),
        ("Ngày 8–14", "Đánh giá kích ứng, chưa vội kết luận hiệu quả.", "Đặt lịch tái đánh giá sau vài tuần theo chỉ định.")
    ), ("https://www.nhs.uk/conditions/acne/treatment/",)),

    "Tuberculosis": plan("chronic", "Điều trị lao nhạy thuốc thường cần khoảng 4–9 tháng, tùy phác đồ", "14 ngày đầu chỉ hỗ trợ tổ chức việc tuân thủ; không được tự ngừng điều trị.", "Chuyên khoa lao và bệnh phổi", "Tuân thủ điều trị, theo dõi tác dụng không mong muốn và phòng lây nhiễm", (
        "Thực hiện lịch dùng thuốc do chương trình chống lao/bác sĩ hướng dẫn; ghi lại triệu chứng.",
        "Duy trì dinh dưỡng, nghỉ ngơi và các biện pháp kiểm soát lây nhiễm được hướng dẫn.",
        "Kiểm tra lịch khám, xét nghiệm và các biểu hiện bất thường của thuốc."),
        "Ho, sốt, mệt, khả năng dung nạp thuốc và lịch khám.", "Khó thở, ho ra máu hoặc tác dụng phụ nặng cần đánh giá y tế ngay.", (
        ("Ngày 1", "Xác nhận phác đồ và lịch quản lý chuyên khoa.", "Nhận hướng dẫn rõ về tuân thủ, tái khám, giám sát dùng thuốc."),
        ("Ngày 2–3", "Bám sát điều trị và phản ứng ban đầu.", "Không bỏ liều hay tự thay đổi thuốc; báo bất thường."),
        ("Ngày 4–7", "Kiểm tra theo dõi và kiểm soát lây.", "Thực hiện xét nghiệm và biện pháp phòng lây theo chỉ định."),
        ("Ngày 8–14", "Tổng kết 2 tuần đầu và lên lịch tiếp.", "Tiếp tục phác đồ nhiều tháng theo bác sĩ; không dùng mốc 14 ngày để kết thúc.")
    ), ("https://www.cdc.gov/tb/hcp/treatment/tuberculosis-disease.html",)),

    "Hepatitis C": plan("chronic", "Một số phác đồ điều trị virus kéo dài khoảng 8–12 tuần; có thể lâu hơn", "14 ngày đầu nhằm chuẩn bị/tuân thủ; thời lượng thật tùy kết quả chuyên khoa.", "Chuyên khoa gan mật", "Kiểm tra giai đoạn bệnh và tuân thủ liệu trình được kê", (
        "Ghi thuốc đã được kê (nếu có), triệu chứng và câu hỏi cần hỏi bác sĩ.",
        "Tránh rượu; ăn uống đầy đủ, không tự thêm thảo dược/thuốc.",
        "Ghi tác dụng không mong muốn và lịch xét nghiệm cần tuân thủ."),
        "Mệt, vàng da, biểu hiện tác dụng phụ và xét nghiệm theo chỉ định.", "Lơ mơ, chảy máu, vàng da tăng nhanh hoặc đau bụng nhiều cần khám ngay.", (
        ("Ngày 1", "Xác minh tình trạng virus và mức độ tổn thương gan.", "Tham khảo bác sĩ về xét nghiệm và phương án điều trị phù hợp."),
        ("Ngày 2–3", "Nắm rõ lịch kiểm tra và dùng thuốc.", "Không tự khởi đầu phác đồ hoặc thay đổi thuốc."),
        ("Ngày 4–7", "Theo dõi dung nạp và sinh hoạt.", "Ghi triệu chứng mới, trao đổi về tương tác thuốc với chuyên khoa."),
        ("Ngày 8–14", "Chốt kế hoạch theo dõi dài hơn.", "Bám lịch tái khám, xét nghiệm đánh giá đáp ứng theo chỉ định.")
    ), ("https://www.who.int/news-room/fact-sheets/detail/hepatitis-c",)),

    "Heart attack": plan("urgent", "Giai đoạn cấp tính và phục hồi kéo dài nhiều tuần–tháng; không có thời hạn cố định", "14 ngày minh họa các mốc chăm sóc tại bệnh viện và sau xuất viện nếu đã ổn định.", "Cấp cứu – Tim mạch", "Ưu tiên xử trí cấp cứu, sau đó phục hồi chức năng tim mạch", (
        "Khi ở bệnh viện: hỏi ê-kíp về diễn biến, xét nghiệm và mục tiêu hôm nay.",
        "Làm theo kế hoạch theo dõi, vận động và ăn uống do ê-kíp điều trị giao.",
        "Ghi triệu chứng đau ngực/khó thở để báo ngay nhân viên y tế."),
        "Đau ngực, khó thở, mệt đột ngột và chỉ số do ê-kíp hướng dẫn.",
        "Đau ngực nghi nhồi máu cơ tim là cấp cứu: gọi 115 ngay, không chờ lịch trong ứng dụng.", (
        ("Ngày 1 – tại bệnh viện", "Đánh giá và xử trí cấp cứu do bác sĩ quyết định.", "Không áp dụng lịch tự điều trị tại nhà."),
        ("Ngày 2–3 – theo bác sĩ", "Theo dõi biến chứng và đáp ứng điều trị.", "Trao đổi các chỉ số cần theo dõi, thuốc được kê và kế hoạch chăm sóc."),
        ("Ngày 4–7 – khi ổn định", "Chuẩn bị chuyển giai đoạn phục hồi.", "Hỏi về vận động an toàn, phục hồi chức năng tim, lịch tái khám."),
        ("Ngày 8–14 – nếu xuất viện", "Thực hiện hướng dẫn phục hồi có giám sát.", "Tuân thủ kế hoạch bác sĩ và báo ngay triệu chứng tái phát.")
    )),

    "Paralysis (brain hemorrhage)": plan("urgent", "Phục hồi thường tính bằng tuần–tháng hoặc lâu hơn; tùy mức độ tổn thương", "14 ngày chỉ minh họa các giai đoạn do đội ngũ thần kinh/PHCN quản lý.", "Cấp cứu – Thần kinh / Phục hồi chức năng", "Ổn định cấp cứu rồi đánh giá chức năng và hỗ trợ phục hồi", (
        "Thân nhân hỏi nhân viên y tế về tình trạng thần kinh và mục tiêu chăm sóc trong ngày.",
        "Chỉ thực hiện tư thế, ăn uống và vận động theo hướng dẫn ê-kíp điều trị.",
        "Ghi những thay đổi tỉnh táo, lời nói, nuốt và sức cơ để báo nhân viên y tế."),
        "Ý thức, lời nói, vận động, khả năng nuốt và an toàn khi di chuyển.",
        "Yếu liệt đột ngột, nói khó hoặc rối loạn ý thức: gọi cấp cứu 115 ngay.", (
        ("Ngày 1 – cấp cứu", "Chẩn đoán hình ảnh và xử trí do bệnh viện quyết định.", "Không tự cho ăn/uống hay vận động khi chưa được đánh giá an toàn nuốt và ý thức."),
        ("Ngày 2–3 – theo dõi chuyên sâu", "Đánh giá ý thức, nuốt và nguy cơ biến chứng.", "Người chăm sóc phối hợp với đội ngũ y tế."),
        ("Ngày 4–7 – khi ổn định", "Lập mục tiêu phục hồi bước đầu.", "Trao đổi vật lý trị liệu/ngôn ngữ trị liệu nếu phù hợp."),
        ("Ngày 8–14 – theo bác sĩ", "Định hướng phục hồi dài hạn và chăm sóc an toàn.", "Thực hiện kế hoạch được chuyên gia PHCN cá nhân hóa.")
    )),
}


# Bổ sung 30 bệnh còn lại: mỗi bệnh có mục tiêu, hoạt động và lộ trình riêng.
# Những trường hợp không thể ước tính "số ngày chữa khỏi" được ghi rõ là không cố định.
_ADDITIONAL = [
    # key, kind, horizon, specialty, goal, morning, afternoon, evening, monitor, danger, four staged actions
    ("Fungal infection", "review", "Vài tuần, tùy loại nấm và vị trí", "Da liễu", "Giữ vùng da sạch, khô và đánh giá đáp ứng chăm sóc", "Ghi lại vùng da tổn thương và mức ngứa.", "Giữ vùng da khô thoáng, tránh dùng chung khăn và đồ cá nhân.", "Kiểm tra vùng lan rộng, kích ứng; thực hiện đúng hướng dẫn chuyên khoa.", "Đỏ, ngứa, kích thước vùng tổn thương.", "Tổn thương lan nhanh, đau, mưng mủ hoặc tái phát liên tục.", ("Xác định tổn thương qua khám nếu chưa rõ.", "Theo dõi giảm ngứa và kích ứng.", "Đánh giá vùng da có lan rộng không.", "Tái khám nếu chưa cải thiện.")),
    ("GERD", "chronic", "Có thể tái phát, cần kiểm soát dài hạn", "Tiêu hóa", "Nhận biết yếu tố khiến trào ngược tăng", "Ghi ợ nóng/ợ chua và thời điểm ăn.", "Tránh nằm ngay sau ăn, quan sát thức ăn gây khó chịu.", "Giữ khoảng cách phù hợp giữa bữa tối và giờ ngủ.", "Ợ nóng, khó nuốt, ho về đêm.", "Nuốt nghẹn tiến triển, nôn ra máu, sụt cân không rõ nguyên nhân.", ("Khảo sát yếu tố khởi phát.", "Điều chỉnh thói quen ăn, ngủ.", "Đánh giá triệu chứng theo bữa.", "Tham khảo bác sĩ nếu còn thường xuyên.")),
    ("Chronic cholestasis", "chronic", "Không xác định; tùy nguyên nhân gây ứ mật", "Gan mật", "Đánh giá nguyên nhân và theo dõi biểu hiện vàng da/ngứa", "Ghi mức ngứa và màu da, mắt.", "Ăn uống theo tư vấn bác sĩ, không tự dùng thảo dược.", "Kiểm tra lịch xét nghiệm gan và biểu hiện mới.", "Ngứa, vàng da, phân/nước tiểu thay đổi.", "Sốt kèm đau bụng, vàng da đậm hơn hoặc lú lẫn.", ("Đặt khám gan mật để xác định nguyên nhân.", "Rà soát xét nghiệm và thuốc đang dùng.", "Theo dõi triệu chứng và dinh dưỡng.", "Tiếp tục lịch chuyên khoa.")),
    ("Drug Reaction", "review", "Không có thời gian cố định; phụ thuộc loại phản ứng và thuốc", "Bác sĩ kê đơn / Dị ứng", "Xác định thuốc nghi ngờ và mức độ phản ứng", "Ghi tên thuốc, thời điểm dùng và triệu chứng.", "Liên hệ người kê đơn để được hướng dẫn cách xử trí.", "Quan sát da, niêm mạc, khó thở và báo bất thường.", "Phát ban, phù, sốt, rát da, khó thở.", "Khó thở, sưng họng, phồng rộp da, loét niêm mạc hoặc choáng: cấp cứu ngay.", ("Báo bác sĩ ngay khi nghi phản ứng thuốc.", "Ghi lịch diễn biến và thuốc liên quan.", "Theo dõi mức giảm biểu hiện theo bác sĩ.", "Hoàn thiện hồ sơ dị ứng thuốc.")),
    ("Peptic ulcer diseae", "review", "Thường nhiều tuần sau điều trị, cần xác định nguyên nhân", "Tiêu hóa", "Theo dõi đau thượng vị và tuân thủ kế hoạch được kê", "Ghi đau bụng và liên quan bữa ăn.", "Ăn đúng bữa; tránh chất kích thích nếu làm nặng triệu chứng.", "Ghi đau về đêm và các thuốc đang dùng để hỏi bác sĩ.", "Đau thượng vị, nôn, dấu chảy máu.", "Nôn ra máu, phân đen hoặc đau bụng dữ dội.", ("Khám để xác định căn nguyên, bao gồm H. pylori khi cần.", "Theo dõi thay đổi đau/ăn uống.", "Đánh giá đáp ứng điều trị theo đơn.", "Lên lịch tái khám nếu dai dẳng.")),
    ("AIDS", "chronic", "Điều trị và theo dõi lâu dài, không có số ngày kết thúc chung", "Truyền nhiễm / HIV", "Duy trì chăm sóc HIV và phòng bệnh cơ hội", "Tuân thủ lịch điều trị ARV được kê và ghi triệu chứng.", "Ăn đủ chất, nghỉ ngơi và phòng phơi nhiễm theo hướng dẫn.", "Ghi phản ứng không mong muốn và lịch khám/xét nghiệm.", "Sốt, ho, mệt, cân nặng và lịch xét nghiệm.", "Sốt cao kéo dài, khó thở, lú lẫn hoặc triệu chứng nặng.", ("Kết nối cơ sở quản lý HIV.", "Nắm lịch điều trị và xét nghiệm.", "Theo dõi tình trạng sức khỏe hằng ngày.", "Duy trì chăm sóc chuyên khoa lâu dài.")),
    ("Diabetes", "chronic", "Bệnh mạn tính; theo dõi dài hạn", "Nội tiết", "Tạo nhật ký theo dõi phù hợp kế hoạch bác sĩ", "Theo dõi đường huyết nếu được hướng dẫn; ghi thuốc theo đơn.", "Ăn đủ chất, giờ giấc đều; hoạt động phù hợp sức khỏe.", "Ghi bất thường đường huyết và chuẩn bị lịch khám.", "Đường huyết theo hướng dẫn, khát nhiều, mệt, tiểu nhiều.", "Lơ mơ, ngất, mất nước nặng hoặc nghi rối loạn đường huyết nặng.", ("Khám/xác nhận loại bệnh và kế hoạch cá nhân.", "Học cách ghi nhật ký đúng.", "Kiểm tra tính khả thi của thói quen.", "Tổng hợp nhật ký để bác sĩ điều chỉnh.")),
    ("Bronchial Asthma", "chronic", "Kiểm soát lâu dài; mức ổn định thay đổi", "Hô hấp", "Giảm tiếp xúc tác nhân khởi phát và theo dõi triệu chứng", "Ghi ho, khò khè, thức giấc do khó thở.", "Tránh khói bụi, tác nhân đã biết; dùng thuốc đúng đơn.", "Đối chiếu số cơn, việc dùng thuốc và kế hoạch hành động do bác sĩ cấp.", "Khò khè, khó thở, thức giấc, giới hạn hoạt động.", "Khó thở nghiêm trọng, không nói thành câu hoặc thuốc cắt cơn không hiệu quả.", ("Khám để đánh giá kiểm soát hen.", "Rà soát tác nhân và kỹ thuật dùng dụng cụ với bác sĩ.", "Theo dõi triệu chứng trong sinh hoạt.", "Điều chỉnh kế hoạch hành động cùng chuyên khoa.")),
    ("Hypertension", "chronic", "Theo dõi lâu dài; không có mốc khỏi bệnh chung", "Tim mạch / Nội tổng quát", "Tạo thói quen theo dõi huyết áp đúng hướng dẫn", "Đo/ghi huyết áp khi bác sĩ yêu cầu, nghỉ vài phút trước khi đo.", "Ăn uống cân đối, nghỉ và vận động phù hợp.", "Rà soát nhật ký huyết áp và thuốc đã kê.", "Số đo huyết áp, triệu chứng bất thường, lịch dùng thuốc.", "Đau ngực, khó thở, yếu liệt hoặc đau đầu dữ dội đột ngột.", ("Xác định kế hoạch theo dõi với bác sĩ.", "Ghi các mốc đo nhất quán.", "Đánh giá các yếu tố sinh hoạt.", "Tổng hợp số đo để trao đổi lần tái khám.")),
    ("Migraine", "review", "Cơn đau có thể vài giờ đến vài ngày; có thể tái phát", "Thần kinh", "Nhận diện tác nhân và theo dõi mức ảnh hưởng", "Ghi mức đau, vị trí và dấu báo trước.", "Nghỉ trong môi trường yên tĩnh khi có cơn; uống nước phù hợp.", "Ghi giấc ngủ, bữa ăn và yếu tố kích phát.", "Số cơn đau, mức đau, buồn nôn, nhạy sáng.", "Đau đầu dữ dội đột ngột, yếu liệt, sốt kèm cứng gáy hoặc thay đổi ý thức.", ("Ghi đặc điểm cơn và sàng lọc dấu bất thường.", "Theo dõi giấc ngủ và tác nhân.", "Nhận biết mẫu tái phát.", "Trao đổi bác sĩ nếu cơn thường xuyên.")),
    ("Cervical spondylosis", "chronic", "Triệu chứng có thể kéo dài hoặc tái phát", "Cơ xương khớp / PHCN", "Giảm tư thế gây khó chịu và cải thiện chức năng an toàn", "Ghi đau cổ, tê lan xuống tay.", "Nghỉ ngắn khi ngồi lâu, thay đổi tư thế nhẹ nhàng.", "Đánh giá khả năng sinh hoạt và câu hỏi cho chuyên gia PHCN.", "Đau cổ, hạn chế vận động, tê/ yếu tay.", "Yếu tay chân tăng, đi đứng khó, mất kiểm soát đại tiểu tiện.", ("Khám nếu đau kéo dài hoặc có triệu chứng thần kinh.", "Rà soát tư thế học tập và làm việc.", "Thử chiến lược vận động đã được chuyên gia hướng dẫn.", "Kiểm tra mục tiêu chức năng và lịch tái khám.")),
    ("Jaundice", "review", "Không thể ước tính nếu chưa xác định nguyên nhân", "Gan mật", "Xác định nguyên nhân vàng da trước khi lập điều trị", "Ghi mức vàng mắt/da, nước tiểu và phân.", "Không uống rượu; tránh tự dùng thuốc hoặc thảo dược.", "Kiểm tra sốt, đau bụng, ngứa và lịch xét nghiệm.", "Vàng mắt/da, nước tiểu sẫm, sốt, đau bụng.", "Vàng da kèm sốt, đau bụng dữ, lơ mơ hoặc chảy máu.", ("Khám và xét nghiệm xác định nguyên nhân.", "Đối chiếu kết quả với bác sĩ.", "Theo dõi triệu chứng và mức ăn uống.", "Duy trì hướng điều trị theo nguyên nhân.")),
    ("Malaria", "review", "Diễn biến và thời gian điều trị tùy loài ký sinh trùng; phải khám sớm", "Truyền nhiễm", "Chẩn đoán xét nghiệm và điều trị chuyên khoa kịp thời", "Ghi sốt, rét run, mệt và thực hiện lịch theo dõi y tế.", "Nghỉ ngơi theo chỉ dẫn, uống nước phù hợp khi tỉnh táo.", "Ghi biểu hiện trở nặng để báo ngay nhân viên y tế.", "Sốt, tri giác, nôn, khả năng uống và kết quả xét nghiệm.", "Lơ mơ, co giật, khó thở, vàng da nhiều hoặc yếu nặng cần cấp cứu.", ("Đến cơ sở y tế làm xét nghiệm ngay.", "Theo dõi đáp ứng khi đã được điều trị.", "Tái đánh giá theo lịch xét nghiệm của bác sĩ.", "Hỏi kế hoạch theo dõi và nguy cơ tái phát.")),
    ("Chicken pox", "review", "Thường khoảng 1–2 tuần; tùy tình trạng miễn dịch và biến chứng", "Nhi / Da liễu / Nội tổng quát", "Giảm gãi, chăm sóc da và phòng lây", "Ghi sốt, số mụn mới và mức ngứa.", "Giữ móng tay ngắn, vệ sinh dịu nhẹ, nghỉ ngơi.", "Theo dõi mụn nhiễm trùng và thời điểm tổn thương khô đóng vảy.", "Sốt, mụn mới, đóng vảy, biểu hiện bội nhiễm.", "Khó thở, lơ mơ, sốt trở lại hoặc da sưng đỏ đau lan rộng.", ("Khám nếu thuộc nhóm nguy cơ hoặc biểu hiện nặng.", "Chăm sóc da, hạn chế tiếp xúc người dễ tổn thương.", "Ghi tình trạng khô đóng vảy.", "Tái đánh giá nếu vẫn xuất hiện tổn thương mới.")),
    ("Typhoid", "review", "Thời gian phục hồi tùy mức nặng và đáp ứng điều trị", "Truyền nhiễm", "Theo dõi nhiễm trùng và tuân thủ điều trị bác sĩ", "Ghi nhiệt độ, đau bụng, số lần đi ngoài.", "Ăn uống phù hợp khả năng dung nạp và giữ vệ sinh.", "Báo bác sĩ khi sốt kéo dài hoặc triệu chứng mới.", "Sốt, đau bụng, tiêu hóa, nước tiểu.", "Đau bụng dữ, chướng bụng, chảy máu tiêu hóa hoặc rối loạn ý thức.", ("Khám, xét nghiệm và nhận hướng điều trị.", "Theo dõi sốt và khả năng dung nạp.", "Đánh giá có cải thiện theo kế hoạch điều trị không.", "Tái khám theo hướng dẫn để phòng biến chứng/tái phát.")),
    ("hepatitis A", "review", "Có thể hồi phục trong vài tuần đến vài tháng", "Gan mật", "Theo dõi phục hồi chức năng gan", "Ghi mệt, vàng da, buồn nôn.", "Nghỉ đủ và ăn uống theo khả năng; tránh rượu.", "Xem lịch xét nghiệm gan và dấu nặng lên.", "Mệt, vàng da, nước tiểu, buồn nôn.", "Lú lẫn, nôn kéo dài, chảy máu hoặc vàng da tăng nhanh.", ("Khám xác định viêm gan và mức độ.", "Theo dõi tình trạng ăn uống.", "Theo lịch kiểm tra chức năng gan.", "Duy trì kế hoạch hồi phục dài hơn nếu cần.")),
    ("Hepatitis B", "chronic", "Có thể cấp tính hoặc mạn tính; thời gian phụ thuộc phân loại", "Gan mật", "Xác định bệnh cấp/mạn và chỉ định theo dõi phù hợp", "Ghi mệt, vàng da và kế hoạch dùng thuốc nếu có.", "Tránh rượu, không tự thêm thuốc hay thực phẩm bổ sung.", "Rà soát lịch xét nghiệm virus, gan và lịch khám.", "Men gan/virus theo chỉ định, vàng da, mệt.", "Lú lẫn, chảy máu, bụng chướng nhanh hoặc vàng da nặng.", ("Phân loại và đánh giá gan chuyên khoa.", "Hiểu mục tiêu điều trị hoặc theo dõi.", "Duy trì lịch xét nghiệm và ghi triệu chứng.", "Tổng hợp câu hỏi cho buổi tái khám.")),
    ("Hepatitis D", "chronic", "Thường cần theo dõi chuyên khoa dài hạn", "Gan mật", "Đánh giá đồng nhiễm viêm gan B và tổn thương gan", "Ghi mệt, vàng da và lịch theo dõi chuyên khoa.", "Tránh rượu, không tự dùng thuốc bổ gan.", "Xem lịch xét nghiệm và triệu chứng cảnh báo.", "Vàng da, bụng chướng, mệt và chỉ số gan.", "Lú lẫn, chảy máu, vàng da nặng hoặc bụng chướng tăng.", ("Khám chuyên khoa xác minh viêm gan B/D.", "Thảo luận kế hoạch theo dõi virus/gan.", "Ghi bất thường và tác dụng thuốc nếu có.", "Tuân thủ chương trình theo dõi dài hạn.")),
    ("Hepatitis E", "review", "Thường vài tuần, có thể nặng ở nhóm nguy cơ", "Gan mật / Truyền nhiễm", "Theo dõi hồi phục và nguy cơ suy gan", "Ghi vàng da, mệt, buồn nôn.", "Ăn uống theo dung nạp, tránh rượu và thuốc không được chỉ định.", "Kiểm tra mức tỉnh táo và lịch xét nghiệm.", "Vàng da, sốt, nôn, dấu mất nước.", "Lú lẫn, nôn nhiều, chảy máu hoặc vàng da nhanh.", ("Khám xác minh nhiễm virus và nguy cơ.", "Theo dõi ăn uống/triệu chứng.", "Xét nghiệm lại khi bác sĩ chỉ định.", "Đánh giá phục hồi, không tự kết luận khỏi.")),
    ("Alcoholic hepatitis", "review", "Tùy mức độ tổn thương gan; nhiều trường hợp cần chăm sóc chuyên khoa", "Gan mật", "Khám đánh giá tổn thương gan và dinh dưỡng", "Ghi mệt, vàng da, chướng bụng.", "Tránh đồ uống có cồn; làm theo tư vấn dinh dưỡng.", "Kiểm tra lịch khám, xét nghiệm và biểu hiện bất thường.", "Vàng da, đau bụng, lú lẫn và sức ăn.", "Lú lẫn, sốt, chảy máu tiêu hóa hoặc bụng chướng nhanh.", ("Khám gan mật sớm, phân tầng mức độ.", "Theo dõi dinh dưỡng và triệu chứng.", "Đánh giá đáp ứng hướng chăm sóc.", "Lập kế hoạch khám dài hơn theo chuyên khoa.")),
    ("Dimorphic hemmorhoids(piles)", "review", "Có thể cải thiện trong vài ngày–tuần, nhưng dễ tái phát", "Hậu môn trực tràng", "Giảm táo bón và theo dõi chảy máu", "Ghi đau, chảy máu và tình trạng đại tiện.", "Ăn nhiều chất xơ phù hợp, uống nước; tránh rặn.", "Theo dõi tình trạng sau đại tiện và kế hoạch khám.", "Máu khi đi ngoài, đau, táo bón.", "Chảy máu nhiều, choáng hoặc đau dữ dội.", ("Xác minh nguyên nhân chảy máu nếu có.", "Điều chỉnh thói quen đại tiện.", "Đánh giá giảm đau và táo bón.", "Khám nếu ra máu kéo dài/tái phát.")),
    ("Varicose veins", "chronic", "Dễ kéo dài; kế hoạch quản lý tùy mức độ", "Mạch máu / Nội khoa", "Giảm khó chịu và theo dõi thay đổi chi dưới", "Ghi mức phù, đau hoặc nặng chân.", "Đổi tư thế, vận động phù hợp hướng dẫn chuyên khoa.", "Quan sát da quanh mắt cá và vùng tĩnh mạch nổi.", "Phù, đau chân, thay đổi màu da.", "Sưng đau một chân đột ngột, khó thở hoặc đau ngực.", ("Khám đánh giá tĩnh mạch và nguy cơ.", "Ghi thời gian đứng/ngồi và triệu chứng.", "Tập thói quen vận động thích hợp.", "Trao đổi bác sĩ nếu phù/đau kéo dài.")),
    ("Hypothyroidism", "chronic", "Theo dõi dài hạn; điều chỉnh điều trị mất nhiều tuần", "Nội tiết", "Ổn định việc theo dõi chức năng tuyến giáp", "Ghi mệt, táo bón, chịu lạnh và thuốc đã được kê.", "Sinh hoạt, ngủ nghỉ và ăn uống cân đối.", "Rà soát lịch xét nghiệm tuyến giáp theo bác sĩ.", "Mệt, chịu lạnh, táo bón, nhịp tim.", "Lơ mơ rõ, hạ thân nhiệt, khó thở hoặc triệu chứng nặng.", ("Khám và xác nhận chỉ số tuyến giáp.", "Học quy tắc theo dõi/thuốc theo đơn.", "Ghi triệu chứng để theo dõi lâu dài.", "Lên lịch xét nghiệm và tái khám tiếp theo.")),
    ("Hyperthyroidism", "chronic", "Theo dõi nhiều tuần–tháng; tùy nguyên nhân và điều trị", "Nội tiết", "Theo dõi triệu chứng và đáp ứng điều trị được kê", "Ghi hồi hộp, run, mệt và mức chịu nóng.", "Nghỉ ngơi, không tự dùng chất kích thích gây hồi hộp.", "Ghi thay đổi nhịp tim và lịch khám/xét nghiệm.", "Hồi hộp, run, sốt, thay đổi cân nặng.", "Sốt cao kèm tim đập nhanh, lú lẫn hoặc khó thở.", ("Khám kiểm tra tuyến giáp và tim mạch.", "Theo dõi dung nạp điều trị theo chỉ định.", "Ghi tần suất hồi hộp/run.", "Trao đổi lịch xét nghiệm lại với bác sĩ.")),
    ("Hypoglycemia", "review", "Cần xử trí ngay nếu đang hạ đường huyết; dự phòng tái phát dài hạn", "Nội tiết / Cấp cứu khi có rối loạn ý thức", "Đảm bảo an toàn tức thời và làm rõ nguyên nhân", "Nếu có triệu chứng hiện tại, cần được đánh giá/xử trí ngay; không chờ lịch 14 ngày.", "Ghi bữa ăn, vận động, số đo nếu có và yếu tố liên quan.", "Tổng hợp cơn tái phát để bác sĩ điều chỉnh kế hoạch.", "Run, vã mồ hôi, lú lẫn, mức đường huyết theo hướng dẫn.", "Co giật, hôn mê hoặc không thể nuốt an toàn: cấp cứu ngay, không cho ăn/uống.", ("Xử trí tình trạng hiện tại và xác minh số đo.", "Khám rà soát nguyên nhân hoặc thuốc đang dùng.", "Lập nhật ký các yếu tố gây cơn.", "Đánh giá biện pháp phòng tái phát cùng bác sĩ.")),
    ("Osteoarthristis", "chronic", "Quản lý lâu dài, thay đổi theo triệu chứng", "Cơ xương khớp / PHCN", "Duy trì khả năng vận động không làm tăng đau", "Ghi mức cứng và đau khớp sau ngủ.", "Vận động nhẹ, nghỉ xen kẽ theo hướng dẫn chuyên khoa.", "Ghi ảnh hưởng của đau lên sinh hoạt.", "Đau, sưng, cứng khớp, khả năng vận động.", "Khớp nóng đỏ kèm sốt hoặc đau dữ dội mới xuất hiện.", ("Khám nếu chưa rõ nguyên nhân đau khớp.", "Ghi chức năng và mức đau ban đầu.", "Điều chỉnh thói quen vận động an toàn.", "Xem lại mục tiêu kiểm soát triệu chứng.")),
    ("Arthritis", "chronic", "Tùy loại viêm khớp; có thể cần theo dõi lâu dài", "Cơ xương khớp", "Xác minh loại viêm khớp để có hướng điều trị đúng", "Ghi cứng khớp buổi sáng và khớp sưng.", "Vận động phù hợp khi được hướng dẫn; tránh quá sức.", "Đánh giá đau và tác động lên hoạt động.", "Đau, sưng, sốt, cứng khớp và khả năng vận động.", "Khớp sưng nóng đỏ dữ dội kèm sốt, không chịu lực được.", ("Khám xác định loại viêm khớp.", "Theo dõi sưng, cứng và đau.", "Làm theo kế hoạch chuyên khoa/PHCN.", "Đánh giá nhu cầu tái khám hoặc điều chỉnh.")),
    ("(vertigo) Paroymsal  Positional Vertigo", "review", "Cơn chóng mặt có thể giảm sau điều trị phù hợp; dễ tái phát", "Tai Mũi Họng / Thần kinh", "Phòng ngã và xác minh nguyên nhân chóng mặt", "Ghi cơn chóng mặt khi đổi tư thế.", "Di chuyển chậm và tránh hoạt động có nguy cơ ngã.", "Ghi buồn nôn, đau đầu, nghe kém để báo bác sĩ.", "Thời gian cơn, tư thế khởi phát, thăng bằng.", "Nói khó, yếu một bên, đau đầu dữ dội, không đi vững đột ngột.", ("Khám xác định nguyên nhân chóng mặt.", "Theo dõi tư thế gây cơn, tránh té ngã.", "Trao đổi chuyên gia về phương án phù hợp.", "Đánh giá cải thiện và nguy cơ tái phát.")),
    ("Psoriasis", "chronic", "Bệnh da mạn tính, thường tái phát", "Da liễu", "Theo dõi bùng phát và chăm sóc hàng rào da", "Quan sát vùng đỏ, vảy và ngứa.", "Dưỡng ẩm và hạn chế cào gãi, dùng sản phẩm phù hợp.", "Ghi ngứa, nứt da, đau khớp và tác nhân gây bùng phát.", "Vùng tổn thương, nứt da, ngứa, đau khớp.", "Đỏ da lan rộng, sốt, mủ hoặc đau khớp nhiều.", ("Khám xác nhận loại bệnh và mức độ.", "Tạo thói quen chăm sóc da.", "Theo dõi vùng tổn thương và tác nhân.", "Trao đổi bác sĩ về kiểm soát lâu dài.")),
    ("Impetigo", "review", "Thường cải thiện sau điều trị thích hợp trong 1–2 tuần", "Da liễu / Nhi", "Giữ vệ sinh tổn thương và hạn chế lây", "Ghi vùng đóng vảy/mủ và sốt.", "Giữ sạch da nhẹ nhàng, không cào gãi, không dùng chung khăn.", "Quan sát vùng đỏ lan rộng và tuân thủ hướng dẫn chuyên khoa.", "Vùng da tổn thương, đau, rỉ dịch, sốt.", "Sốt, đỏ lan nhanh, đau nhiều hoặc tổn thương gần mắt.", ("Khám để xác nhận và nhận hướng điều trị.", "Theo dõi mức lan rộng và lây nhiễm.", "Kiểm tra khô vảy, giảm rỉ dịch.", "Tái khám nếu chưa đỡ hoặc tái phát.")),
]


def _make_additional(row):
    (key, kind, horizon, clinician, goal, m, a, e, watch, escalation, four) = row
    # Mỗi chặng có câu mục tiêu và hành động được viết riêng theo bệnh.
    steps = (
        ("Bắt đầu", "Thiết lập điểm theo dõi ban đầu cho bệnh này.", four[0]),
        ("Giai đoạn theo dõi sớm", "So sánh thay đổi triệu chứng và đáp ứng hướng xử trí.", four[1]),
        ("Đánh giá giữa kỳ", "Nhận diện cải thiện, trở nặng hay vướng mắc.", four[2]),
        ("Tổng kết 14 ngày", "Tập hợp dữ liệu để quyết định bước tiếp theo cùng nhân viên y tế.", four[3]),
    )
    scope = ("14 ngày đầu chỉ là giai đoạn tổ chức theo dõi và tái đánh giá; KHÔNG phải thời hạn điều trị." if kind == "chronic" else
             "Lịch 14 ngày là mốc theo dõi minh họa; không có lời hứa khỏi bệnh vào ngày 14.")
    return key, plan(kind, horizon, scope, clinician, goal, (m, a, e), watch, escalation, steps)

for _row in _ADDITIONAL:
    _key, _plan = _make_additional(_row)
    PLANS[_key] = _plan

# Khi triệu chứng kích hoạt luật cấp cứu, không dùng lịch tự chăm sóc của bất kỳ
# bệnh dự đoán nào (AI có thể xếp sai bệnh). Chuyển sang khung theo dõi ở cơ sở y tế.
URGENT_ASSESSMENT = plan(
    "urgent", "Không dự đoán được: phụ thuộc đánh giá và điều trị tại bệnh viện",
    "14 ngày chỉ là minh họa các giai đoạn sau khi được đánh giá, không được dùng để chờ xem tại nhà.",
    "Cấp cứu / Chuyên khoa theo đánh giá", "Được bác sĩ đánh giá dấu hiệu nguy hiểm trước; theo dõi và phục hồi theo chỉ định", (
        "Nếu đang ở cơ sở y tế, hỏi bác sĩ về tình trạng hiện tại và mục tiêu trong ngày.",
        "Chỉ làm theo hướng dẫn của nhân viên y tế về nghỉ ngơi, ăn uống và vận động.",
        "Báo ngay cho nhân viên y tế nếu có thay đổi ý thức, đau ngực, khó thở hoặc yếu liệt."),
    "Dấu hiệu đang xảy ra, thời điểm khởi phát và thay đổi theo giờ.",
    "Khó thở, đau ngực, yếu nửa người, nói khó hoặc thay đổi ý thức: gọi 115 tại Việt Nam ngay.", (
        ("Đánh giá cấp cứu", "Xử trí ban đầu không được trì hoãn.", "Nhân viên y tế xác định nguyên nhân và mức độ; không tự theo lịch tại nhà."),
        ("Theo dõi chuyên sâu", "Ghi nhận kết quả đánh giá và đáp ứng điều trị.", "Trao đổi với ê-kíp về các dấu hiệu cần theo dõi và biện pháp an toàn."),
        ("Sau ổn định nếu được bác sĩ cho phép", "Chuẩn bị chăm sóc và phục hồi phù hợp.", "Nhận hướng dẫn cụ thể về vận động, dinh dưỡng và tái khám."),
        ("Theo dõi tiếp", "Làm rõ lịch trình chuyên khoa dài hơn.", "Chỉ thực hiện các hoạt động đã được bác sĩ cho phép; báo triệu chứng tái phát.")))


# Tránh sót bệnh nếu dữ liệu được thay đổi (gợi ý an toàn, không lập phác đồ giả).
DEFAULT = plan("review", "Chưa có mốc thời gian đáng tin cậy", "Kế hoạch 14 ngày chỉ là nhật ký triệu chứng.",
    "Bác sĩ phù hợp triệu chứng", "Ghi nhận triệu chứng và làm rõ chẩn đoán", (
        "Ghi triệu chứng và thời điểm xuất hiện.", "Nghỉ, ăn uống phù hợp sức khỏe; tránh tự dùng thuốc mới.",
        "Ghi diễn biến và chuẩn bị câu hỏi cho bác sĩ."),
    "Tình trạng chung và triệu chứng thay đổi.", "Có triệu chứng nặng hoặc đột ngột cần được đánh giá y tế ngay.", (
        ("Bắt đầu", "Tạo nhật ký.", "Ghi triệu chứng và hẹn khám phù hợp."),
        ("Theo dõi sớm", "Kiểm tra tình trạng.", "Ghi biểu hiện mới."),
        ("Theo dõi giữa kỳ", "So sánh triệu chứng.", "Trao đổi bác sĩ nếu không cải thiện."),
        ("Tổng kết", "Rà soát kế hoạch.", "Cập nhật hướng dẫn từ cơ sở y tế.")))


DAY_TITLES = [
    "Thiết lập mốc ban đầu", "Ghi nhận thay đổi sớm", "Đối chiếu với ngày trước", "Kiểm tra dấu hiệu mới",
    "Đánh giá mức sinh hoạt", "Tổng hợp triệu chứng 1 tuần", "Rà soát hướng dẫn đã nhận", "Theo dõi độ ổn định",
    "Kiểm tra việc tuân thủ", "Đối chiếu tác nhân liên quan", "Rà soát câu hỏi tái khám", "Đánh giá mức cải thiện",
    "Tổng hợp nhật ký", "Lập bước theo dõi tiếp theo",
]


# Mỗi ngày có một nhiệm vụ ghi nhận KHÁC NHAU (ngoài công việc theo giai đoạn).
# Tùy tình trạng bệnh: tình huống khẩn cấp chỉ hướng tới trao đổi với ê-kíp y tế.
DAY_CHECKPOINTS = [
    "Ghi mốc khởi phát và mức độ hiện tại; lưu các câu hỏi muốn hỏi bác sĩ.",
    "So sánh các dấu hiệu cần theo dõi với ngày đầu, ghi mọi thay đổi.",
    "Kiểm tra xem dấu hiệu nào giảm và dấu hiệu nào mới xuất hiện; báo bất thường.",
    "Ghi lại mức độ ảnh hưởng tới ăn uống, giấc ngủ và sinh hoạt.",
    "Kiểm tra lại hướng dẫn đã nhận từ nhân viên y tế; ghi điểm còn chưa hiểu.",
    "Lưu các yếu tố sinh hoạt hoặc môi trường đi kèm khi triệu chứng thay đổi.",
    "Tổng kết tuần 1: ghi 3 thay đổi quan trọng nhất và câu hỏi tái đánh giá.",
    "So sánh tình trạng hiện tại với số liệu ngày 1 và ngày 7.",
    "Ghi các biểu hiện không mong muốn nếu có liên quan hướng xử trí được kê.",
    "Kiểm tra lịch hẹn khám, xét nghiệm hoặc các mốc nhân viên y tế đã đặt.",
    "Tạo danh sách các triệu chứng còn xuất hiện và thay đổi mức độ.",
    "Đánh giá các hoạt động có thể thực hiện an toàn theo lời khuyên chuyên môn.",
    "Chuẩn bị bản tóm tắt nhật ký để thảo luận với người có chuyên môn.",
    "Tổng hợp 14 ngày; thống nhất bước theo dõi tiếp theo thay vì tự kết thúc điều trị.",
]
URGENT_CHECKPOINTS = [
    "Cung cấp thời điểm khởi phát, triệu chứng và thông tin liên quan cho ê-kíp cấp cứu.",
    "Hỏi ê-kíp về các thay đổi cần thông báo ngay và cách giao tiếp an toàn.",
    "Ghi lại các kết quả khám đã được bác sĩ giải thích.",
    "Hỏi về những hoạt động hoặc đồ ăn, thức uống được phép theo tình trạng hiện tại.",
    "Trao đổi với người điều trị về các bước theo dõi tiếp theo.",
    "Báo bất kỳ thay đổi nào về ý thức, nhịp thở, đau hoặc vận động.",
    "Tổng hợp tuần đầu theo đúng thông tin bác sĩ đã cung cấp.",
    "Hỏi liệu đã đủ điều kiện chuyển sang giai đoạn phục hồi hay chưa.",
    "Ghi các hướng dẫn về hỗ trợ và phòng tránh biến chứng nếu đã ổn định.",
    "Nhắc lại các dấu hiệu tái phát cần liên hệ nhân viên y tế ngay.",
    "Kiểm tra kế hoạch xuất viện nếu đã được bác sĩ cho phép.",
    "Hỏi về sự hỗ trợ cần thiết trong sinh hoạt và vận động sau viện.",
    "Chuẩn bị câu hỏi về tái khám và phục hồi có giám sát.",
    "Xác nhận lịch trình tiếp theo với đội ngũ điều trị; không tự dừng thuốc.",
]


def get_plan(disease: str) -> Plan:
    return PLANS.get(str(disease).strip(), DEFAULT)


def day_details(p: Plan, day: int) -> dict:
    if not 1 <= day <= 14:
        raise ValueError("Chỉ minh họa lịch ngày 1–14")
    stage = next(x for x in p.phases if day <= x.end)
    return {
        "day": day,
        "label": DAY_TITLES[day - 1],
        "stage": stage.title,
        "purpose": stage.purpose,
        "focus": stage.action,
        "checkpoint": (URGENT_CHECKPOINTS if p.kind == "urgent" else DAY_CHECKPOINTS)[day - 1],
        "morning": p.morning,
        "afternoon": p.afternoon,
        "evening": p.evening,
        "watch": p.watch,
    }


def export_text(disease_vi: str, p: Plan, symptoms_vi: list[str], warnings: list[str]) -> str:
    lines = [
        "SMART MEDICAL ASSISTANT | LỊCH CHĂM SÓC THAM KHẢO",
        "KHÔNG PHẢI PHÁC ĐỒ ĐIỀU TRỊ / KHÔNG CÓ GIÁ TRỊ KÊ ĐƠN",
        f"Khả năng AI xếp hạng số 1 (chưa xác nhận): {disease_vi}",
        f"Triệu chứng khai báo: {', '.join(symptoms_vi)}",
        f"Mốc thường gặp: {p.horizon}",
        f"Phạm vi: {p.scope}",
        f"Chuyên khoa liên hệ: {p.clinician}",
        f"Mục tiêu: {p.goal}",
        "", "CẢNH BÁO AN TOÀN:", p.escalation,
        *warnings,
        "", "NHẬT KÝ 14 NGÀY - MẪU THAM KHẢO:",
    ]
    for day in range(1, 15):
        d = day_details(p, day)
        lines += [f"NGÀY {day}: {d['label']}", f"  Chặng: {d['stage']}", f"  Mục tiêu: {d['purpose']}",
                  f"  Việc chính: {d['focus']}", f"  Nhiệm vụ riêng: {d['checkpoint']}", f"  Sáng: {d['morning']}", f"  Chiều: {d['afternoon']}",
                  f"  Tối: {d['evening']}", f"  Cần theo dõi: {d['watch']}", ""]
    lines += ["Lưu ý: Không tự kê thuốc, thay thuốc hoặc dừng thuốc theo lịch minh họa.",
              "Mọi lịch xét nghiệm và thời gian điều trị phải được bác sĩ cá nhân hóa."]
    return "\n".join(lines)
