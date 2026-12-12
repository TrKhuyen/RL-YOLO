import katex from 'katex'
import 'katex/dist/katex.min.css'
import { PageHead } from '../components/bits'

const K = ({ t, block }: { t: string; block?: boolean }) => (
  <span style={block ? { display: 'block', textAlign: 'center', fontSize: 22, margin: '16px 0', overflowX: 'auto' } : undefined}
    dangerouslySetInnerHTML={{ __html: katex.renderToString(t, { displayMode: !!block, throwOnError: false }) }} />
)

const Node = ({ title, sub, tone }: { title: string; sub?: string; tone?: 'main' | 'dash' }) => (
  <div className="card" style={{ padding: 16, borderStyle: tone === 'dash' ? 'dashed' : 'solid', borderColor: tone === 'main' ? 'var(--p-accent)' : undefined, display: 'grid', gap: 4 }}>
    <b>{title}</b>{sub && <span className="muted" style={{ fontSize: 14 }}>{sub}</span>}
  </div>
)

/** UC07 Phương pháp (trang tĩnh). */
export default function Method() {
  return (
    <div className="page wrap">
      <PageHead title="Phương pháp" lead="Model cuối = chọn cách train bằng TPE, rồi fine-tune nhánh phân lớp bằng DPO." />

      <section aria-label="Sơ đồ" className="grid" style={{ gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', alignItems: 'stretch', marginBottom: 64 }}>
        <div style={{ display: 'grid', gap: 16, alignContent: 'start' }}>
          <Node title="yolov8n.pt" sub="Trọng số tiền huấn luyện" />
          <Node title="S0 · KB1 train thường" sub="37,82 (mốc so sánh)" tone="dash" />
        </div>
        <div style={{ display: 'grid', gap: 16, alignContent: 'start' }}>
          <Node title="KB3 · TPE, 8 lần train" sub="Mỗi lần train lại từ yolov8n.pt" />
          <Node title="Trial 0" sub="Cấu hình của S0, train lại: 36,07" />
          <Node title="Trial 2 tốt nhất" sub="38,51" tone="main" />
        </div>
        <div style={{ display: 'grid', gap: 16, alignContent: 'start' }}>
          <Node title="KB2 · DPO" sub="Dạy giữ / bỏ hộp → Hybrid 38,71" tone="main" />
        </div>
        <div style={{ display: 'grid', gap: 16, alignContent: 'start' }}>
          <Node title="Web" sub="Chỉ chạy model này" />
        </div>
      </section>

      <div className="grid grid--3">
        <div className="card"><h2 style={{ fontSize: 22, marginBottom: 12 }}>KB3 · TPE</h2><p>Chọn learning rate và weight decay. Mỗi lần thử là một lần train đầy đủ; TPE dùng điểm các lần trước để đề xuất cấu hình tiếp theo.</p><p className="muted" style={{ marginTop: 12, fontSize: 14 }}>Trial 2: lr0 ×0,5, weight decay ×1,8 → 38,51.</p></div>
        <div className="card"><h2 style={{ fontSize: 22, marginBottom: 12 }}>KB2 · DPO</h2><p>Đầu vào là model tốt nhất của TPE. Từ lỗi của model này trên ảnh train, tạo cặp “giữ / bỏ một hộp”, chấm bằng nhãn thật, rồi chỉnh nhẹ nhánh phân lớp. Tọa độ hộp không đổi.</p><p className="muted" style={{ marginTop: 12, fontSize: 14 }}>Báo nhầm giảm 87 hộp so với TPE, mAP +0,20.</p></div>
        <div className="card"><h2 style={{ fontSize: 22, marginBottom: 12 }}>KB1 · Reward-guided</h2><p>Hướng khác đã thử: fine-tune với loss phụ dựa trên phần thưởng (precision, recall, IoU) và ràng buộc giữ gần trọng số gốc. Không nằm trong model cuối.</p><p className="muted" style={{ marginTop: 12, fontSize: 14 }}>Tăng nhẹ ở cả 7 kiến trúc trên test.</p></div>
      </div>

      <h2 className="section-title">Công thức loss DPO trong KB2, đọc thế nào</h2>
      <p className="measure" style={{ marginBottom: 16 }}>Mỗi bài tập là một hộp X mà model TPE đã báo trên một ảnh train. Nhãn thật cho biết nên <b>giữ</b> X hay <b>bỏ</b> X: giữ khi X đang tìm đúng lá hoặc cứu được lá bị sót; bỏ khi X nằm trên nền hoặc trùng với hộp đúng khác. Model chỉ học từ việc so sánh hai phương án đó, không học vẽ lại hộp.</p>
      <div className="card"><K block t="\mathcal{L}_{DPO} = \log\left(1 + e^{-\beta\, s\,(z - z_{ref})}\right)" /></div>

      <div className="split" style={{ marginTop: 24, gridTemplateColumns: '1fr 1.2fr' }}>
        <table className="ktable"><thead><tr><th>Ký hiệu</th><th>Ý nghĩa</th></tr></thead><tbody>
          <tr><td><K t="z" /></td><td>Điểm thô (logit) model <b>đang học</b> cho hộp X, đúng lớp. Điểm tin cậy = sigmoid(<K t="z" />)</td></tr>
          <tr><td><K t="z_{ref}" /></td><td>Điểm của model TPE ban đầu, đóng băng, không đổi lúc học</td></tr>
          <tr><td><K t="s" /></td><td><K t="+1" /> nếu nên giữ, <K t="-1" /> nếu nên bỏ</td></tr>
          <tr><td><K t="\beta" /></td><td><K t="0{,}1" />: độ dốc, nhỏ nên mỗi bước chỉ nắn nhẹ</td></tr></tbody></table>
        <div style={{ display: 'grid', gap: 8 }}>
          <b>Đọc từng phần</b>
          <ul style={{ margin: 0, paddingLeft: 20, display: 'grid', gap: 8 }}>
            <li><K t="z - z_{ref}" />: model đã đổi điểm hộp X bao nhiêu so với lúc đầu.</li>
            <li>Nhân với <K t="s" />: đổi <b>đúng hướng</b> (nên giữ mà tăng, nên bỏ mà giảm) thì ra số dương.</li>
            <li><K t="\log(1 + e^{-x})" /> nhỏ khi <K t="x" /> dương, lớn khi <K t="x" /> âm, nên loss giảm khi model đổi đúng hướng.</li>
            <li>Lúc bắt đầu <K t="z = z_{ref}" /> nên loss = <K t="\log 2 \approx 0{,}693" /> cho mọi cặp.</li>
            <li>Đi đúng hướng càng xa thì loss càng ít giảm thêm: lực kéo tự yếu dần, model không bị đẩy quá tay.</li>
          </ul>
        </div>
      </div>

      <p style={{ margin: '32px 0 12px' }}><b>Ví dụ</b> <span className="muted">(số tự đặt để thấy hướng thay đổi, ngưỡng báo 0,25)</span></p>
      <div style={{ overflowX: 'auto' }}>
        <table className="ktable"><thead><tr><th>Hộp</th><th><K t="s" /></th><th>Trước</th><th>Sau</th><th><K t="\mathcal{L}_{DPO}" /></th><th>Trên ảnh</th></tr></thead><tbody>
          <tr><td>X nằm trên nền, nên bỏ</td><td>−1</td><td>−1,0 → 0,27</td><td>−1,3 → 0,21</td><td>0,693 → 0,678</td><td>Hết báo nhầm: FP −1</td></tr>
          <tr><td>Y là lá điểm thấp, nên giữ</td><td>+1</td><td>−1,6 → 0,17</td><td>−1,0 → 0,27</td><td>0,693 → 0,664</td><td>Hết bỏ sót: TP +1</td></tr>
          <tr><td>(Nếu học sai) X tăng lên</td><td>−1</td><td>−1,0 → 0,27</td><td>−0,7 → 0,33</td><td>0,693 → 0,708</td><td>Loss tăng, bị phạt</td></tr></tbody></table>
      </div>

      <p style={{ margin: '32px 0 12px' }}><b>Trộn với loss thường của YOLO</b></p>
      <div className="card"><K block t="\mathcal{L} = \mathcal{L}_{native} + 0{,}03\,\mathcal{L}_{DPO}" /></div>
      <ul className="measure" style={{ marginTop: 16, paddingLeft: 20, display: 'grid', gap: 8 }}>
        <li><K t="\mathcal{L}_{native}" /> là loss train YOLO bình thường (hộp, lớp, DFL) trên 4 ảnh mỗi bước: 2 ảnh train ngẫu nhiên + 2 ảnh có cặp. Nó giữ cho model không quên cách phát hiện đã học.</li>
        <li>Hệ số <K t="0{,}03" /> làm DPO chỉ là tín hiệu nhỏ, đúng chỗ: ở bước đầu lực kéo của DPO chỉ bằng khoảng 2,2% loss thường.</li>
        <li>Chỉ nhánh phân lớp (cv3, khoảng 12% tham số) được cập nhật; backbone, neck và nhánh tọa độ đóng băng. Vì vậy DPO đổi điểm và lớp của hộp, không đổi vị trí hộp.</li>
        <li>AdamW, learning rate <K t="10^{-6}" />, chạy tối đa 15.000 bước và chấm mAP định kỳ; checkpoint ở bước 500 cao nhất (38,71) nên được chọn làm model cuối.</li>
      </ul>
      <p className="muted" style={{ marginTop: 24, fontSize: 14 }}>Nguồn: Report_Hybrid_KB3_TPE_KB2_DPO_20261109 (mục 10.3, 12.3, 13) · KB2_HYBRID_SELECTED_EXPLANATION_20261108.</p>
    </div>
  )
}
