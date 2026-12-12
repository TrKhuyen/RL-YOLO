"""Test API (TestClient). Ứng với các nhóm TC trong KICH_BAN_TEST.md. Test dùng model thật khi có file."""
import io
import json
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import config
from ai import model_registry
from api.main import app

TD = config.WEB_DIR / "test_data"
BASELINE = json.loads((Path(__file__).parent / "baseline" / "samples.json").read_text())
needs_model = pytest.mark.skipif(model_registry.weight_file() is None, reason="chưa có file model")


@pytest.fixture
def client():
    return TestClient(app)          # không dùng `with`: bỏ qua lifespan, fresh_db đã dựng DB


def login(c, user="demo", pw="demo1234"):
    r = c.post("/api/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return r.json()


def png(size=(80, 60)):
    b = io.BytesIO()
    Image.new("RGB", size, (20, 140, 40)).save(b, "PNG")
    return b.getvalue()


# ---------------- auth (TC đăng ký / đăng nhập) ----------------
def test_me_null_for_guest_and_protected_routes_401(client):
    assert client.get("/api/auth/me").json() is None
    for url in ("/api/sessions", "/api/gardens"):
        assert client.get(url).status_code == 401
    assert client.get("/api/admin/users").status_code == 401


def test_login_cookie_persists_like_refresh(client):
    login(client)
    assert client.get("/api/auth/me").json()["username"] == "demo"
    fresh = TestClient(app, cookies=client.cookies)            # "F5": trình duyệt mới gửi lại cookie
    assert fresh.get("/api/auth/me").json()["username"] == "demo"
    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").json() is None


def test_wrong_password_and_lockout(client):
    for _ in range(4):
        assert client.post("/api/auth/login", json={"username": "demo", "password": "x"}).status_code == 401
    r = client.post("/api/auth/login", json={"username": "demo", "password": "x"})
    assert "Sai quá 5" in r.json()["detail"]


def test_register_via_api(client):
    body = {"username": "moi_dung", "email": "m@x.vn", "full_name": "Người mới", "password": "matkhau123", "password2": "matkhau123"}
    assert client.post("/api/auth/register", json=body).status_code == 201
    assert client.post("/api/auth/register", json=body).status_code == 400


def test_change_password(client):
    body = {"old_password": "demo1234", "new_password": "matkhaumoi1", "new_password2": "matkhaumoi1"}
    assert client.put("/api/auth/password", json=body).status_code == 401        # chưa đăng nhập
    login(client)
    assert client.put("/api/auth/password", json={**body, "old_password": "sai"}).status_code == 400
    assert client.put("/api/auth/password", json={**body, "new_password2": "khac1234"}).status_code == 400
    assert client.put("/api/auth/password", json=body).status_code == 200
    client.post("/api/auth/logout")
    assert client.post("/api/auth/login", json={"username": "demo", "password": "demo1234"}).status_code == 401
    login(client, pw="matkhaumoi1")


def test_admin_only_routes(client):
    login(client)
    assert client.get("/api/admin/users").status_code == 403
    client.post("/api/auth/logout")
    login(client, "admin", "admin123")
    assert len(client.get("/api/admin/users").json()) == 2
    assert client.patch("/api/admin/users/1", json={"is_active": False}).status_code == 400   # tự khóa mình
    demo = next(u for u in client.get("/api/admin/users").json() if u["username"] == "demo")
    assert client.patch(f"/api/admin/users/{demo['id']}", json={"is_active": False}).status_code == 200
    assert client.post(f"/api/admin/users/{demo['id']}/password", json={"password": "x"}).status_code == 400
    assert client.get(f"/api/admin/users/{demo['id']}").json()["user"]["username"] == "demo"
    assert client.get("/api/admin/overview").json()["n_users"] == 1
    assert client.delete(f"/api/admin/users/{demo['id']}").status_code == 200


def test_admin_edit_class_visible_in_public_list(client):
    login(client, "admin", "admin123")
    r = client.put("/api/admin/classes/0", json={"name_vi": "Tên X", "plant": "Táo", "treatment": "Phun thuốc"})
    assert r.status_code == 200
    c0 = client.get("/api/classes").json()[0]
    assert (c0["name_vi"], c0["treatment"]) == ("Tên X", "Phun thuốc")


# ---------------- thông tin công khai ----------------
def test_public_info_and_static(client):
    m = client.get("/api/meta").json()
    assert len(m["class_names"]) == 28 and m["max_batch"] == 100
    assert len(client.get("/api/classes").json()) == 28
    assert client.get("/static/classes/00.jpg").status_code == 200
    res = client.get("/api/results").json()
    assert res["figures"] and client.get(res["figures"][0]["url"]).status_code == 200
    assert len(client.get("/api/samples").json()) == 8


# ---------------- nhận diện ----------------
@needs_model
@pytest.mark.parametrize("name", sorted(BASELINE))
def test_detect_samples_match_streamlit_baseline(client, name):
    r = client.post("/api/detect", data={"sample": name}).json()
    b = BASELINE[name]
    assert len(r["boxes"]) == b["n"]
    m = r["metrics"]
    assert (m["tp"], m["fp"], m["fn"]) == (b["tp"], b["fp"], b["fn"])
    got = sorted([x["cls"], x["conf"]] for x in r["boxes"])
    assert got == sorted([x[0], x[1]] for x in b["boxes"])
    assert r["session_id"] is None                                 # BR5: khách không lưu


@needs_model
def test_detect_saves_for_user_and_isolates_owner(client):
    login(client)
    r = client.post("/api/detect", data={"sample": "tao_ghe.jpg"}).json()
    sid = r["session_id"]
    assert sid and client.get(f"/api/sessions/{sid}/image").status_code == 200
    d = client.get(f"/api/sessions/{sid}").json()
    assert d["metrics"]["tp"] == r["metrics"]["tp"] and len(d["boxes"]) == len(r["boxes"])
    other = TestClient(app)
    other.post("/api/auth/register", json={"username": "nguoi_la", "email": "l@x.vn", "full_name": "Người lạ",
                                           "password": "matkhau123", "password2": "matkhau123"})
    login(other, "nguoi_la", "matkhau123")
    assert other.get(f"/api/sessions/{sid}").status_code == 404    # BR12
    assert other.get(f"/api/sessions/{sid}/image").status_code == 404
    assert other.delete(f"/api/sessions/{sid}").status_code == 404
    assert client.delete(f"/api/sessions/{sid}").status_code == 204


@needs_model
@pytest.mark.parametrize("label,msg", [("nhan_thieu_cot.txt", "5 giá trị"), ("nhan_lop_ngoai_pham_vi.txt", "ngoài khoảng"),
                                       ("nhan_toa_do_ngoai_0_1.txt", "[0, 1]")])
def test_bad_label_still_returns_predictions(client, label, msg):
    r = client.post("/api/detect", files={"image": ("a.jpg", (TD / "anh_khong_nhan.jpg").read_bytes()),
                                          "label": ("l.txt", (TD / label).read_bytes())}).json()
    assert msg in r["label_error"] and r["metrics"] is None and r["boxes"]


@needs_model
def test_correct_label_and_empty_label(client):
    img = (TD / "anh_khong_nhan.jpg").read_bytes()
    ok = client.post("/api/detect", files={"image": ("a.jpg", img),
                                           "label": ("l.txt", (TD / "nhan_dung_tao_ghe.txt").read_bytes())}).json()
    assert ok["metrics"] is not None and ok["label_error"] is None
    empty = client.post("/api/detect", files={"image": ("a.jpg", img),
                                              "label": ("l.txt", (TD / "nhan_rong.txt").read_bytes())}).json()
    assert empty["metrics"]["tp"] == 0 and empty["metrics"]["fn"] == 0   # nhãn rỗng: mọi hộp là báo nhầm


def test_bad_images_rejected(client, monkeypatch):
    monkeypatch.setattr(model_registry, "weight_file", lambda: Path("x"))      # chỉ kiểm bước đọc ảnh
    cases = [("anh_hong.jpg", "Không đọc được"), ("anh_qua_rong_5000px.png", "4.096")]
    for fn, msg in cases:
        r = client.post("/api/detect", files={"image": (fn, (TD / fn).read_bytes())})
        assert r.status_code == 400 and msg in r.json()["detail"]
    r = client.post("/api/detect", files={"image": ("a.gif", b"GIF89a")})
    assert "JPG hoặc PNG" in r.json()["detail"]
    assert client.post("/api/detect", data={"sample": "../config.py"}).status_code == 404
    assert client.post("/api/detect").status_code == 400
    assert client.post("/api/detect", data={"sample": "tao_ghe.jpg", "conf": 0.99}).status_code == 400


# ---------------- phản hồi, vườn, lô ----------------
@needs_model
def test_feedback_flow_and_export(client):
    login(client)
    sid = client.post("/api/detect", data={"sample": "tao_ghe.jpg"}).json()["session_id"]
    d = client.get(f"/api/sessions/{sid}").json()
    for b in d["boxes"]:
        assert client.put(f"/api/sessions/{sid}/boxes/{b['id']}/feedback", json={"verdict": "correct"}).status_code == 204
    assert client.post(f"/api/sessions/{sid}/missed", json={"x1": 1, "y1": 1, "x2": 3, "y2": 50, "class_id": 2}).status_code == 400
    m = client.post(f"/api/sessions/{sid}/missed", json={"x1": 5, "y1": 5, "x2": 90, "y2": 90, "class_id": 2})
    fid = m.json()["missed"][0]["id"]
    assert len(client.get("/api/sessions").json()["items"]) == 1
    assert client.get("/api/sessions").json()["items"][0]["feedback_count"] == len(d["boxes"]) + 1
    assert client.delete(f"/api/feedback/{fid}").status_code == 204
    client.post("/api/auth/logout")
    login(client, "admin", "admin123")
    s = client.get("/api/admin/feedback/summary").json()
    assert s["n_complete"] == 1 and s["export_images"] == 1
    z = client.get("/api/admin/feedback/export.zip")
    assert "data.yaml" in zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert client.get("/api/admin/feedback/export.jsonl").text.strip()


def test_gardens_crud_timeline(client):
    login(client)
    gid = client.post("/api/gardens", json={"name": "Vườn A"}).json()["id"]
    assert client.get("/api/gardens").json()[0]["plants"] == []
    assert client.post("/api/gardens", json={"name": "vườn a"}).status_code == 400
    assert client.put(f"/api/gardens/{gid}", json={"name": "Vườn A2"}).status_code == 200
    t = client.get(f"/api/gardens/{gid}/timeline").json()
    assert t["points"] == [] and t["alert"] is None
    assert client.get("/api/gardens").json()[0]["name"] == "Vườn A2"
    other = TestClient(app)
    login(other, "admin", "admin123")
    assert other.get(f"/api/gardens/{gid}/timeline").status_code == 403
    assert client.delete(f"/api/gardens/{gid}").status_code == 204


@needs_model
def test_batch_job_zip_progress_csv_and_save(client):
    login(client)
    gid = client.post("/api/gardens", json={"name": "Vườn B"}).json()["id"]
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.jpg", (config.SAMPLE_DIR / "tao_ghe.jpg").read_bytes())
        zf.writestr("b.jpg", (config.SAMPLE_DIR / "ca_chua_kham.jpg").read_bytes())
    r = client.post("/api/batches", files=[("files", ("x.zip", z.getvalue())), ("files", ("bad.txt", b"hi"))],
                    data={"garden_id": gid, "name": "Đợt 1"})
    assert r.status_code == 202
    jid = r.json()["job_id"]
    for _ in range(120):
        st = client.get(f"/api/batches/jobs/{jid}").json()
        if st["status"] != "running":
            break
        time.sleep(1)
    assert st["status"] == "done", st
    assert st["summary"]["n_images"] == 2 and len(st["items"]) == 2 and st["saved_batch_id"]
    assert any("bad.txt" in n for n in st["notes"])
    assert client.get(f"/api/batches/jobs/{jid}/items/0/image").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/batches/jobs/{jid}/csv").content.startswith(b"\xef\xbb\xbf")
    t = client.get(f"/api/gardens/{gid}/timeline").json()
    assert len(t["points"]) == 1 and t["points"][0]["n_images"] == 2
    assert t["points"][0]["batch_id"] == st["saved_batch_id"] and t["points"][0]["session_id"] is None
    # lưới ảnh của vườn: lọc theo vườn và theo đợt, lấy nhiều hơn 10 dòng một trang
    g = client.get(f"/api/sessions?garden_id={gid}&size=60").json()
    assert g["total"] == 2 and g["page_size"] == 60 and all(i["batch_id"] == st["saved_batch_id"] for i in g["items"])
    assert client.get(f"/api/sessions?batch_id={st['saved_batch_id']}").json()["total"] == 2
    assert client.get("/api/sessions?batch_id=999999").json()["total"] == 0
    assert client.get("/api/batches/jobs/khong_co").status_code == 404


def test_batch_rejects_when_no_valid_image(client, monkeypatch):
    monkeypatch.setattr(model_registry, "weight_file", lambda: Path("x"))
    r = client.post("/api/batches", files=[("files", ("a.txt", b"x"))])
    assert r.status_code == 400
