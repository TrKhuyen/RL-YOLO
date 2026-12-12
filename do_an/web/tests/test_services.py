"""Test hồi quy cho auth, admin, gardens, history, feedback, batch (BR5-BR13)."""
import io
import zipfile
from datetime import datetime, timedelta

import pytest
from PIL import Image

import config
from ai.types import Box
from conftest import run_with
from db.models import Batch, DetectionSession
from db.session import get_db
from services import admin, auth, batch, diseases, feedback, gardens, history


# ---------------- auth ----------------
def test_register_validation():
    with pytest.raises(auth.AuthError, match="Tên đăng nhập"):
        auth.register("ab", "a@b.vn", "Người thử", "matkhau123", "matkhau123")
    with pytest.raises(auth.AuthError, match="Email"):
        auth.register("abcd", "bad", "Người thử", "matkhau123", "matkhau123")
    with pytest.raises(auth.AuthError, match="họ tên"):
        auth.register("abcd", "a@b.vn", "   ", "matkhau123", "matkhau123")
    with pytest.raises(auth.AuthError, match="8 ký tự"):
        auth.register("abcd", "a@b.vn", "Người thử", "short", "short")
    with pytest.raises(auth.AuthError, match="không khớp"):
        auth.register("abcd", "a@b.vn", "Người thử", "matkhau123", "matkhau124")


def test_register_duplicate_and_login():
    auth.register("abcd", "a@b.vn", "Người thử", "matkhau123", "matkhau123")
    with pytest.raises(auth.AuthError, match="đã được sử dụng"):
        auth.register("abcd", "c@d.vn", "Người thử", "matkhau123", "matkhau123")
    assert auth.authenticate("abcd", "matkhau123")["username"] == "abcd"


def test_lockout_after_5_fails_is_per_account():
    for _ in range(4):
        with pytest.raises(auth.AuthError, match="Sai tên"):
            auth.authenticate("demo", "sai")
    with pytest.raises(auth.AuthError, match="Sai quá 5"):
        auth.authenticate("demo", "sai")
    with pytest.raises(auth.AuthError, match="Sai quá 5"):   # đúng mật khẩu vẫn bị khóa
        auth.authenticate("demo", "demo1234")
    assert auth.authenticate("admin", "admin123")["role"] == "admin"   # tài khoản khác không ảnh hưởng


def test_inactive_account_cannot_login(make_user):
    admin_u = make_user("admin")
    u = make_user()
    admin.set_active(admin_u["id"], u["id"], False)
    with pytest.raises(auth.AuthError, match="bị khóa"):
        auth.authenticate(u["username"], "matkhau123")


def test_token_roundtrip_and_revocation(make_user):
    admin_u = make_user("admin")
    u = make_user()
    tok = auth.make_token(u)
    assert auth.user_from_token(tok)["id"] == u["id"]
    assert auth.user_from_token("rac") is None and auth.user_from_token(None) is None
    admin.set_active(admin_u["id"], u["id"], False)
    assert auth.user_from_token(tok) is None          # khóa tài khoản có hiệu lực ngay


# ---------------- admin ----------------
def test_admin_cannot_touch_admin_account(make_user):
    seed = auth.authenticate("admin", "admin123")
    u = make_user()
    for call in (lambda: admin.set_active(seed["id"], seed["id"], False),
                 lambda: admin.reset_password(u["id"], seed["id"], "matkhau999"),
                 lambda: admin.delete_user(seed["id"], seed["id"])):
        with pytest.raises(admin.AdminError):
            call()
    assert not hasattr(admin, "set_role")             # chỉ một quản trị viên: không đổi vai trò


def test_reset_password_and_delete_user(make_user, image):
    seed = auth.authenticate("admin", "admin123")
    u = make_user()
    with pytest.raises(admin.AdminError, match="8 ký tự"):
        admin.reset_password(seed["id"], u["id"], "ngan")
    admin.reset_password(seed["id"], u["id"], "matkhaumoi1")
    assert auth.authenticate(u["username"], "matkhaumoi1")["id"] == u["id"]
    gid = gardens.save(u["id"], "V", None, None)
    sid = history.save(u["id"], image, "a.png", .25, .6, run_with(Box(20, .9, 0, 0, 50, 50)), None, garden_id=gid)
    s, *_ = history.get_detail(sid, u["id"])
    path = config.WEB_DIR / s.image_path
    assert admin.delete_user(seed["id"], u["id"]) == 1
    assert not path.exists()
    with get_db() as db:
        assert db.get(DetectionSession, sid) is None
    assert all(r["id"] != u["id"] for r in admin.list_users())


def test_user_stats(make_user, image):
    u = make_user()
    history.save(u["id"], image, "a.png", .25, .6, run_with(Box(20, .9, 0, 0, 50, 50), Box(0, .8, 60, 60, 90, 90)), None)
    row = next(r for r in admin.list_users() if r["id"] == u["id"])
    assert (row["n_sessions"], row["n_boxes"], row["n_diseased"]) == (1, 2, 1) and row["ratio"] == 0.5
    d = admin.user_detail(u["id"])
    assert len(d["per_day"]) == 30 and d["per_day"][-1]["n"] == 1
    assert d["top_diseases"][0]["count"] == 1 and len(d["recent"]) == 1
    assert admin.overview()["n_sessions"] == 1


def test_update_class_refreshes_name():
    from services import diseases
    admin.update_class(1, "Tên mới", "Táo", "mô tả", "")
    assert diseases.name_vi(1) == "Tên mới"
    assert next(c for c in admin.list_classes() if c["id"] == 1)["treatment"] is None
    with pytest.raises(admin.AdminError, match="Tên bệnh"):
        admin.update_class(1, "  ", "Táo", None, None)
    assert diseases.name_vi(1) == "Tên mới"


# ---------------- gardens ----------------
def test_garden_ownership_and_duplicates(make_user):
    a, b = make_user(), make_user()
    gid = gardens.save(a["id"], "Vườn 1", None, None)
    with pytest.raises(gardens.GardenError, match="trùng tên"):
        gardens.save(a["id"], "vườn 1", None, None)
    gardens.save(b["id"], "Vườn 1", None, None)       # người khác được trùng tên
    with pytest.raises(gardens.GardenError, match="quyền"):
        gardens.timeline(gid, b["id"])
    with pytest.raises(gardens.GardenError, match="quyền"):
        gardens.delete(gid, b["id"])


def test_garden_plants_from_detections(make_user, image):
    u = make_user()
    gid = gardens.save(u["id"], "V", None, None)
    assert gardens.plants_seen(gid) == []
    history.save(u["id"], image, "a.png", .25, .6, run_with(Box(20, .9, 0, 0, 50, 50), Box(0, .8, 60, 60, 90, 90)), None, garden_id=gid)
    assert gardens.plants_seen(gid) == sorted({diseases.plant(20), diseases.plant(0)})


def _pt(n_boxes, n_dis, minutes):
    return gardens.Point(datetime(2026, 1, 1) + timedelta(minutes=minutes), "x", 1, n_boxes, n_dis)


def test_alert_br13_threshold():
    assert gardens.alert([_pt(10, 1, 0), _pt(10, 2, 1)]) is not None     # +10 điểm đúng ngưỡng
    assert gardens.alert([_pt(10, 1, 0), _pt(100, 15, 1)]) is None       # +5 điểm
    assert gardens.alert([_pt(10, 1, 0)]) is None                        # một mốc
    assert gardens.alert([_pt(10, 1, 0), _pt(0, 0, 1), _pt(10, 1, 2)]) is None   # mốc rỗng bị bỏ qua


def test_delete_garden_keeps_sessions(make_user, image):
    u = make_user()
    gid = gardens.save(u["id"], "V", None, None)
    sid = history.save(u["id"], image, "a.png", .25, .6, run_with(), None, garden_id=gid)
    gardens.delete(gid, u["id"])
    s, *_ = history.get_detail(sid, u["id"])
    assert s.garden_id is None


# ---------------- history ----------------
def test_history_permissions_and_delete(make_user, image):
    a, b = make_user(), make_user()
    sid = history.save(a["id"], image, "a.png", .25, .6, run_with(Box(20, .9, 0, 0, 50, 50)), None)
    with pytest.raises(PermissionError):
        history.get_detail(sid, b["id"])
    with pytest.raises(PermissionError):
        history.delete_session(sid, b["id"])
    s, img, r, gt = history.get_detail(sid, a["id"])
    assert img is not None and len(r.boxes) == 1 and gt is None
    path = config.WEB_DIR / s.image_path       # đường dẫn tuyệt đối vẫn nguyên khi nằm ngoài WEB_DIR
    assert path.is_file()
    history.delete_session(sid, a["id"])
    assert not path.exists()


# ---------------- feedback ----------------
def _session_with_box(u, image):
    sid = history.save(u["id"], image, "a.png", .25, .6, run_with(Box(20, .9, 10, 10, 60, 60)), None)
    _, _, r, _ = history.get_detail(sid, u["id"])
    return sid, r.boxes[0].db_id


def test_feedback_ownership(make_user, image):
    a, b = make_user(), make_user()
    sid, bid = _session_with_box(a, image)
    with pytest.raises(feedback.FeedbackError, match="chính mình"):
        feedback.set_verdict(b["id"], sid, bid, "correct")
    feedback.set_verdict(a["id"], sid, bid, "correct")
    by_box, _ = feedback.for_session(sid, a["id"])
    assert by_box[bid].verdict == "correct"


def test_feedback_relabel_rules(make_user, image):
    u = make_user()
    sid, bid = _session_with_box(u, image)
    with pytest.raises(feedback.FeedbackError):
        feedback.set_verdict(u["id"], sid, bid, "relabel")           # thiếu lớp
    feedback.set_verdict(u["id"], sid, bid, "relabel", 20)           # trùng lớp cũ => correct
    assert feedback.for_session(sid, u["id"])[0][bid].verdict == "correct"
    feedback.set_verdict(u["id"], sid, bid, "relabel", 5)
    fb = feedback.for_session(sid, u["id"])[0][bid]
    assert (fb.verdict, fb.corrected_class_id) == ("relabel", 5)
    feedback.set_verdict(u["id"], sid, bid, None)                    # một hộp tối đa một phản hồi, xóa được
    assert bid not in feedback.for_session(sid, u["id"])[0]


def test_feedback_missed_box_clamped_and_min_side(make_user, image):
    u = make_user()
    sid, _ = _session_with_box(u, image)                              # ảnh 300x200
    feedback.add_missed(u["id"], sid, -50, -50, 999, 999, 3)
    (m,) = feedback.for_session(sid, u["id"])[1]
    assert (m.x1, m.y1, m.x2, m.y2) == (0, 0, 300, 200)
    with pytest.raises(feedback.FeedbackError, match="nhỏ"):
        feedback.add_missed(u["id"], sid, 10, 10, 13, 100, 3)          # cạnh 3 px < 4
    feedback.remove_missed(u["id"], m.id)
    assert feedback.for_session(sid, u["id"])[1] == []


def test_export_only_fully_reviewed_sessions(make_user, image):
    u = make_user()
    sid, bid = _session_with_box(u, image)
    assert feedback.export_yolo_zip()[1] == 0                          # chưa phản hồi
    feedback.set_verdict(u["id"], sid, bid, "correct")
    data, n = feedback.export_yolo_zip()
    assert n == 1
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "data.yaml" in names and any(x.startswith("labels/") for x in names)
    assert feedback.export_pairs_jsonl()[1] == 1


# ---------------- batch ----------------
def _png(size=(64, 64)):
    b = io.BytesIO()
    Image.new("RGB", size, (30, 120, 30)).save(b, "PNG")
    return b.getvalue()


def test_collect_zip_and_limits(monkeypatch):
    monkeypatch.setattr(config, "MAX_BATCH", 2)
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as zf:
        for n in ("a.png", "b.jpg", "c.png", "__MACOSX/d.png", ".hidden.png", "note.txt"):
            zf.writestr(n, _png())
    items, notes = batch.collect([("all.zip", z.getvalue()), ("x.gif", b"1"), ("bad.zip", b"nope")])
    assert [n for n, _ in items] == ["a.png", "b.jpg"]
    assert any("x.gif" in n for n in notes) and any("bad.zip" in n for n in notes)
    assert any("Chỉ xử lý 2" in n for n in notes)


def test_save_batch_one_transaction(make_user, monkeypatch):
    u = make_user()
    from services import inference
    monkeypatch.setattr(inference, "run", lambda img, c, i, gt=None: run_with(Box(20, .9, 1, 1, 30, 30)))
    items, summary = batch.run_batch([("a.png", _png()), ("bad.png", b"zzz")], .25, .6)
    assert summary.n_images == 2 and summary.n_failed == 1 and summary.n_boxes == 1
    bid = batch.save_batch(u["id"], None, "Đợt 1", items, summary, .25, .6)
    with get_db() as db:
        assert db.get(Batch, bid).num_images == 1
        assert db.query(DetectionSession).filter_by(batch_id=bid).count() == 1
    assert batch.to_csv(items).startswith(b"\xef\xbb\xbf")
