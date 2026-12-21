import os, shutil, sys
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import auth, inference, tracker, planner_core as pc

PROFILE = dict(Attendance_Percentage=80, Daily_Study_Hours=3, Stress_Level=5, Sleep_Hours=7, Task_Completion_Rate=70,
               Exam_Days_Left=30, Preferred_Learning_Time="Morning", Learning_Style="Visual", Goal_Urgency="Medium",
               roll_no="1", subjects=[dict(Subject=s, Difficulty="Medium", Round1=50, Round2=60, Round3=65) for s in ["Java", "Python", "DBMS"]])


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(auth, "DB_PATH", str(tmp_path / "t.db"))
    auth._FAILS.clear(); auth.init_db(); tracker.init()


def make_user():
    assert auth.register("Test_u", "T", "t@x.com", "password1", PROFILE)[0]
    return auth.login("test_u", "password1")


def test_auth():
    u = make_user()
    assert u and not auth.register("test_U", "T", "t@x.com", "password1", PROFILE)[0]
    assert auth.login("test_u", "wrong") is None
    assert auth.login("admin", "Admin@123") is None


def test_models():
    table, source = inference.subject_table("U1", PROFILE)
    assert source == "XGBoost + LSTM" and table.Forecast_Marks.between(0, 100).all()


def test_progress_persists():
    u = make_user()
    tracker.log(u["id"], "06:00-07:00", "Java", "done", 60, day="2020-01-01")
    env = pc.build_envs(inference.subject_table("U1", PROFILE)[0])["U1"]
    new = tracker.apply_progress(env, tracker.history(u["id"]))
    i = env["subjects"].index("Java")
    assert new["m0"][i] > env["m0"][i]


def test_app_loads_for_student():
    from streamlit.testing.v1 import AppTest
    u = make_user()
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=90)
    at.session_state["uid"] = u["id"]
    at.run()
    assert not at.exception
