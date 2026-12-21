import io, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import planner_core as pc
import auth
import inference
import tracker
from datetime import date

st.set_page_config(page_title="AI Study Planner", page_icon="📚", layout="wide")
PASTEL = ["#A8D8EA", "#FFD6A5", "#CDB4DB", "#B5EAD7", "#FFADAD", "#FDFFB6", "#C7CEEA", "#FFDAC1", "#E2F0CB", "#F3C4FB"]
st.markdown("""<style>
.stApp {background-color:#FBF8F3;} h1,h2,h3 {font-family:Georgia,serif; color:#3B3B4F;}
div[data-testid="stMetric"] {background:#EFE6F5; border-left:6px solid #CDB4DB; padding:10px 14px; border-radius:6px;}
div[data-testid="stForm"] {background:#FFFFFF; border:1px solid #E6DDF0; border-radius:10px; padding:18px;}
section[data-testid="stSidebar"] {background-color:#F3EDF8;}
.stButton>button, .stFormSubmitButton>button, .stDownloadButton>button {background:#CDB4DB; color:#3B3B4F; border:none; border-radius:6px;}
.stButton>button:hover, .stFormSubmitButton>button:hover, .stDownloadButton>button:hover {background:#B9A0CB; color:#3B3B4F;}
</style>""", unsafe_allow_html=True)

TIMES = ["Morning", "Afternoon", "Evening", "Night"]
STYLES = ["Visual", "Auditory", "Reading/Writing", "Kinesthetic"]
URGENCY = ["Low", "Medium", "High"]
DEPTS = ["CSE", "IT", "AI & DS", "AI & IS", "ECE", "EEE", "Mechanical", "Civil", "Other"]


@st.cache_data
def load_artifacts():
    sub = pd.read_csv("artifacts/subject_table.csv"); stu = pd.read_csv("artifacts/students.csv").set_index("Student_ID")
    Q = np.load("artifacts/q_table.npy"); metrics = json.load(open("artifacts/metrics.json"))
    return sub, stu, Q, metrics


try:
    sub, stu, Q, metrics = load_artifacts()
except FileNotFoundError:
    st.error("Trained artifacts not found. Run `python train.py` once, then restart the app.")
    st.stop()

auth.init_db()
tracker.init()
policy = pc.make_policy_rl(Q)
SUBJECTS = metrics["subjects"]
DIFF_DEFAULT = sub.groupby("Subject").Difficulty.first().to_dict()
COLORS = {s: PASTEL[i % len(PASTEL)] for i, s in enumerate(sorted(SUBJECTS))}; COLORS[pc.BREAK] = "#EEEEEE"


def profile_form(prefix, p=None, name="", email="", register=False):
    p = p or {}
    st.markdown("**Account**")
    a, b = st.columns(2)
    full = a.text_input("Full name", name, key=f"{prefix}_name")
    mail = b.text_input("Email", email, key=f"{prefix}_email")
    out = dict(full=full, mail=mail)
    if register:
        a, b, c = st.columns(3)
        out["username"] = a.text_input("Username", key=f"{prefix}_user")
        out["pw"] = b.text_input("Password", type="password", key=f"{prefix}_pw")
        out["pw2"] = c.text_input("Confirm password", type="password", key=f"{prefix}_pw2")
    st.markdown("**Academic details**")
    a, b, c, d = st.columns(4)
    roll = a.text_input("Roll / registration number", p.get("roll_no", ""), key=f"{prefix}_roll")
    dept = b.selectbox("Department", DEPTS, DEPTS.index(p["department"]) if p.get("department") in DEPTS else 0, key=f"{prefix}_dept")
    year = c.selectbox("Year of study", [1, 2, 3, 4], int(p.get("year", 1)) - 1, key=f"{prefix}_year")
    phone = d.text_input("Phone", p.get("phone", ""), key=f"{prefix}_phone")
    st.markdown("**Study behaviour**")
    a, b, c = st.columns(3)
    att = a.number_input("Attendance (%)", 0.0, 100.0, float(p.get("Attendance_Percentage", 80.0)), 0.5, key=f"{prefix}_att")
    hrs = b.number_input("Daily study hours", 0.0, 16.0, float(p.get("Daily_Study_Hours", 3.0)), 0.25, key=f"{prefix}_hrs")
    task = c.number_input("Task completion rate (%)", 0.0, 100.0, float(p.get("Task_Completion_Rate", 70.0)), 0.5, key=f"{prefix}_task")
    a, b, c = st.columns(3)
    stress = a.slider("Stress level (1-10)", 1.0, 10.0, float(p.get("Stress_Level", 5.0)), 0.1, key=f"{prefix}_stress")
    sleep = b.number_input("Sleep hours per night", 0.0, 14.0, float(p.get("Sleep_Hours", 7.0)), 0.25, key=f"{prefix}_sleep")
    days = c.number_input("Days left for exams", 0, 365, int(p.get("Exam_Days_Left", 30)), 1, key=f"{prefix}_days")
    a, b, c = st.columns(3)
    ptime = a.selectbox("Preferred learning time", TIMES, TIMES.index(p["Preferred_Learning_Time"]) if p.get("Preferred_Learning_Time") in TIMES else 0, key=f"{prefix}_pt")
    lstyle = b.selectbox("Learning style", STYLES, STYLES.index(p["Learning_Style"]) if p.get("Learning_Style") in STYLES else 0, key=f"{prefix}_ls")
    urg = c.selectbox("Goal urgency", URGENCY, URGENCY.index(p["Goal_Urgency"]) if p.get("Goal_Urgency") in URGENCY else 1, key=f"{prefix}_urg")
    st.markdown("**Your subjects**")
    st.caption("Add at least 3. Click the empty row at the bottom to add one; select a row and press Delete to remove it. Marks are out of 100, oldest to latest.")
    cols = ["Subject", "Difficulty", "Round1", "Round2", "Round3"]
    base = pd.DataFrame(p.get("subjects") or [dict(Subject="", Difficulty="Medium", Round1=None, Round2=None, Round3=None)] * 3, columns=cols)
    base = base.astype({"Round1": float, "Round2": float, "Round3": float})
    mark = lambda label: st.column_config.NumberColumn(label, min_value=0, max_value=100, step=1)
    mk = st.data_editor(base, hide_index=True, num_rows="dynamic", key=f"{prefix}_marks", column_config={
        "Subject": st.column_config.TextColumn("Subject name", max_chars=60),
        "Difficulty": st.column_config.SelectboxColumn("Difficulty", options=["Easy", "Medium", "Hard"], default="Medium"),
        "Round1": mark("Round 1"), "Round2": mark("Round 2"), "Round3": mark("Round 3 (latest)")})
    subjects = []
    for r in mk.to_dict("records"):
        r["Subject"] = str(r["Subject"]).strip() if pd.notna(r["Subject"]) else ""
        r["Difficulty"] = r["Difficulty"] if pd.notna(r["Difficulty"]) else "Medium"
        if r["Subject"]:
            subjects.append(r)
    out["profile"] = dict(roll_no=roll.strip(), department=dept, year=year, phone=phone.strip(), Attendance_Percentage=att, Daily_Study_Hours=hrs,
                          Task_Completion_Rate=task, Stress_Level=stress, Sleep_Hours=sleep, Exam_Days_Left=days, Preferred_Learning_Time=ptime,
                          Learning_Style=lstyle, Goal_Urgency=urg, subjects=subjects)
    return out


def subject_error(subjects):
    if len(subjects) < 3:
        return "Add at least 3 subjects."
    if len({s["Subject"].lower() for s in subjects}) != len(subjects):
        return "Each subject can be added only once."
    if any(pd.isna(s[f"Round{n}"]) for s in subjects for n in (1, 2, 3)):
        return "Enter all three marks for every subject."


def auth_page():
    st.title("HapesQ")
    st.caption("  Please log in or register to continue")
    t_login, t_reg = st.tabs(["🔐 Login", "📝 Register"])
    with t_login:
        _, mid, _ = st.columns([1, 2, 1])
        with mid, st.form("login_form"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in"):
                user = auth.login(u, p)
                if user:
                    st.session_state.uid = user["id"]; st.rerun()
                else:
                    st.error("Invalid username or password.")
    with t_reg:
        with st.form("reg_form"):
            f = profile_form("reg", register=True)
            if st.form_submit_button("Create account"):
                if f["pw"] != f["pw2"]:
                    st.error("Passwords do not match.")
                elif subject_error(f["profile"]["subjects"]):
                    st.error(subject_error(f["profile"]["subjects"]))
                elif not f["profile"]["roll_no"]:
                    st.error("Roll / registration number is required.")
                else:
                    ok, msg = auth.register(f["username"], f["full"], f["mail"], f["pw"], f["profile"])
                    (st.success if ok else st.error)(msg)


def build_student(user):
    p = user["profile"]
    s_df, source = inference.subject_table(user["sid"], p)
    env = tracker.apply_progress(pc.build_envs(s_df)[user["sid"]], tracker.history(user["id"]))
    env["source"] = source
    row = pd.Series(dict(Previous_Marks=pc.student_average(p), Preferred_Learning_Time=p["Preferred_Learning_Time"], Learning_Style=p["Learning_Style"],
                         Learner_Profile=pc.nearest_profile(p, stu.reset_index(drop=True))))
    return env, row


def planner_view(sid, env, row, who):
    st.sidebar.markdown("**What-if controls**")
    bpd = st.sidebar.slider("Study blocks per day (1 hour each)", 2, 6, env["bpd"], key=f"bpd_{sid}")
    stress = st.sidebar.slider("Stress level (1-10)", 1.0, 10.0, float(round(env["stress"], 1)), 0.1, key=f"stress_{sid}")
    st.sidebar.caption("Change the sliders to see how the timetable adapts.")
    grid, plan, final_fatigue = pc.make_plan(env, row.Preferred_Learning_Time, row.Learning_Style, policy, bpd=bpd, stress=stress)
    st.subheader(f"Planner for {who}")
    st.caption(f"Predictions: {env.get('source', 'precomputed dataset results')}")
    perf = pd.Series(env["perf"]).mode().iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted performance", perf)
    c2.metric("Learner profile", row.Learner_Profile.split(": ")[-1])
    c3.metric("Average marks", f"{row.Previous_Marks:.1f}")
    c4.metric("Preferred time / style", f"{row.Preferred_Learning_Time} / {row.Learning_Style}")
    t1, t2 = st.tabs(["🗓 Timetable", "📊 Subject plan"])
    with t1:
        st.subheader("Weekly timetable")
        colors = {s: PASTEL[i % len(PASTEL)] for i, s in enumerate(env["subjects"])}
        colors[pc.BREAK] = "#EEEEEE"
        sty = grid.style
        sty = (getattr(sty, "map", None) or sty.applymap)(lambda v: f"background-color:{colors.get(v, 'white')}; color:#333; text-align:center")
        st.dataframe(sty)
        st.caption(f"{7 * bpd} blocks this week. Fatigue at the end of the last day: {final_fatigue:.2f} (0 = fresh, 1 = exhausted).")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            grid.to_excel(w, sheet_name="Timetable"); plan.to_excel(w, sheet_name="Subject Plan", index=False)
        d1, d2 = st.columns(2)
        d1.download_button("Download timetable (Excel)", buf.getvalue(), f"Timetable_{sid}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"x_{sid}")
        d2.download_button("Download timetable (CSV)", grid.to_csv().encode(), f"Timetable_{sid}.csv", "text/csv", key=f"c_{sid}")
    with t2:
        st.subheader("Subject-wise plan")
        st.dataframe(plan, hide_index=True)
        fig, ax = plt.subplots(figsize=(10, 3.6)); x = np.arange(len(plan)); wd = 0.27
        ax.bar(x - wd, plan.Current_Marks, wd, label="Current", color="#A8D8EA"); ax.bar(x, plan.Forecast_Marks, wd, label="Forecast", color="#CDB4DB")
        ax.bar(x + wd, plan.Projected_Marks, wd, label="After this week's plan", color="#B5EAD7")
        ax.set_xticks(x); ax.set_xticklabels(plan.Subject, rotation=30, ha="right"); ax.set_ylabel("Marks"); ax.set_ylim(0, 105); ax.legend(ncol=3)
        ax.set_facecolor("#FBF8F3"); fig.patch.set_facecolor("#FBF8F3"); st.pyplot(fig)


def today_view(user, env, row):
    grid, _, _ = pc.make_plan(env, row.Preferred_Learning_Time, row.Learning_Style, policy)
    today = date.today()
    hist = tracker.history(user["id"])
    logged = {h["slot"]: h for h in hist if h["day"] == today.isoformat()}
    for slot, subject in grid.loc[pc.DAYS[today.weekday()]].items():
        if subject == pc.BREAK:
            st.write(f"**{slot}**  Break")
            continue
        old = logged.get(slot)
        with st.form(f"s_{slot}"):
            st.write(f"**{slot}**  {old['subject'] if old else subject}" + (f"  ({old['status']})" if old else ""))
            a, b = st.columns(2)
            mins = a.number_input("Minutes spent", 0, 180, 60, key=f"m_{slot}")
            diff = b.slider("Difficulty felt", 1, 5, 3, key=f"d_{slot}")
            done = a.form_submit_button("Completed")
            missed = b.form_submit_button("Missed")
            if done or missed:
                tracker.log(user["id"], slot, old["subject"] if old else subject, "done" if done else "missed", mins, diff)
                st.rerun()
    if hist:
        n = sum(h["status"] == "done" for h in hist)
        a, b = st.columns(2)
        a.metric("Task completion", f"{100 * n / len(hist):.0f}%")
        b.metric("Hours studied", f"{sum(h['minutes'] for h in hist) / 60:.1f}")


def model_tab():
    st.subheader("Model performance (held-out students)")
    m = metrics; a, b, c, d = st.columns(4)
    a.metric("XGBoost accuracy", f"{m['xgboost']['accuracy']:.3f}", f"CV {m['xgboost']['cv_accuracy']:.2f}")
    b.metric("HDBSCAN silhouette", f"{m['hdbscan']['silhouette']:.3f}", f"{m['hdbscan']['clusters']} clusters")
    c.metric("LSTM RMSE", f"{m['lstm']['RMSE']:.2f}", f"last-value {m['lstm']['Last_Value_RMSE']:.2f}", delta_color="off")
    d.metric("LSTM R²", f"{m['lstm']['R2']:.3f}")
    left, right = st.columns(2)
    left.markdown("**Forecast error (RMSE, lower is better)**")
    left.bar_chart(pd.Series({"LSTM": m["lstm"]["RMSE"], "Window average": m["lstm"]["Window_Avg_RMSE"], "Last value": m["lstm"]["Last_Value_RMSE"]}))
    right.markdown("**Weekly planner comparison**")
    right.dataframe(pd.DataFrame(m["rl"]), hide_index=True)


def about_tab():
    st.subheader("How it works")
    st.markdown("""
1. **XGBoost** predicts each subject's performance level (Low / Average / High) from behaviour features.
2. **HDBSCAN** groups students into learner profiles without fixing the number of clusters.
3. **LSTM** reads three assessment rounds and forecasts next-round marks.
4. **Q-learning** plans seven days of 1-hour blocks, prioritising low-marks and hard subjects and inserting breaks when fatigue rises.

*Registered students get XGBoost and LSTM predictions when the models load (behaviour values are assumed constant across the three rounds). The learner profile is the nearest HDBSCAN cluster centroid. Projected marks are simulation estimates.*""")


def student_page(user):
    st.title("AI-Based Personalized Study Planner")
    st.caption(f"{user['name']}  |  {user['sid']} ")
    p = user["profile"]
    t1, t0, t2, t3, t4 = st.tabs(["🗓 My Planner", "✅ Today", "👤 My Profile", "🧪 Model results", "ℹ About"])
    with t1:
        env, row = build_student(user)
        planner_view(user["sid"], env, row, user["name"])
    with t0:
        today_view(user, env, row)
    with t2:
        with st.form("edit_form"):
            f = profile_form("edit", p, user["name"], user["email"])
            if st.form_submit_button("Save changes"):
                err = subject_error(f["profile"]["subjects"])
                ok, msg = (False, err) if err else auth.update_profile(user["id"], f["full"], f["mail"], f["profile"])
                if ok:
                    st.success(msg); st.rerun()
                else:
                    st.error(msg)
        with st.expander("Change password"):
            with st.form("pw_form"):
                old = st.text_input("Current password", type="password"); new = st.text_input("New password", type="password")
                if st.form_submit_button("Update password"):
                    if auth.check_password(user["id"], old):
                        ok, msg = auth.set_password(user["id"], new); (st.success if ok else st.error)(msg)
                    else:
                        st.error("Current password is incorrect.")
    with t3:
        model_tab()
    with t4:
        about_tab()


def students_frame(students):
    rows = []
    for u in students:
        p = u["profile"]
        rows.append(dict(Student_ID=u["sid"], Username=u["username"], Name=u["name"], Email=u["email"], Roll_No=p.get("roll_no", ""),
                         Department=p.get("department", ""), Year=p.get("year", ""), Phone=p.get("phone", ""), Registered_On=u["created"],
                         Average_Marks=round(pc.student_average(p), 1), Attendance_Percentage=p.get("Attendance_Percentage"),
                         Daily_Study_Hours=p.get("Daily_Study_Hours"), Task_Completion_Rate=p.get("Task_Completion_Rate"),
                         Stress_Level=p.get("Stress_Level"), Sleep_Hours=p.get("Sleep_Hours"), Exam_Days_Left=p.get("Exam_Days_Left"),
                         Preferred_Learning_Time=p.get("Preferred_Learning_Time"), Learning_Style=p.get("Learning_Style"),
                         Goal_Urgency=p.get("Goal_Urgency"), Learner_Profile=pc.nearest_profile(p, stu.reset_index(drop=True))))
    return pd.DataFrame(rows)


def marks_frame(students):
    rows = []
    for u in students:
        for s in u["profile"]["subjects"]:
            rows.append(dict(Student_ID=u["sid"], Name=u["name"], Subject=s["Subject"], Difficulty=s["Difficulty"],
                             Round1=s["Round1"], Round2=s["Round2"], Round3=s["Round3"]))
    return pd.DataFrame(rows)


def admin_page(user):
    st.title("Admin Dashboard")
    st.caption(f"Signed in as {user['name']}  |  ")
    students = auth.list_students()
    t1, t2, t3, t4, t5 = st.tabs(["📋 Registered students", "📈 Overview", "🗓 Student timetable", "🧪 Model results", "ℹ About"])
    if not students:
        for t in (t1, t2, t3):
            with t:
                st.info("No students have registered yet.")
    else:
        df = students_frame(students); mk = marks_frame(students)
        with t1:
            st.subheader("All registered students")
            q = st.text_input("Search by name, username, roll number, email or department")
            view = df if not q else df[df.apply(lambda r: q.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
            st.dataframe(view, hide_index=True)
            st.caption(f"{len(view)} of {len(df)} students shown.")
            with st.expander("Subject-wise marks of all students"):
                st.dataframe(mk, hide_index=True)
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as w:
                df.to_excel(w, sheet_name="Students", index=False); mk.to_excel(w, sheet_name="Subject Marks", index=False)
            d1, d2 = st.columns(2)
            d1.download_button("Download all details (Excel)", buf.getvalue(), "registered_students.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            d2.download_button("Download students (CSV)", df.to_csv(index=False).encode(), "registered_students.csv", "text/csv")
            st.markdown("**Manage a student**")
            labels = {f"{u['sid']} - {u['name']} ({u['username']})": u for u in students}
            pick = labels[st.selectbox("Student", list(labels), key="manage_pick")]
            a, b = st.columns(2)
            with a.form("admin_pw"):
                npw = st.text_input("New password for this student", type="password")
                if st.form_submit_button("Reset password"):
                    ok, msg = auth.set_password(pick["id"], npw); (st.success if ok else st.error)(msg)
            with b:
                st.write("")
                confirm = st.checkbox("I confirm I want to delete this student", key="del_confirm")
                if st.button("Delete student") and confirm:
                    auth.delete_user(pick["id"]); st.rerun()
        with t2:
            st.subheader("Overview")
            a, b, c, d = st.columns(4)
            a.metric("Registered students", len(df)); b.metric("Average marks", f"{df.Average_Marks.mean():.1f}")
            c.metric("Average attendance", f"{df.Attendance_Percentage.mean():.1f}%"); d.metric("Average stress", f"{df.Stress_Level.mean():.1f}")
            l, r = st.columns(2)
            l.markdown("**Students by learning style**"); l.bar_chart(df.Learning_Style.value_counts())
            r.markdown("**Students by preferred learning time**"); r.bar_chart(df.Preferred_Learning_Time.value_counts())
            l, r = st.columns(2)
            l.markdown("**Students by department**"); l.bar_chart(df.Department.value_counts())
            r.markdown("**Students by learner profile**"); r.bar_chart(df.Learner_Profile.value_counts())
            st.markdown("**Average marks by subject**")
            st.bar_chart(mk.groupby("Subject").Round3.mean())
        with t3:
            st.subheader("View a student's timetable")
            src = st.radio("Source", ["Registered students", "Dataset students (demo)"], horizontal=True)
            if src == "Registered students":
                labels = {f"{u['sid']} - {u['name']}": u for u in students}
                u = labels[st.selectbox("Student", list(labels), key="tt_pick")]
                env, row = build_student(u)
                planner_view(u["sid"], env, row, u["name"])
            else:
                envs = pc.build_envs(sub); ids = sorted(envs.keys())
                sid = st.selectbox("Student ID", ids, index=ids.index("S0524") if "S0524" in ids else 0, key="ds_pick")
                planner_view(sid, envs[sid], stu.loc[sid], sid)
    with t4:
        model_tab()
    with t5:
        about_tab()


uid = st.session_state.get("uid")
user = auth.get_user(uid) if uid else None
if user is None:
    st.session_state.pop("uid", None)
    auth_page()
    st.stop()

st.sidebar.title("📚 Study Planner")
st.sidebar.markdown(f"**{user['name']}**  \n{user['role'].title()}  |  {user['username']}")
if st.sidebar.button("Log out"):
    st.session_state.pop("uid", None); st.rerun()
st.sidebar.divider()

if user["role"] == "admin":
    admin_page(user)
else:
    student_page(user)