"""Shared planning logic: RL environment, policies and timetable generation (used by train.py and app.py)."""
import numpy as np
import pandas as pd

DIFF_W = {"Easy": 0.8, "Medium": 1.0, "Hard": 1.25}      # priority weight per difficulty
LEARN = {"Easy": 1.2, "Medium": 1.0, "Hard": 0.8}        # learning speed per study block
SLOT_START = {"Morning": 6, "Afternoon": 13, "Evening": 17, "Night": 20}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
METHOD = {"Visual": "diagrams, videos, mind-maps", "Auditory": "lectures, group discussion, explain aloud",
          "Reading/Writing": "notes, summaries, written practice", "Kinesthetic": "hands-on practice, coding, problem solving"}
BREAK = "Break / light revision"
N_REL = 4        # RL actions: study 1st / 2nd / 3rd priority subject, or take a break


def fatigue_bin(f):
    return int(np.searchsorted([0.15, 0.30, 0.45, 0.60, 0.75], f))


def get_state(m, f, dw):
    """Urgency of the two highest-priority subjects (4 levels each) and the fatigue level (6 levels)."""
    p = np.sort((1 - m) * dw)[::-1]
    return (int(np.searchsorted([0.15, 0.30, 0.45], p[0])), int(np.searchsorted([0.15, 0.30, 0.45], p[1])), fatigue_bin(f))


def to_subject(m, dw, a_rel):
    """Ranked action (0-2 = study that priority rank, 3 = break) -> subject index, or len(m) for a break."""
    return len(m) if a_rel == 3 else int(np.argsort(-((1 - m) * dw))[a_rel])


def env_step(m, f, a, dw, lm):
    """One study block: returns updated mastery, fatigue and reward."""
    if a == len(m):
        return m, max(0.0, f - 0.30), -0.002
    m = m.copy()
    gain = 0.06 * (1 - m[a]) * max(0.15, 1 - f) * lm[a]
    m[a] += gain
    r = gain * dw[a] * (1 + 2 * (1 - m[a])) * 10
    f = min(1.0, f + 0.10)
    r -= 1.0 * max(0.0, f - 0.45)                         # stress penalty once fatigue is high
    return m, f, r


def rollout(env, policy):
    """Simulate one week under a policy; returns final mastery, fatigue, total reward and the action list."""
    m, f, tot, acts = env["m0"].copy(), env["f0"], 0.0, []
    for k in range(7 * env["bpd"]):
        if k > 0 and k % env["bpd"] == 0:
            f = env["f0"]                                  # new day: fatigue resets to the student's baseline
        a = policy(m, f, k, env)
        m, f, r = env_step(m, f, a, env["dw"], env["lm"])
        tot += r; acts.append(a)
    return m, f, tot, acts


def make_policy_rl(Q):
    return lambda m, f, k, env: to_subject(m, env["dw"], int(np.argmax(Q[get_state(m, f, env["dw"])])))

def policy_static(m, f, k, env): return k % len(m)                          # equal time on every subject
def policy_rule(m, f, k, env): return int(np.argmax((1 - m) * env["dw"]))   # highest priority first, never rests


def build_envs(sub):
    """One RL environment per student from the subject table written by train.py."""
    envs = {}
    for sid, g in sub.groupby("Student_ID"):
        g = g.sort_values("Subject")
        envs[sid] = dict(subjects=list(g.Subject), diff=list(g.Difficulty), cur=g.Current_Marks.values, fc=g.Forecast_Marks.values,
                         perf=list(g.XGB_Performance),
                         m0=(0.5 * g.Current_Marks.values + 0.5 * g.Forecast_Marks.values) / 100,
                         dw=np.array([DIFF_W[d] for d in g.Difficulty]), lm=np.array([LEARN[d] for d in g.Difficulty]),
                         stress=float(g.Stress_Level.mean()), f0=0.5 * g.Stress_Level.mean() / 10,
                         bpd=int(np.clip(round(g.Daily_Study_Hours.mean()), 2, 6)))
    return envs


def slot_labels(pref, n):
    """Hourly time-slot labels starting at the student's preferred learning time."""
    s = SLOT_START[pref]
    return [f"{(s + i) % 24:02d}:00-{(s + i + 1) % 24:02d}:00" for i in range(n)]


def make_plan(env, pref, style, policy, bpd=None, stress=None):
    """Weekly timetable grid and subject plan. bpd / stress allow what-if changes."""
    env = dict(env)
    if bpd is not None: env["bpd"] = int(bpd)
    if stress is not None: env["f0"] = 0.5 * float(stress) / 10
    m1, f1, tot, acts = rollout(env, policy)
    names = env["subjects"] + [BREAK]
    grid = pd.DataFrame(np.array([names[a] for a in acts]).reshape(7, env["bpd"]), index=DAYS, columns=slot_labels(pref, env["bpd"]))
    plan = pd.DataFrame({"Subject": env["subjects"], "Difficulty": env["diff"], "Predicted_Level": env["perf"],
                         "Current_Marks": env["cur"], "Forecast_Marks": env["fc"],
                         "Planned_Hours_Week": [acts.count(i) for i in range(len(env["subjects"]))],
                         "Projected_Marks": (100 * m1).round(1), "Study_Method": METHOD[style]})
    return grid, plan.sort_values("Planned_Hours_Week", ascending=False).reset_index(drop=True), f1


PROFILE_FEATS = ["Previous_Marks", "Attendance_Percentage", "Daily_Study_Hours", "Stress_Level", "Sleep_Hours", "Task_Completion_Rate"]


def level_from_marks(x):
    return "High" if x >= 75 else "Average" if x >= 55 else "Low"


def student_subject_table(sid, profile):
    """Subject table for a registered student from three entered assessment rounds (trend-based forecast)."""
    rows = []
    for s in profile["subjects"]:
        r1, r2, r3 = float(s["Round1"]), float(s["Round2"]), float(s["Round3"])
        fc = float(np.clip(r3 + 0.6 * (r3 - r1) / 2, 0, 100))
        rows.append(dict(Student_ID=sid, Subject=s["Subject"], Current_Marks=r3, Forecast_Marks=round(fc, 1), Difficulty=s["Difficulty"],
                         XGB_Performance=level_from_marks(0.5 * (r3 + fc)), Stress_Level=float(profile["Stress_Level"]),
                         Daily_Study_Hours=float(profile["Daily_Study_Hours"])))
    return pd.DataFrame(rows)


def student_average(profile):
    return float(np.mean([float(s["Round3"]) for s in profile["subjects"]]))


def nearest_profile(profile, stu):
    """Learner profile of the nearest existing cluster centroid (standardised features)."""
    v = {k: float(profile[k]) for k in PROFILE_FEATS if k != "Previous_Marks"}
    v["Previous_Marks"] = student_average(profile)
    cen = stu.groupby("Learner_Profile")[PROFILE_FEATS].mean()
    sd = stu[PROFILE_FEATS].std()
    d = (((cen - pd.Series(v)[PROFILE_FEATS]) / sd) ** 2).sum(axis=1)
    return d.idxmin()
