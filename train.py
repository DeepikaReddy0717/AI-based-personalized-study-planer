"""Train all four modules once and save artifacts for the Streamlit app.
Usage:  python train.py [--data data/AI_Study_Planner_Dataset_100000_Records_1_.xlsx] [--episodes 20000]"""
import argparse, json, os, random, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, silhouette_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import HDBSCAN
from xgboost import XGBClassifier
import tensorflow as tf
import planner_core as pc

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/AI_Study_Planner_Dataset_100000_Records_1_.xlsx")
ap.add_argument("--episodes", type=int, default=20000)
args = ap.parse_args()

SEED = 42
np.random.seed(SEED); random.seed(SEED); tf.random.set_seed(SEED)
tf.config.experimental.enable_op_determinism()
os.makedirs("artifacts", exist_ok=True)
REQUIRED = ["Student_ID","Subject","Difficulty_Level","Preferred_Learning_Time","Learning_Style","Goal_Urgency","Exam_Days_Left","Sleep_Hours",
            "Stress_Level","Daily_Study_Hours","Previous_Marks","Attendance_Percentage","Task_Completion_Rate","Predicted_Performance","Recommended_Study_Hours"]

# ---------------- data
df = pd.read_excel(args.data)
missing = [c for c in REQUIRED if c not in df.columns]
if missing: raise ValueError(f"Dataset is missing columns: {missing}")
df = df.dropna().reset_index(drop=True)
SUBJECTS = list(df.Subject.unique())
df["Round"] = df.groupby("Student_ID").cumcount() // len(SUBJECTS); R = df.Round.max()
print(f"Data: {len(df)} records, {df.Student_ID.nunique()} students, {len(SUBJECTS)} subjects, {R+1} rounds")

# ---------------- 1. XGBoost
NUM = ["Attendance_Percentage","Daily_Study_Hours","Stress_Level","Sleep_Hours","Task_Completion_Rate","Exam_Days_Left"]
CAT = ["Difficulty_Level","Preferred_Learning_Time","Learning_Style","Goal_Urgency","Subject"]
LABELS = ["Low","Average","High"]
y = df.Predicted_Performance.map({l: i for i, l in enumerate(LABELS)})
X = pd.get_dummies(df[NUM + CAT], columns=CAT).astype(float); groups = df.Student_ID
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, groups))
xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, eval_metric="mlogloss", random_state=SEED, n_jobs=-1)
xgb.fit(X.iloc[tr], y.iloc[tr]); pred = xgb.predict(X.iloc[te])
acc = accuracy_score(y.iloc[te], pred); _, _, f1, _ = precision_recall_fscore_support(y.iloc[te], pred, average="weighted")
cv = cross_val_score(XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=SEED, n_jobs=-1), X, y, cv=GroupKFold(5), groups=groups, scoring="accuracy")
sc = StandardScaler().fit(X.iloc[tr])
lr_acc = accuracy_score(y.iloc[te], LogisticRegression(max_iter=1000).fit(sc.transform(X.iloc[tr]), y.iloc[tr]).predict(sc.transform(X.iloc[te])))
df["XGB_Performance"] = pd.Series(LABELS)[xgb.predict(X)].values
print(f"XGBoost  acc={acc:.3f} f1={f1:.3f} cv={cv.mean():.3f} logreg={lr_acc:.3f}")

os.makedirs("artifacts/models", exist_ok=True)
xgb.save_model("artifacts/models/xgb.json")

# ---------------- 2. HDBSCAN
CL = ["Previous_Marks","Attendance_Percentage","Daily_Study_Hours","Stress_Level","Sleep_Hours","Task_Completion_Rate"]
stu = df.groupby("Student_ID")[CL].mean()
stu["Preferred_Learning_Time"] = df.groupby("Student_ID").Preferred_Learning_Time.first()
stu["Learning_Style"] = df.groupby("Student_ID").Learning_Style.first()
Z = StandardScaler().fit_transform(stu[CL])
stu["Cluster"] = HDBSCAN(min_cluster_size=50, min_samples=10).fit_predict(Z)
mask = (stu.Cluster != -1).values; n_clusters = stu.Cluster[stu.Cluster != -1].nunique()
sil = silhouette_score(Z[mask], stu.Cluster[mask]); noise = 100 * (~mask).mean()
prof = stu[mask].groupby("Cluster")[CL].mean()
def cname(r):
    m = "High-marks" if r.Previous_Marks >= 82 else "Mid-marks" if r.Previous_Marks >= 65 else "Low-marks"
    s = "low-stress" if r.Stress_Level < 4.5 else "moderate-stress" if r.Stress_Level < 7 else "high-stress"
    return f"{m}, {s}"
names = {c: f"C{c}: {cname(r)}" for c, r in prof.iterrows()}; names[-1] = "Unclassified"
stu["Learner_Profile"] = stu.Cluster.map(names)
print(f"HDBSCAN  clusters={n_clusters} noise={noise:.1f}% silhouette={sil:.3f}")

# ---------------- 3. LSTM
WIN = 3
SEQ_F = ["Previous_Marks","Attendance_Percentage","Daily_Study_Hours","Stress_Level","Sleep_Hours","Task_Completion_Rate","Exam_Days_Left"]
arrs = [df.pivot_table(index=["Student_ID","Subject"], columns="Round", values=f).values for f in SEQ_F]
idx = df.pivot_table(index=["Student_ID","Subject"], columns="Round", values="Previous_Marks").index
dord = df.groupby(["Student_ID","Subject"]).Difficulty_Level.first().reindex(idx).map({"Easy":0,"Medium":1,"Hard":2}).values
S = np.stack(arrs + [np.repeat(dord[:, None], R + 1, axis=1)], axis=2); sid_arr = idx.get_level_values(0).values
tr_st, te_st = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(S, groups=sid_arr))
def windows(rows):
    Xs, ys = [], []
    for t in range(R + 1 - WIN): Xs.append(S[rows, t:t+WIN, :]); ys.append(S[rows, t+WIN, 0])
    return np.concatenate(Xs), np.concatenate(ys)
Xtr, ytr = windows(tr_st); Xte, yte = windows(te_st)
scaler = StandardScaler().fit(Xtr.reshape(-1, Xtr.shape[-1]))
sc3 = lambda a: scaler.transform(a.reshape(-1, a.shape[-1])).reshape(a.shape)
mu, sd = ytr.mean(), ytr.std()
lstm = tf.keras.Sequential([tf.keras.layers.Input((WIN, S.shape[-1])), tf.keras.layers.LSTM(64), tf.keras.layers.Dropout(0.1),
                            tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(1)])
lstm.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
lstm.fit(sc3(Xtr), (ytr - mu) / sd, validation_split=0.15, epochs=60, batch_size=128, verbose=0,
         callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])
pm = lambda a: np.clip(lstm.predict(sc3(a), verbose=0).ravel() * sd + mu, 0, 100)
yp = pm(Xte)
lstm_res = dict(RMSE=float(np.sqrt(mean_squared_error(yte, yp))), MAE=float(mean_absolute_error(yte, yp)), R2=float(r2_score(yte, yp)),
                Last_Value_RMSE=float(np.sqrt(mean_squared_error(yte, Xte[:, -1, 0]))), Window_Avg_RMSE=float(np.sqrt(mean_squared_error(yte, Xte[:, :, 0].mean(1)))))
print("LSTM    ", {k: round(v, 3) for k, v in lstm_res.items()})
forecast = pd.DataFrame({"Student_ID": sid_arr, "Subject": idx.get_level_values(1), "Current_Marks": S[:, -1, 0], "Forecast_Marks": pm(S[:, -WIN:, :]).round(1)})

lstm.save("artifacts/models/lstm.keras")
json.dump(dict(num=NUM, cat=CAT, columns=list(X.columns), labels=LABELS, seq=SEQ_F, mean=scaler.mean_.tolist(),
               scale=scaler.scale_.tolist(), y_mu=float(mu), y_sd=float(sd)), open("artifacts/models/meta.json", "w"))

# ---------------- subject table for the planner
latest = df[df.Round == R][["Student_ID","Subject","Difficulty_Level","XGB_Performance","Stress_Level","Daily_Study_Hours"]].rename(columns={"Difficulty_Level": "Difficulty"})
sub = forecast.merge(latest, on=["Student_ID","Subject"])

# ---------------- 4. Q-learning
envs = pc.build_envs(sub); sids = np.array(list(envs.keys()))
rng = np.random.default_rng(SEED); perm = rng.permutation(len(sids)); rl_train, rl_test = sids[perm[:1600]], sids[perm[1600:]]
N_SUB = len(SUBJECTS); Q = np.zeros((4, 4, 6, pc.N_REL)); alpha, gamma = 0.1, 0.9
for ep in range(args.episodes):
    eps = max(0.02, 1 - ep / (0.8 * args.episodes)); env = envs[rl_train[rng.integers(len(rl_train))]]
    if rng.random() < 0.5:
        env = dict(env, m0=rng.uniform(0.30, 0.95, N_SUB), f0=rng.uniform(0.05, 0.50), bpd=int(rng.integers(2, 7)))
    m, f = env["m0"].copy(), env["f0"]; s = pc.get_state(m, f, env["dw"])
    for k in range(7 * env["bpd"]):
        if k > 0 and k % env["bpd"] == 0: f = env["f0"]; s = pc.get_state(m, f, env["dw"])
        a = int(rng.integers(pc.N_REL)) if rng.random() < eps else int(np.argmax(Q[s]))
        m2, f2, r = pc.env_step(m, f, pc.to_subject(m, env["dw"], a), env["dw"], env["lm"]); s2 = pc.get_state(m2, f2, env["dw"])
        Q[s + (a,)] += alpha * (r + gamma * Q[s2].max() - Q[s + (a,)]); m, f, s = m2, f2, s2
np.save("artifacts/q_table.npy", Q)

rand_pol = lambda m, f, k, env: int(rng.integers(N_SUB + 1))
rows = []
for name, pol in [("Random", rand_pol), ("Static equal-split", pc.policy_static), ("Rule: priority-first", pc.policy_rule), ("RL (Q-learning)", pc.make_policy_rl(Q))]:
    res = []
    for sid in rl_test:
        env = envs[sid]; m1, f1_, tot, _ = pc.rollout(env, pol); d = 100 * (m1 - env["m0"]); w3 = np.argsort(env["m0"])[:3]
        res.append([d.mean(), d[w3].mean(), f1_, tot])
    rows.append([name, *np.mean(res, axis=0).round(3)])
rl_table = pd.DataFrame(rows, columns=["Planner","Avg marks gain (pts)","Weakest-3 gain (pts)","Final fatigue","Total reward"])
print(rl_table.to_string(index=False))

# ---------------- save artifacts
stu.reset_index().to_csv("artifacts/students.csv", index=False); sub.to_csv("artifacts/subject_table.csv", index=False)
json.dump(dict(records=int(len(df)), students=int(df.Student_ID.nunique()), subjects=SUBJECTS,
               xgboost=dict(accuracy=acc, f1=f1, cv_accuracy=float(cv.mean()), logreg_accuracy=lr_acc),
               hdbscan=dict(clusters=int(n_clusters), silhouette=float(sil), noise_pct=float(noise)),
               lstm=lstm_res, rl=rl_table.to_dict("records")), open("artifacts/metrics.json", "w"), indent=2)
print("Saved artifacts/")
