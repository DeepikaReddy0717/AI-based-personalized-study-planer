# HAPES-Q | AI-Based Personalized Study Planner 🎓

### Hybrid Adaptive Personalised Education Scheduling using Q-Learning

A machine learning-based study planner that analyzes student learning behaviour and academic performance, and generates personalized study schedules.

## 📌 Overview

Students differ in learning speed, strengths, habits and available time, while traditional timetables are fixed. HAPES-Q combines clustering, gradient boosting, deep learning and reinforcement learning to build a plan around each student.

## 🎯 Problem Statement

Students often struggle with managing many subjects and exam deadlines, identifying weak areas, allocating study time, staying consistent and adapting plans when schedules change.

## ✨ Key Features

- **Authentication:** registration, login, PBKDF2 password hashing, student and admin roles.
- **Personalized planning:** students add their own subjects, difficulty and marks, and get a weekly timetable.
- **Predictions:** performance level and forecast marks for each subject.
- **Progress tracking:** mark study blocks completed or missed; completed work updates later plans.
- **Admin dashboard:** student management, academic overview and exports.

## 🧠 AI/ML Methodology

| Component | Role in the application |
|---|---|
| HDBSCAN | Clusters the dataset students. A new student is assigned to the nearest cluster centroid. |
| XGBoost | Predicts each subject's performance level (Low / Average / High). |
| LSTM | Forecasts next marks from three assessment rounds. |
| Q-Learning | Schedules study blocks and breaks, using a policy trained in a simulated environment. |

### Pipeline

1. Collect student academic data.
2. Assign a learner profile.
3. Predict performance level (XGBoost) and forecast marks (LSTM).
4. Generate the timetable (Q-Learning).
5. Record completed and missed sessions.
6. Update later plans from completed work.

## 🛠️ Technology Stack

Python, Streamlit, Scikit-learn (including HDBSCAN), XGBoost, TensorFlow/Keras, NumPy, Pandas, Matplotlib, SQLite, Git and GitHub.

## 📂 Project Structure

```text
HAPES-Q/
├── app.py              # Streamlit interface
├── auth.py             # Users and passwords
├── planner_core.py     # Scheduling and RL environment
├── inference.py        # XGBoost and LSTM predictions
├── tracker.py          # Study session log
├── train.py            # Training pipeline
├── artifacts/          # Trained models and outputs
├── data/               # Dataset (users.db is created locally)
├── tests/
├── requirements*.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

Prerequisites: Python 3.11, Git and pip.

```bash
git clone https://github.com/DeepikaReddy0717/AI-based-personalized-study-planer.git
cd AI-based-personalized-study-planer
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-app.txt
python -m streamlit run app.py
```

The activation command is for Windows. On first run, the admin password is printed in the terminal. To choose your own, set the `PLANNER_ADMIN_PASS` environment variable before starting.

### Model Training (Optional)

```bash
python -m pip install -r requirements-train.txt
python train.py
```

### Tests

```bash
python -m pip install pytest
python -m pytest tests
```

## 📊 Model Evaluation

| Model | Metrics | Result |
|---|---|---|
| HDBSCAN | Clusters, Silhouette | 10 clusters, 0.79 |
| XGBoost | Accuracy, F1 (weighted) | 0.80, 0.80 on the test split; 0.70 cross-validation accuracy |
| LSTM | RMSE, MAE, R² | 8.83, 6.67, 0.67 |
| Q-Learning | Weakest-3 gain, final fatigue (simulated) | 3.04 points, 0.23 |

Results may change on retraining. See `artifacts/metrics.json`.

## 🔮 Future Enhancements

- Quizzes and assessments.
- Subject-wise weakness analysis and recommendations.
- Explainable AI.
- Study reminders and progress reports.
- Scalable database and cloud deployment.

## 🔬 Research Significance

HAPES-Q explores how clustering, prediction, sequence learning and reinforcement learning can work together to move beyond fixed timetables.

## 👩‍💻 Author

**Deepika Reddy Mandapati**, B.Tech Computer Science and Engineering, KL University

Interests: AI and Machine Learning, Deep Learning, Reinforcement Learning, Intelligent Educational Systems, Data Science.

## 📜 License

For academic, educational and research purposes.

---

**HAPES-Q – Making Learning Personal, Intelligent, and Adaptive.** 🎓
