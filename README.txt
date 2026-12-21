# HAPES-Q | AI-Based Personalized Study Planner 🎓

### Hybrid Adaptive Personalised Education Scheduling using Q-Learning

An intelligent, machine learning-driven study planning system designed to understand student learning behaviour, analyze academic performance, predict learning outcomes, and generate personalized study schedules.

---

## 📌 Overview

HAPES-Q (Hybrid Adaptive Personalised Education Scheduling using Q-Learning) is an AI-based educational planning system that aims to transform traditional static study timetables into personalized and adaptive learning experiences.

Students have different learning speeds, academic strengths, weaknesses, study habits, and time constraints. Traditional study planners generally provide fixed schedules without considering these individual differences.

HAPES-Q addresses this challenge by combining machine learning, deep learning, and reinforcement learning techniques to support data-driven academic planning.

The system is designed around four intelligent components:

- **HDBSCAN:** Identifies student learning behaviour patterns through clustering.
- **XGBoost:** Predicts academic performance using student-related features.
- **LSTM:** Models sequential learning behaviour and forecasts academic progress.
- **Q-Learning:** Supports adaptive study scheduling based on student learning states and feedback.

The ultimate objective is to create a personalized learning experience that continuously evolves with student progress.

## 🎯 Problem Statement

Students often struggle with:
- Managing multiple subjects and examination deadlines.
- Identifying their academic strengths and weaknesses.
- Allocating study time effectively.
- Maintaining consistent study habits.
- Adapting study plans when schedules change.
- Understanding their academic performance trends.

A static timetable cannot effectively address these challenges.

HAPES-Q aims to provide an intelligent, personalized, and adaptive approach to academic planning.

## ✨ Key Features

### 1. Student Authentication
- Student registration and login.
- Secure password hashing.
- SQLite-based user management.
- Separate student and administrator access.

### 2. Personalized Academic Planning
- Student academic information management.
- Study timetable generation.
- Subject-wise planning.
- Learning progress considerations.

### 3. Student Learning Behaviour Analysis
- Identify similarities in student learning patterns.
- Analyze academic performance characteristics.
- Group students based on learning behaviour.

### 4. Academic Performance Prediction
- Machine learning-based performance analysis.
- Predictive academic insights.
- Identification of areas requiring improvement.

### 5. Adaptive Learning and Scheduling
- Reinforcement learning-based scheduling approach.
- Learning-state-based planning.
- Adaptive study allocation.

### 6. Progress Monitoring
- Student academic progress.
- Study activity tracking.
- Performance analysis through dashboards.

### 7. Administrator Dashboard
- Student management.
- Academic overview.
- Application-level monitoring.

## 🧠 AI/ML Methodology

HAPES-Q is designed around a hybrid intelligent learning architecture.

### 1. HDBSCAN – Student Behaviour Clustering

**Algorithm:** Hierarchical Density-Based Spatial Clustering of Applications with Noise.

Purpose:
- Discover groups of students with similar learning characteristics.
- Identify different academic behaviour patterns.
- Handle noise and outliers.
- Support learner-specific personalization.

### 2. XGBoost – Academic Performance Prediction

**Algorithm:** Extreme Gradient Boosting.

Purpose:
- Analyze student academic information.
- Predict academic performance.
- Identify important factors influencing learning outcomes.
- Support data-driven academic recommendations.

### 3. LSTM – Sequential Learning Prediction

**Algorithm:** Long Short-Term Memory Networks.

Purpose:
- Analyze sequential learning patterns.
- Understand historical academic performance.
- Forecast future learning progress.
- Identify performance trends over time.

### 4. Q-Learning – Adaptive Study Scheduling

**Algorithm:** Reinforcement Learning using Q-Learning.

Purpose:
- Model student learning states.
- Select suitable study activities.
- Optimize study-time allocation.
- Adapt scheduling decisions based on learning feedback.

### Integrated Learning Pipeline

The intended hybrid workflow connects the four components:

1. Student academic data collection.
2. Learning behaviour analysis using HDBSCAN.
3. Academic performance prediction using XGBoost.
4. Sequential learning analysis using LSTM.
5. Adaptive scheduling using Q-Learning.
6. Personalized study plan generation.
7. Learning progress evaluation and feedback.

## 🏗️ System Architecture

The application follows a modular Python-based architecture.

| Component | Responsibility |
|---|---|
| Streamlit | Interactive application interface |
| Authentication Module | User registration and login |
| SQLite | User data persistence |
| Planner Core | Scheduling and reinforcement learning logic |
| Training Pipeline | Machine learning model training |
| Model Artifacts | Storage of trained model outputs |
| Analytics Dashboard | Academic and learning insights |

## 🛠️ Technology Stack

**Programming Language**
- Python

**Frontend / Application Framework**
- Streamlit

**Machine Learning**
- Scikit-learn
- XGBoost
- HDBSCAN

**Deep Learning**
- TensorFlow
- Keras
- LSTM

**Data Processing**
- NumPy
- Pandas

**Visualization**
- Matplotlib

**Database**
- SQLite

**Development Tools**
- Git
- GitHub
- VS Code

## 📂 Project Structure

```text
HAPES-Q/
│
├── app.py
├── auth.py
├── planner_core.py
├── inference.py
├── tracker.py
├── train.py
│
├── artifacts/
│   └── Trained model artifacts
│
├── data/
│   └── Application data
│
├── tests/
│   └── Test files
│
├── requirements.txt
├── requirements-app.txt
├── requirements-train.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

### Prerequisites

- Python 3.11
- Git
- pip
- VS Code (recommended)

### 1. Clone the Repository

```bash
git clone https://github.com/DeepikaReddy0717/AI-based-personalized-study-planer.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-based-personalized-study-planer
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Application Dependencies

```bash
python -m pip install -r requirements-app.txt
```

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your default browser.

### 7. Model Training (Optional)

To install the additional machine learning and deep learning dependencies:

```bash
python -m pip install -r requirements-train.txt
```

Run the training pipeline:

```bash
python train.py
```

**Note:** Model training requires the appropriate datasets and configuration. Review the training script before execution.

## 📊 Model Evaluation

The research implementation uses the following evaluation metrics:

| Model | Evaluation Metrics |
|---|---|
| HDBSCAN | Number of clusters, Silhouette Score |
| XGBoost | Accuracy, Precision, Recall, F1-score |
| LSTM | MAE, RMSE, R² |
| Q-Learning | Cumulative Reward, Learning Convergence |

Model evaluation should be performed using reproducible experiments and appropriate validation procedures.

## 🔮 Future Enhancements

- Fully integrated real-time inference for all four AI components.
- Dynamic timetable adaptation based on student feedback.
- Personalized quizzes and assessments.
- Advanced learning analytics.
- Subject-wise weakness identification.
- Automated study reminders.
- Interactive academic progress reports.
- Scalable database integration.
- Cloud deployment.
- Explainable AI-based recommendations.

## 🔬 Research Significance

HAPES-Q explores the integration of multiple intelligent algorithms for personalized education scheduling.

By combining clustering, predictive modeling, sequential learning, and reinforcement learning, the project aims to move beyond traditional timetable generation towards adaptive and data-driven academic planning.

The research focuses on improving personalization, learning behaviour analysis, and intelligent scheduling through a hybrid AI/ML framework.

## 👩‍💻 Author

**Deepika Reddy Mandapati**

B.Tech – Computer Science and Engineering

KL University

**Areas of Interest:**
- Artificial Intelligence and Machine Learning
- Deep Learning
- Reinforcement Learning
- Intelligent Educational Systems
- Data Science

## 📜 License

This project is intended for academic, educational, and research purposes.

A formal open-source license can be added when the project's distribution terms are finalized.

---

**HAPES-Q – Making Learning Personal, Intelligent, and Adaptive.** 🎓
