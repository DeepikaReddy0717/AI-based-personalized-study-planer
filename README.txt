HAPES-Q: Hybrid Adaptive Personalised Education Scheduling using Q-learning

Setup (use Python 3.11)
  pip install -r requirements.txt
  set PLANNER_ADMIN_PASS (see .env.example), then:  python -m streamlit run app.py
  Admin: admin 
  password: Admin@2027

Retrain:  python train.py        Test:  pip install pytest && python -m pytest tests


What is real
  XGBoost and LSTM run live for registered students (inference.py).
  HDBSCAN is trained on the dataset; new students get the nearest cluster centroid.
  Q-learning is trained in a simulated environment; completed sessions update its mastery input.

Not yet built
  Quizzes, syllabus/topics, exam calendar, recommendations, SHAP, PDF reports,
  password reset by email, modular folder restructure, PostgreSQL, deployment guide.
