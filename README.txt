AI-Based Personalized Study Planner - Streamlit app (Team Y23-HTE-AI&IS-11)

Run
  pip install streamlit matplotlib openpyxl
  python -m streamlit run app.py

Login
  Admin (created on first run): username admin  |  password Admin@123
  Change with environment variables PLANNER_ADMIN_USER / PLANNER_ADMIN_PASS before the first run, or delete data/users.db to recreate.
  Students register on the Register tab; accounts are stored in data/users.db (SQLite, passwords hashed with PBKDF2).

Files
  app.py            UI: login, registration, student view, admin dashboard
  auth.py           SQLite user store, hashing, registration and login
  planner_core.py   RL environment, timetable generation, helpers for registered students
  train.py          re-trains the models (optional; needs scikit-learn, xgboost, tensorflow)
  artifacts/        pre-trained outputs
