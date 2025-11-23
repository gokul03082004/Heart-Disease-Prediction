❤️ Heart Disease Prediction System

This project predicts the risk of heart disease based on lifestyle, medical history, and demographic data.
It uses machine learning and provides a simple user interface where anyone can enter their details and get a prediction instantly.

🧩 What This Project Does

Takes real patient-style input (age category, health habits, medical history, etc.)

Uses a trained model to calculate the probability of heart disease

Displays the risk as Low Risk or High Risk with a percentage

Runs through a clean web interface built with Streamlit

💡 Why This Project

Heart disease is one of the leading causes of death worldwide.
Many people don’t know their risk until it’s too late.

This project isn’t meant for medical diagnosis — but it can help people become aware of potential risk indicators early.

🛠 Tech Used
Component	Tool
Language	Python
Web App	Streamlit
ML Algorithm	XGBoost
Data Balancing	SMOTE
Preprocessing	One-Hot Encoding + Standard Scaler
📁 Project Folder Structure
heart-disease/
│
├── data/
│   └── heart.csv
│
├── models/
│   ├── heart_model.pkl
│   └── preprocessor.pkl
│
├── src/
│   ├── train_model.py
│   ├── app.py
│   └── utils.py
│
├── requirements.txt
└── README.md

🚀 How to Run
1️⃣ Create a Virtual Environment (recommended)
python -m venv venv


Activate:

Windows: venv\Scripts\activate

Mac/Linux: source venv/bin/activate

2️⃣ Install Packages
pip install -r requirements.txt

3️⃣ Train the Model (optional — already trained)
python src/train_model.py

4️⃣ Start the App
streamlit run src/app.py


After running, Streamlit will give you a local URL.
Open it in your browser — the app is ready.

📊 Model Performance (Summary)

Class imbalance handled with SMOTE

Best accuracy reached using XGBoost

ROC-AUC and classification report printed during training

(Exact metrics depend on dataset version.)

⚠ Disclaimer

This tool is for educational and research use only.
It is not a medical device and should NOT replace professional diagnosis.

🙋‍♂️ Developer

Gokulakrishnan

AI & Data Science
Heyram Infrastructure — Internship Submission