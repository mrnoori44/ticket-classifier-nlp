Getting Started

for running API

1- install Requirements inside project root folder
pip install -r requirements.txt

then inside the terminal run this command:
uvicorn app.main:app --reload

For running the application with Streamlit:

open another terminal and go inside ui directory
then install its requirements
pip install -r requirements.txt

then write this command for running app.py:
streamlit run app.py
