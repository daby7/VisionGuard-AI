@echo off
echo ============================================================
echo  VisionGuard AI — Setup
echo ============================================================

echo [1/3] Creating virtual environment...
python -m venv venv

echo [2/3] Activating virtual environment...
call venv\Scripts\activate

echo [3/3] Installing dependencies...
pip install -r requirements.txt

echo.
echo ============================================================
echo  Setup complete!
echo  To run the Streamlit dashboard:   streamlit run app.py
echo  To run the Gradio dashboard:      python gradio_app.py
echo  To run live webcam mode:          python live.py
echo ============================================================
pause
