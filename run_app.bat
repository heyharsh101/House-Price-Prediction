@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo HouseXAI requires .venv. Follow the Windows setup in README.md.
    popd
    exit /b 1
)
"%PY%" -c "import streamlit, pandas, numpy, sklearn, xgboost, shap, joblib" >nul
if errorlevel 1 (
    echo HouseXAI dependencies are unavailable. Run .venv\Scripts\python.exe -m pip install -r requirements.txt
    popd
    exit /b 1
)
"%PY%" -m scripts.check_app_artifacts
if errorlevel 1 (
    popd
    exit /b 1
)
set "PORT=%~1"
if not defined PORT set "PORT=8501"
"%PY%" -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port "%PORT%" --browser.gatherUsageStats false
set "STATUS=%ERRORLEVEL%"
popd
exit /b %STATUS%
