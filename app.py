"""
Compatibility wrapper for the Streamlit app.

Primary entry point:
    python -m streamlit run app/streamlit_app.py

This root file is kept only so `streamlit run app.py` still opens the same app.
"""

from __future__ import annotations

import runpy
from pathlib import Path

APP_PATH = Path(__file__).resolve().parent / "app" / "streamlit_app.py"
runpy.run_path(str(APP_PATH), run_name="__main__")
