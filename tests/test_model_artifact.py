"""
Artifact metadata tests.

This is a statistical experimentation project, so no predictive model artifact
is required. The metadata file documents that explicitly.
"""

import json
from pathlib import Path

METADATA_PATH = Path("models/model_metadata.json")


def test_model_metadata_exists_and_loads():
    assert METADATA_PATH.exists()

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["project_type"] == "statistics_experimentation"
    assert metadata["model_required"] is False
    assert metadata["model_artifact"] is None


def test_expected_statistical_interface_documented():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    assert metadata["app_framework"] == "Streamlit"
    assert metadata["app_entry_point"] == "app/streamlit_app.py"
    assert metadata["launch_command"] == "python -m streamlit run app/streamlit_app.py"
    assert "Welch two-sample t-test" in metadata["primary_methods"]
    assert "Two-proportion z-test" in metadata["primary_methods"]
