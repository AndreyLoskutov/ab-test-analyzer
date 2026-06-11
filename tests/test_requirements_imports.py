"""
Critical dependency import tests.
"""

import importlib

CRITICAL_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "matplotlib",
    "seaborn",
    "streamlit",
]


def test_critical_packages_import():
    for package in CRITICAL_PACKAGES:
        assert importlib.import_module(package) is not None
