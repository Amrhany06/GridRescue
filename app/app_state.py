"""Cached application state and backend wrappers for GridRescue Streamlit pages."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gridrescue.dashboard_data import load_model_result, load_scope  # noqa: E402
from gridrescue.historical_replay import (  # noqa: E402
    list_county_available_dates,
    list_date_timestamps,
    list_replay_counties,
)
from gridrescue.model_registry import (  # noqa: E402
    available_threshold_rules,
    discover_model_registry,
    load_verified_model,
)
from gridrescue.research_evidence import (  # noqa: E402
    load_ablation_evidence,
    load_data_processing_summary,
    load_error_and_calibration_evidence,
    load_experimental_pr_curve,
    load_experimental_results,
    load_global_importance_evidence,
    load_official_3county_results,
    load_official_pr_curves,
    load_overview_summary,
)


@st.cache_data(show_spinner=False)
def cached_load_scope(scope: str):
    return load_scope(ROOT, scope)


@st.cache_data(show_spinner=False)
def cached_load_model_result():
    return load_model_result(ROOT)


@st.cache_data(show_spinner=False)
def cached_overview_summary() -> dict[str, Any]:
    return load_overview_summary(ROOT)


@st.cache_data(show_spinner=False)
def cached_data_processing_summary() -> dict[str, Any]:
    return load_data_processing_summary(ROOT)


@st.cache_data(show_spinner=False)
def cached_official_results() -> dict[str, Any]:
    return load_official_3county_results(ROOT)


@st.cache_data(show_spinner=False)
def cached_official_pr_curves(max_points: int = 200) -> pd.DataFrame:
    return load_official_pr_curves(ROOT, max_points=max_points)


@st.cache_data(show_spinner=False)
def cached_experimental_results() -> dict[str, Any]:
    return load_experimental_results(ROOT)


@st.cache_data(show_spinner=False)
def cached_experimental_pr_curve(model_key: str, split: str = 'development', max_points: int = 280) -> pd.DataFrame:
    return load_experimental_pr_curve(ROOT, model_key, split=split, max_points=max_points)


@st.cache_data(show_spinner=False)
def cached_global_importance() -> dict[str, Any]:
    return load_global_importance_evidence(ROOT)


@st.cache_data(show_spinner=False)
def cached_ablation_evidence() -> dict[str, Any]:
    return load_ablation_evidence(ROOT)


@st.cache_data(show_spinner=False)
def cached_error_and_calibration() -> dict[str, Any]:
    return load_error_and_calibration_evidence(ROOT)


@st.cache_data(show_spinner=False)
def cached_model_registry():
    return discover_model_registry(ROOT, verify_hashes=True)


@st.cache_resource(show_spinner='Verifying SHA-256 checksum and loading model binary...')
def cached_verified_model(model_id: str):
    return load_verified_model(ROOT, model_id)


@st.cache_data(show_spinner=False)
def cached_replay_counties() -> pd.DataFrame:
    return list_replay_counties(ROOT)


@st.cache_data(show_spinner=False)
def cached_county_dates(fips_code: str, year: int | None = None):
    return list_county_available_dates(ROOT, fips_code, year=year)


@st.cache_data(show_spinner=False)
def cached_date_timestamps(fips_code: str, date_iso: str):
    return list_date_timestamps(ROOT, fips_code, date_iso)


def get_threshold_rules(spec) -> list[str]:
    return available_threshold_rules(ROOT, spec)
