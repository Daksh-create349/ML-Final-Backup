from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "kaggle_uninstall_model.pkl"
STYLE_PATH = BASE_DIR / "assets" / "style.css"
LOGO_PATH = BASE_DIR / "assets" / "logo.svg"

EXPECTED_FEATURES = [
    "average_screen_time",
    "average_spent",
    "left_review",
    "ratings",
    "password_requests",
    "last_visited",
]

# Dataset medians from Data/userbehaviour.csv (n = 999)
DEFAULT_INPUTS: dict[str, Any] = {
    "average_screen_time": 24.0,
    "average_spent": 394.0,
    "left_review": 0,
    "ratings": 7,
    "password_requests": 5,
    "last_visited": 2865,
}

# Verified records from Data/userbehaviour.csv (selected by actual model probability)
USER_PRESETS: dict[str, dict[str, Any]] = {
    "Engaged User": {
        "record_id": 1054,
        "average_screen_time": 42.0,
        "average_spent": 911.0,
        "left_review": 1,
        "ratings": 9,
        "password_requests": 1,
        "last_visited": 1356,
    },
    "Average User": {
        "record_id": 1095,
        "average_screen_time": 23.0,
        "average_spent": 448.0,
        "left_review": 0,
        "ratings": 6,
        "password_requests": 6,
        "last_visited": 3292,
    },
    "Disengaged User": {
        "record_id": 1328,
        "average_screen_time": 2.0,
        "average_spent": 39.0,
        "left_review": 0,
        "ratings": 1,
        "password_requests": 15,
        "last_visited": 45339,
    },
}

# Threshold options shown in Alert Sensitivity comparison
THRESHOLD_OPTIONS = [
    {"threshold": 0.30, "note": "High sensitivity; flags more borderline users."},
    {"threshold": 0.50, "note": "Balanced default; recommended threshold."},
    {"threshold": 0.70, "note": "Conservative; triggers fewer alerts."},
]

# Lucide-style outline SVG icons
ICONS = {
    "sliders": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="2" y1="14" x2="6" y2="14"/><line x1="10" y1="8" x2="14" y2="8"/>'
        '<line x1="18" y1="16" x2="22" y2="16"/></svg>'
    ),
    "activity": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#4F46E5" stroke-width="1.75" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
    ),
    "shield": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#4F46E5" stroke-width="1.75" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
    ),
    "layers": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#4F46E5" stroke-width="1.75" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/></svg>'
    ),
}


st.set_page_config(
    page_title="Retain — User Retention Intelligence",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="auto",
)


def render_html(html: str, container: Any | None = None) -> None:
    """Strip line indentation so CommonMark never parses indented HTML as a code block."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    target = container if container is not None else st
    target.markdown(cleaned, unsafe_allow_html=True)


def load_text_asset(path: Path) -> str:
    """Read a UTF-8 asset file if present, returning empty string on failure."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


@st.cache_resource
def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """Load the trained Logistic Regression bundle and resolve the positive class index."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError("Saved model bundle does not contain expected 'model' and 'features' keys.")

    model = bundle["model"]
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ValueError("Loaded estimator does not expose predict_proba() and classes_.")

    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"Positive uninstall class (1) missing from model classes: {classes}")

    return {
        "model": model,
        "threshold": float(bundle.get("threshold", 0.50)),
        "features": list(bundle["features"]),
        "positive_index": classes.index(1),
    }


def init_session_state(recommended_threshold: float) -> None:
    """Initialize input and threshold keys once in Streamlit session state."""
    defaults = {
        "input_average_screen_time": float(DEFAULT_INPUTS["average_screen_time"]),
        "input_average_spent": float(DEFAULT_INPUTS["average_spent"]),
        "input_left_review": bool(DEFAULT_INPUTS["left_review"]),
        "input_ratings": int(DEFAULT_INPUTS["ratings"]),
        "input_password_requests": int(DEFAULT_INPUTS["password_requests"]),
        "input_last_visited": int(DEFAULT_INPUTS["last_visited"]),
        "alert_threshold": float(recommended_threshold),
        "active_preset_key": "Default",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_preset(preset_name: str) -> None:
    """Populate behaviour inputs from a verified dataset preset."""
    preset = USER_PRESETS[preset_name]
    st.session_state["input_average_screen_time"] = float(preset["average_screen_time"])
    st.session_state["input_average_spent"] = float(preset["average_spent"])
    st.session_state["input_left_review"] = bool(preset["left_review"])
    st.session_state["input_ratings"] = int(preset["ratings"])
    st.session_state["input_password_requests"] = int(preset["password_requests"])
    st.session_state["input_last_visited"] = int(preset["last_visited"])
    st.session_state["active_preset_key"] = preset_name


def reset_inputs() -> None:
    """Restore behaviour inputs to the dataset median baseline."""
    st.session_state["input_average_screen_time"] = float(DEFAULT_INPUTS["average_screen_time"])
    st.session_state["input_average_spent"] = float(DEFAULT_INPUTS["average_spent"])
    st.session_state["input_left_review"] = bool(DEFAULT_INPUTS["left_review"])
    st.session_state["input_ratings"] = int(DEFAULT_INPUTS["ratings"])
    st.session_state["input_password_requests"] = int(DEFAULT_INPUTS["password_requests"])
    st.session_state["input_last_visited"] = int(DEFAULT_INPUTS["last_visited"])
    st.session_state["active_preset_key"] = "Default"


def reset_threshold(recommended_threshold: float) -> None:
    """Reset the sidebar alert threshold to the model's recommended value."""
    st.session_state["alert_threshold"] = float(recommended_threshold)


def mark_custom_input() -> None:
    """Clear active preset highlight when any input is edited manually."""
    st.session_state["active_preset_key"] = "Custom"


def format_minutes_human(minutes: int) -> str:
    """Convert raw minutes into an easily readable duration string."""
    if minutes < 60:
        return f"{minutes} min ago"
    if minutes < 1440:
        return f"≈ {minutes / 60:.1f} hours ago"
    return f"≈ {minutes / 1440:.1f} days ago"


def build_feature_frame(feature_order: list[str]) -> tuple[pd.DataFrame | None, str | None]:
    """Validate current UI inputs and construct a DataFrame matching the trained feature order."""
    raw_values: dict[str, float | int] = {
        "average_screen_time": float(st.session_state["input_average_screen_time"]),
        "average_spent": float(st.session_state["input_average_spent"]),
        "left_review": 1 if st.session_state["input_left_review"] else 0,
        "ratings": int(st.session_state["input_ratings"]),
        "password_requests": int(st.session_state["input_password_requests"]),
        "last_visited": int(st.session_state["input_last_visited"]),
    }

    bounds: dict[str, tuple[float, float]] = {
        "average_screen_time": (0.0, 120.0),
        "average_spent": (0.0, 10000.0),
        "left_review": (0, 1),
        "ratings": (0, 10),
        "password_requests": (0, 50),
        "last_visited": (0, 100000),
    }

    for key, val in raw_values.items():
        if not np.isfinite(val):
            return None, f"Invalid numeric value for '{key}'."
        low, high = bounds[key]
        if val < low or val > high:
            return None, f"Value for '{key}' must be between {low} and {high}."

    missing = [feat for feat in feature_order if feat not in raw_values]
    if missing:
        return None, f"Missing model features: {missing}"

    ordered_row = {feat: raw_values[feat] for feat in feature_order}
    return pd.DataFrame([ordered_row], columns=feature_order), None


def build_gauge_svg(probability: float, threshold: float, is_at_risk: bool) -> str:
    """Generate a clean semicircular SVG gauge with an active threshold marker."""
    prob_clamped = max(0.0, min(1.0, probability))
    thresh_clamped = max(0.0, min(1.0, threshold))

    cx, cy, r = 120.0, 114.0, 84.0
    start_x, start_y = cx - r, cy
    end_x, end_y = cx + r, cy

    theta_p = math.pi * (1.0 - prob_clamped)
    px = cx + r * math.cos(theta_p)
    py = cy - r * math.sin(theta_p)

    theta_t = math.pi * (1.0 - thresh_clamped)
    tx1 = cx + (r - 11.0) * math.cos(theta_t)
    ty1 = cy - (r - 11.0) * math.sin(theta_t)
    tx2 = cx + (r + 11.0) * math.cos(theta_t)
    ty2 = cy - (r + 11.0) * math.sin(theta_t)

    arc_color = "#DC2626" if is_at_risk else "#4F46E5"

    if prob_clamped <= 0.002:
        value_arc = ""
    elif prob_clamped >= 0.998:
        value_arc = (
            f'<path d="M {start_x:.2f} {start_y:.2f} A {r:.2f} {r:.2f} 0 0 1 {end_x:.2f} {end_y:.2f}" '
            f'fill="none" stroke="{arc_color}" stroke-width="11" stroke-linecap="round"/>'
        )
    else:
        value_arc = (
            f'<path d="M {start_x:.2f} {start_y:.2f} A {r:.2f} {r:.2f} 0 0 1 {px:.2f} {py:.2f}" '
            f'fill="none" stroke="{arc_color}" stroke-width="11" stroke-linecap="round"/>'
        )

    return (
        '<div class="retain-gauge-wrap">'
        f'<svg width="240" height="128" viewBox="0 0 240 128" role="img" '
        f'aria-label="Uninstall probability gauge: {prob_clamped:.1%} vs {thresh_clamped:.0%} threshold">'
        f'<path d="M {start_x:.2f} {start_y:.2f} A {r:.2f} {r:.2f} 0 0 1 {end_x:.2f} {end_y:.2f}" '
        'fill="none" stroke="#E4E4E7" stroke-width="11" stroke-linecap="round"/>'
        f'{value_arc}'
        f'<line x1="{tx1:.2f}" y1="{ty1:.2f}" x2="{tx2:.2f}" y2="{ty2:.2f}" '
        'stroke="#18181B" stroke-width="2.25" stroke-linecap="round"/>'
        f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" fill="#FFFFFF" stroke="{arc_color}" stroke-width="2.5"/>'
        f'<text x="{cx:.0f}" y="92" text-anchor="middle" font-family="Inter, sans-serif" '
        'font-size="11" font-weight="500" fill="#71717A">Threshold</text>'
        f'<text x="{cx:.0f}" y="111" text-anchor="middle" font-family="JetBrains Mono, monospace" '
        f'font-size="14" font-weight="600" fill="#18181B">{thresh_clamped:.0%}</text>'
        '</svg>'
        '</div>'
    )


def main() -> None:
    css = load_text_asset(STYLE_PATH)
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    logo_svg = load_text_asset(LOGO_PATH).strip() or (
        '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
        '<rect x="1" y="1" width="30" height="30" rx="8" fill="#FFFFFF" stroke="#E4E4E7" stroke-width="1.5"/>'
        '<circle cx="16" cy="16" r="6" stroke="#4F46E5" stroke-width="2"/></svg>'
    )

    model_error: str | None = None
    bundle: dict[str, Any] | None = None
    try:
        bundle = load_model_bundle(MODEL_PATH)
    except Exception as exc:
        model_error = str(exc)

    recommended_threshold = bundle["threshold"] if bundle else 0.50
    init_session_state(recommended_threshold)

    # Sidebar — Alert Settings
    with st.sidebar:
        render_html(
            f"""
            <div class="retain-sidebar-header">
              {ICONS["sliders"]}
              <span class="retain-sidebar-title">Alert Settings</span>
            </div>
            """,
            container=st.sidebar,
        )

        threshold = st.sidebar.slider(
            label="Alert Sensitivity Threshold",
            min_value=0.00,
            max_value=1.00,
            step=0.01,
            format="%.2f",
            key="alert_threshold",
            help="Users at or above this probability are flagged At Risk.",
        )

        render_html(
            f"""
            <div class="retain-threshold-readout">
              <span class="retain-threshold-label">Current Threshold</span>
              <span class="retain-threshold-value">{threshold:.0%}</span>
            </div>
            """,
            container=st.sidebar,
        )

        st.button(
            f"Reset to Recommended ({recommended_threshold:.0%})",
            on_click=reset_threshold,
            args=(recommended_threshold,),
            use_container_width=True,
        )

        render_html(
            """
            <div class="retain-sensitivity-copy">
              <p>Lower threshold — identifies more potentially at-risk users.</p>
              <p>Higher threshold — reduces unnecessary alerts.</p>
            </div>
            """,
            container=st.sidebar,
        )

    # Compact Header
    if bundle is not None:
        status_html = (
            '<div class="retain-model-status">'
            '<span class="retain-status-dot"></span>'
            '<span>Model loaded</span>'
            '</div>'
        )
    else:
        status_html = (
            '<div class="retain-model-status">'
            '<span class="retain-status-dot retain-status-dot--error"></span>'
            '<span>Model unavailable</span>'
            '</div>'
        )

    render_html(
        f"""
        <header class="retain-topbar">
          <div class="retain-brand">
            {logo_svg}
            <div class="retain-brand-text">
              <span class="retain-brand-name">Retain</span>
              <span class="retain-brand-subtitle">User Retention Intelligence</span>
            </div>
          </div>
          {status_html}
        </header>
        """
    )

    if model_error is not None or bundle is None:
        st.error(f"Unable to load the trained prediction model: {model_error}")
        st.stop()

    # Main Two-Column Workspace
    col_inputs, col_result = st.columns([1.08, 0.92], gap="large")

    with col_inputs:
        with st.container(border=False, key="card_inputs"):
            render_html(
                f"""
                <div class="retain-section-heading">{ICONS["activity"]}<span>User Behaviour</span></div>
                <div class="retain-section-desc">Pick a sample profile or enter user metrics below.</div>
                """
            )

            active_key = st.session_state["active_preset_key"]
            p_c1, p_c2, p_c3, p_c4 = st.columns([1.05, 1.0, 1.32, 0.72], gap="small")
            with p_c1:
                st.button(
                    "Engaged User",
                    type="primary" if active_key == "Engaged User" else "secondary",
                    on_click=apply_preset,
                    args=("Engaged User",),
                    use_container_width=True,
                )
            with p_c2:
                st.button(
                    "Average User",
                    type="primary" if active_key == "Average User" else "secondary",
                    on_click=apply_preset,
                    args=("Average User",),
                    use_container_width=True,
                )
            with p_c3:
                st.button(
                    "Disengaged User",
                    type="primary" if active_key == "Disengaged User" else "secondary",
                    on_click=apply_preset,
                    args=("Disengaged User",),
                    use_container_width=True,
                )
            with p_c4:
                st.button(
                    "Reset",
                    type="secondary",
                    on_click=reset_inputs,
                    use_container_width=True,
                )

            render_html('<div class="retain-divider"></div>')

            r1_c1, r1_c2 = st.columns(2, gap="medium")
            with r1_c1:
                st.number_input(
                    "Average Screen Time",
                    min_value=0.0,
                    max_value=120.0,
                    step=1.0,
                    format="%.1f",
                    key="input_average_screen_time",
                    on_change=mark_custom_input,
                    help="Daily engagement index (dataset range: 0–50).",
                )
            with r1_c2:
                st.number_input(
                    "Average Spent on App (INR)",
                    min_value=0.0,
                    max_value=10000.0,
                    step=10.0,
                    format="%.0f",
                    key="input_average_spent",
                    on_change=mark_custom_input,
                    help="Average spend in INR (dataset range: 0–998).",
                )

            r2_c1, r2_c2 = st.columns(2, gap="medium")
            with r2_c1:
                st.toggle(
                    "Left Review",
                    key="input_left_review",
                    on_change=mark_custom_input,
                    help="Off = No review (0), On = Submitted review (1).",
                )
            with r2_c2:
                st.slider(
                    "Ratings (0–10)",
                    min_value=0,
                    max_value=10,
                    step=1,
                    key="input_ratings",
                    on_change=mark_custom_input,
                    help="User satisfaction rating from 0 to 10.",
                )

            r3_c1, r3_c2 = st.columns(2, gap="medium")
            with r3_c1:
                st.number_input(
                    "New Password Requests",
                    min_value=0,
                    max_value=50,
                    step=1,
                    key="input_password_requests",
                    on_change=mark_custom_input,
                    help="Total password reset requests (dataset range: 1–15).",
                )
            with r3_c2:
                visited_val = st.number_input(
                    "Last Visited (Minutes)",
                    min_value=0,
                    max_value=100000,
                    step=60,
                    key="input_last_visited",
                    on_change=mark_custom_input,
                    help="Minutes since last visit (dataset range: 201–49,715).",
                )
                render_html(f'<div class="retain-duration-hint">{format_minutes_human(int(visited_val))}</div>')

    # Validate & Predict
    input_df, validation_error = build_feature_frame(bundle["features"])
    probability: float | None = None
    prediction_error: str | None = None

    if validation_error is None and input_df is not None:
        try:
            probs = bundle["model"].predict_proba(input_df)
            probability = float(probs[0, bundle["positive_index"]])
        except Exception as exc:
            prediction_error = f"Prediction failed: {exc}"

    with col_result:
        with st.container(border=False, key="card_result"):
            render_html(
                f"""
                <div class="retain-section-heading">{ICONS["shield"]}<span>Prediction Result</span></div>
                <div class="retain-section-desc">Uninstall likelihood and recommended product action.</div>
                """
            )

            if validation_error:
                st.error(validation_error)
            elif prediction_error or probability is None:
                st.error(prediction_error or "Unable to compute prediction probability.")
            else:
                label = "At Risk" if probability >= threshold else "Safe"
                is_at_risk = label == "At Risk"

                m_col, g_col = st.columns([0.85, 1.15], gap="small")
                with m_col:
                    st.metric(
                        label="Uninstall Probability",
                        value=f"{probability:.1%}",
                    )
                    render_html(
                        f'<div class="retain-threshold-note-inline">Alert threshold: <strong>{threshold:.0%}</strong></div>'
                    )
                with g_col:
                    render_html(build_gauge_svg(probability, threshold, is_at_risk))

                if is_at_risk:
                    st.error(
                        f"**At Risk** — Estimated probability ({probability:.1%}) is at or above the {threshold:.0%} threshold.\n\n"
                        "Consider reviewing this user's experience."
                    )
                else:
                    st.success(
                        f"**Safe** — The predicted probability ({probability:.1%}) is below the {threshold:.0%} threshold.\n\n"
                        "No immediate intervention required; continue standard monitoring."
                    )

    # Section 5 — Threshold Comparison ("Alert Sensitivity")
    render_html(
        f"""
        <div class="retain-subsection-bar">
          <div class="retain-subsection-title">{ICONS["layers"]}<span>Alert Sensitivity</span></div>
          <div class="retain-subsection-meta">Current user compared at 30%, 50%, and 70% thresholds</div>
        </div>
        """
    )

    if probability is not None:
        panels_html = []
        for row in THRESHOLD_OPTIONS:
            t_val = row["threshold"]
            is_rec = math.isclose(t_val, recommended_threshold, abs_tol=1e-4)
            t_label = "At Risk" if probability >= t_val else "Safe"
            card_cls = "retain-threshold-card retain-threshold-card--recommended" if is_rec else "retain-threshold-card"
            badge_cls = "retain-status-badge retain-status-badge--risk" if t_label == "At Risk" else "retain-status-badge retain-status-badge--safe"
            rec_pill = '<span class="retain-rec-pill">Recommended</span>' if is_rec else ""

            panels_html.append(
                f'<div class="{card_cls}">'
                '<div class="retain-threshold-card-top">'
                f'<span class="retain-threshold-pct">{t_val:.0%} Threshold</span>'
                f'{rec_pill}'
                '</div>'
                f'<div class="{badge_cls}">{t_label}</div>'
                f'<div class="retain-threshold-note">{row["note"]}</div>'
                '</div>'
            )

        render_html(f'<div class="retain-threshold-grid">{"".join(panels_html)}</div>')

    # Expandable About the Model section
    with st.expander("About the Model"):
        render_html(
            """
            <div class="retain-about-grid">
              <div class="retain-about-block">
                <h4>Pipeline &amp; Training</h4>
                <ul>
                  <li><strong>Algorithm:</strong> Scikit-Learn Logistic Regression (<code>C=0.01</code>, <code>solver="liblinear"</code>).</li>
                  <li><strong>Preprocessing:</strong> Median imputation (<code>SimpleImputer</code>) and z-score scaling (<code>StandardScaler</code>).</li>
                  <li><strong>Recommended Threshold:</strong> 0.50 (selected from 0.30, 0.50, and 0.70 candidates).</li>
                </ul>
              </div>
              <div class="retain-about-block">
                <h4>Dataset</h4>
                <ul>
                  <li><strong>Source:</strong> Kaggle App User Segmentation and Uninstall Behavior dataset (999 unique users).</li>
                  <li><strong>Features:</strong> Screen time, app spending (INR), review status, ratings, password requests, and last visited minutes.</li>
                  <li><strong>Split:</strong> Stratified 60% train / 20% validation / 20% test.</li>
                </ul>
              </div>
            </div>
            <div class="retain-limitation-box">
              <strong>Dataset &amp; Scope Limitation:</strong> Trained on the Kaggle dataset
              (<code>userbehaviour.csv</code>), which differs in feature schema from the original Case Study 86
              specification and records point-in-time installation status. A future 30-day prediction window
              and measurement timing relative to uninstallation are not established, so these results cannot
              establish prospective 30-day churn prediction performance. A "Safe" classification is below the
              alert threshold, not a guarantee the user will stay installed.
            </div>
            """
        )


if __name__ == "__main__":
    main()
