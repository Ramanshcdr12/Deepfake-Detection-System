import os
import json
import sys
import tempfile
import time

import numpy as np
import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image

# Ensure the root directory is in the path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.preprocess import FaceExtractor
from models.cnn_model import DeepfakeClassifier
from utils.grad_cam import get_grad_cam_image


st.set_page_config(
    page_title="Deepfake Detection System",
    layout="wide",
    page_icon="🛡️",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_model():
    """Load the trained model with the same architecture used during training."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights_path = "models/weights/best_model_fake_recall.pth"
    compatibility_path = "models/weights/best_model_bce.pth"
    fallback_path = "models/weights/efficientnet_b4_deepfake.pth"
    notices = []

    fake_positive_metadata = False
    threshold_path = "models/metrics/best_threshold.json"
    model_config = {
        "backbone": "efficientnet_b4",
        "hidden_dim": 512,
        "dropout_head": 0.35,
        "dropout_mid": 0.3,
    }
    if os.path.exists(threshold_path):
        try:
            with open(threshold_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            fake_positive_metadata = metadata.get("label_mapping", {}).get("FAKE") == 1
            model_config["backbone"] = metadata.get("backbone", model_config["backbone"])
            model_config["hidden_dim"] = int(metadata.get("hidden_dim", model_config["hidden_dim"]))
            model_config["dropout_head"] = float(metadata.get("dropout_head", model_config["dropout_head"]))
            model_config["dropout_mid"] = float(metadata.get("dropout_mid", model_config["dropout_mid"]))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            fake_positive_metadata = False

    model = DeepfakeClassifier(
        model_name=model_config["backbone"],
        pretrained=False,
        num_classes=1,
        hidden_dim=model_config["hidden_dim"],
        dropout_head=model_config["dropout_head"],
        dropout_mid=model_config["dropout_mid"],
    )

    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
    elif os.path.exists(compatibility_path):
        if fake_positive_metadata:
            model.load_state_dict(torch.load(compatibility_path, map_location=device))
        else:
            notices.append(
                "Existing best_model_bce.pth uses the old REAL-positive mapping. Retrain to create best_model_fake_recall.pth."
            )
    elif os.path.exists(fallback_path):
        state_dict = torch.load(fallback_path, map_location=device)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError:
            notices.append(
                "Legacy multi-class demo weights were found, so the app is using an untrained one-class model for the interface demo."
            )
    else:
        notices.append(
            "Model weights were not found, so predictions will use an untrained model until weights are added."
        )

    model.to(device)
    model.eval()
    return model, device, notices


@st.cache_resource
def load_decision_config():
    threshold_path = "models/metrics/best_threshold.json"
    if os.path.exists(threshold_path):
        try:
            with open(threshold_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            tuned_threshold = float(metadata.get("threshold", 0.5))
            return max(0.65, tuned_threshold), float(metadata.get("temperature", 1.0))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return 0.65, 1.0


@st.cache_resource
def load_extractor():
    return FaceExtractor()


def inject_styles():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

            :root {
                --bg: #050816;
                --panel: rgba(10, 16, 38, 0.72);
                --panel-strong: rgba(15, 23, 52, 0.9);
                --border: rgba(129, 140, 248, 0.22);
                --text: #ecf2ff;
                --muted: #9fb2d9;
                --blue: #4da3ff;
                --purple: #8b5cf6;
                --cyan: #3ee7ff;
                --green: #22c55e;
                --red: #ef4444;
                --shadow: 0 24px 80px rgba(8, 12, 30, 0.55);
            }

            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(77, 163, 255, 0.18), transparent 25%),
                    radial-gradient(circle at top right, rgba(139, 92, 246, 0.16), transparent 24%),
                    linear-gradient(180deg, #030712 0%, #050816 45%, #060a1b 100%);
                color: var(--text);
                font-family: "Space Grotesk", "Segoe UI", sans-serif;
            }

            .block-container {
                max-width: 1180px;
                padding-top: 1.4rem;
                padding-bottom: 2rem;
            }

            [data-testid="stHeader"] {
                background: rgba(3, 7, 18, 0.3);
            }

            [data-testid="stToolbar"] {
                visibility: hidden;
                height: 0;
                position: fixed;
            }

            [data-testid="stSidebar"] {
                display: none;
            }

            h1, h2, h3, h4, p, label, span, div {
                color: var(--text);
            }

            .app-shell {
                position: relative;
                overflow: hidden;
            }

            .backdrop-orb {
                position: absolute;
                border-radius: 999px;
                filter: blur(18px);
                opacity: 0.28;
                z-index: 0;
            }

            .orb-one {
                top: 4rem;
                right: -4rem;
                width: 16rem;
                height: 16rem;
                background: linear-gradient(135deg, rgba(77, 163, 255, 0.95), rgba(62, 231, 255, 0.2));
            }

            .orb-two {
                top: 18rem;
                left: -6rem;
                width: 14rem;
                height: 14rem;
                background: linear-gradient(135deg, rgba(139, 92, 246, 0.7), rgba(77, 163, 255, 0.2));
            }

            .nav-card,
            .hero-card,
            .glass-card,
            .footer-card,
            .result-card {
                position: relative;
                z-index: 1;
                background: linear-gradient(180deg, rgba(10, 16, 38, 0.82), rgba(7, 11, 25, 0.72));
                border: 1px solid var(--border);
                border-radius: 28px;
                backdrop-filter: blur(18px);
                box-shadow: var(--shadow);
            }

            .nav-card,
            .footer-card {
                padding: 1rem 1.25rem;
            }

            .hero-card,
            .glass-card,
            .result-card {
                padding: 1.5rem;
            }

            .nav-wrap {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
            }

            .brand {
                display: flex;
                align-items: center;
                gap: 0.9rem;
            }

            .brand-mark {
                width: 2.8rem;
                height: 2.8rem;
                border-radius: 18px;
                display: grid;
                place-items: center;
                background: linear-gradient(135deg, rgba(77, 163, 255, 0.32), rgba(139, 92, 246, 0.24));
                border: 1px solid rgba(120, 157, 255, 0.22);
                box-shadow: 0 0 28px rgba(77, 163, 255, 0.18);
                font-size: 1.1rem;
            }

            .brand-copy h1 {
                margin: 0;
                font-size: 1rem;
                font-weight: 700;
                letter-spacing: 0.02em;
            }

            .brand-copy p,
            .hero-subtitle,
            .stat-copy,
            .section-copy,
            .footer-copy,
            .notice-text,
            .preview-label {
                margin: 0;
                color: var(--muted);
            }

            .badge {
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                padding: 0.45rem 0.8rem;
                border-radius: 999px;
                font-size: 0.82rem;
                background: rgba(77, 163, 255, 0.12);
                border: 1px solid rgba(77, 163, 255, 0.22);
            }

            .hero-card {
                padding: 2.1rem;
                overflow: hidden;
            }

            .hero-grid {
                display: grid;
                grid-template-columns: 1.5fr 1fr;
                gap: 1.4rem;
                align-items: center;
            }

            .hero-title {
                margin: 0.8rem 0 0.9rem;
                font-size: clamp(2.2rem, 5vw, 4.4rem);
                line-height: 0.98;
                font-weight: 700;
                letter-spacing: -0.04em;
            }

            .gradient-text {
                background: linear-gradient(135deg, #ffffff 10%, #97dcff 45%, #b794ff 90%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }

            .hero-subtitle {
                font-size: 1.04rem;
                line-height: 1.75;
                max-width: 40rem;
            }

            .hero-stats {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.9rem;
                margin-top: 1.5rem;
            }

            .stat-card {
                padding: 1rem;
                border-radius: 22px;
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.06);
                transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
            }

            .stat-card:hover {
                transform: translateY(-2px);
                border-color: rgba(77, 163, 255, 0.3);
                box-shadow: 0 16px 36px rgba(0, 0, 0, 0.18);
            }

            .stat-value {
                font-size: 1.35rem;
                font-weight: 700;
                margin-bottom: 0.25rem;
            }

            .hero-side {
                padding: 1.3rem;
                border-radius: 24px;
                background: linear-gradient(160deg, rgba(12, 23, 56, 0.88), rgba(9, 13, 29, 0.7));
                border: 1px solid rgba(160, 174, 255, 0.14);
            }

            .radar-ring {
                width: 12rem;
                height: 12rem;
                margin: 0 auto 1.25rem;
                border-radius: 999px;
                background:
                    radial-gradient(circle at center, rgba(62, 231, 255, 0.18) 0%, rgba(62, 231, 255, 0.02) 40%, transparent 41%),
                    radial-gradient(circle at center, transparent 53%, rgba(139, 92, 246, 0.14) 54%, transparent 60%),
                    linear-gradient(135deg, rgba(77, 163, 255, 0.34), rgba(139, 92, 246, 0.24));
                border: 1px solid rgba(129, 140, 248, 0.25);
                box-shadow: inset 0 0 42px rgba(77, 163, 255, 0.16), 0 0 30px rgba(77, 163, 255, 0.14);
                animation: pulseRing 4s ease-in-out infinite;
            }

            @keyframes pulseRing {
                0%, 100% { transform: scale(1); box-shadow: inset 0 0 42px rgba(77, 163, 255, 0.16), 0 0 30px rgba(77, 163, 255, 0.12); }
                50% { transform: scale(1.035); box-shadow: inset 0 0 46px rgba(77, 163, 255, 0.2), 0 0 44px rgba(139, 92, 246, 0.16); }
            }

            .eyebrow {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                font-size: 0.84rem;
                color: #dce7ff;
                letter-spacing: 0.06em;
                text-transform: uppercase;
            }

            .eyebrow::before {
                content: "";
                display: inline-block;
                width: 0.6rem;
                height: 0.6rem;
                border-radius: 999px;
                background: linear-gradient(135deg, var(--cyan), var(--purple));
                box-shadow: 0 0 16px rgba(77, 163, 255, 0.6);
            }

            .section-heading {
                margin-bottom: 1rem;
            }

            .section-title {
                margin: 0 0 0.35rem;
                font-size: 1.35rem;
                font-weight: 700;
            }

            .section-copy {
                line-height: 1.7;
            }

            .notice-card {
                padding: 1rem 1.1rem;
                border-radius: 20px;
                background: rgba(245, 158, 11, 0.1);
                border: 1px solid rgba(245, 158, 11, 0.18);
                margin-bottom: 1rem;
            }

            .notice-title {
                margin: 0 0 0.25rem;
                color: #ffdca8;
                font-weight: 600;
            }

            [data-testid="stRadio"] > div {
                gap: 0.75rem;
                background: rgba(255, 255, 255, 0.02);
                padding: 0.35rem;
                border-radius: 999px;
                border: 1px solid rgba(255, 255, 255, 0.06);
                width: fit-content;
            }

            [data-testid="stRadio"] label {
                background: transparent;
                border-radius: 999px;
                padding: 0.55rem 0.95rem;
                transition: all 180ms ease;
            }

            [data-testid="stFileUploader"] {
                padding: 1rem;
                border-radius: 24px;
                background: rgba(255, 255, 255, 0.02);
                border: 1px dashed rgba(129, 140, 248, 0.28);
            }

            [data-testid="stFileUploader"]:hover {
                border-color: rgba(77, 163, 255, 0.46);
                box-shadow: inset 0 0 0 1px rgba(77, 163, 255, 0.08), 0 0 24px rgba(77, 163, 255, 0.08);
            }

            [data-testid="stFileUploaderDropzone"] {
                background: linear-gradient(180deg, rgba(12, 18, 42, 0.85), rgba(8, 12, 27, 0.9));
                border: 1px dashed rgba(139, 92, 246, 0.25);
                border-radius: 20px;
                min-height: 220px;
                transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
            }

            [data-testid="stFileUploaderDropzone"]:hover {
                transform: translateY(-2px);
                border-color: rgba(77, 163, 255, 0.42);
                box-shadow: 0 18px 40px rgba(6, 12, 30, 0.36);
            }

            [data-testid="stFileUploaderDropzoneInstructions"] span,
            [data-testid="stFileUploaderDropzoneInstructions"] small {
                color: var(--muted);
            }

            .preview-frame {
                border-radius: 24px;
                padding: 0.85rem;
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid rgba(255, 255, 255, 0.06);
            }

            .preview-label {
                font-size: 0.9rem;
                margin-bottom: 0.65rem;
            }

            [data-testid="stImage"],
            [data-testid="stVideo"] {
                border-radius: 18px;
                overflow: hidden;
                border: 1px solid rgba(255, 255, 255, 0.06);
            }

            .action-hint {
                margin-top: 0.95rem;
                display: flex;
                gap: 0.65rem;
                flex-wrap: wrap;
            }

            .chip {
                padding: 0.48rem 0.75rem;
                border-radius: 999px;
                background: rgba(255, 255, 255, 0.04);
                border: 1px solid rgba(255, 255, 255, 0.06);
                color: var(--muted);
                font-size: 0.84rem;
            }

            div[data-testid="stButton"] > button {
                width: 100%;
                min-height: 3.25rem;
                border-radius: 18px;
                border: 1px solid rgba(109, 140, 255, 0.22);
                color: white;
                font-weight: 700;
                background: linear-gradient(135deg, rgba(55, 137, 255, 0.96), rgba(123, 92, 255, 0.92));
                box-shadow: 0 18px 36px rgba(59, 130, 246, 0.22);
                transition: transform 180ms ease, box-shadow 180ms ease, filter 180ms ease;
            }

            div[data-testid="stButton"] > button:hover {
                transform: translateY(-2px);
                box-shadow: 0 24px 44px rgba(99, 102, 241, 0.28);
                filter: brightness(1.06);
            }

            div[data-testid="stButton"] > button:focus {
                outline: none;
                box-shadow: 0 0 0 0.18rem rgba(77, 163, 255, 0.2), 0 18px 36px rgba(59, 130, 246, 0.22);
            }

            .loader-shell {
                display: flex;
                align-items: center;
                gap: 1rem;
                padding: 1.1rem 1.2rem;
                border-radius: 22px;
                margin-top: 1rem;
                background: rgba(77, 163, 255, 0.08);
                border: 1px solid rgba(77, 163, 255, 0.16);
            }

            .loader-dot {
                width: 2.8rem;
                height: 2.8rem;
                border-radius: 999px;
                border: 3px solid rgba(77, 163, 255, 0.16);
                border-top-color: var(--cyan);
                animation: spin 1s linear infinite;
                box-shadow: 0 0 26px rgba(77, 163, 255, 0.18);
            }

            @keyframes spin {
                to { transform: rotate(360deg); }
            }

            .loader-title {
                margin: 0 0 0.15rem;
                font-weight: 700;
            }

            .loader-copy {
                margin: 0;
                color: var(--muted);
            }

            .result-grid {
                display: grid;
                grid-template-columns: 1.15fr 0.85fr;
                gap: 1.2rem;
            }

            .result-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.5rem 0.85rem;
                border-radius: 999px;
                font-size: 0.9rem;
                font-weight: 600;
            }

            .pill-real {
                color: #b7ffd0;
                background: rgba(34, 197, 94, 0.12);
                border: 1px solid rgba(34, 197, 94, 0.2);
            }

            .pill-fake {
                color: #ffc5c5;
                background: rgba(239, 68, 68, 0.12);
                border: 1px solid rgba(239, 68, 68, 0.2);
            }

            .result-headline {
                margin: 0.8rem 0 0.35rem;
                font-size: clamp(1.8rem, 3vw, 2.9rem);
                font-weight: 700;
                letter-spacing: -0.03em;
            }

            .result-copy {
                margin: 0;
                color: var(--muted);
                line-height: 1.7;
            }

            .metric-panel {
                padding: 1rem;
                border-radius: 22px;
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.06);
            }

            .metric-label {
                color: var(--muted);
                font-size: 0.86rem;
                margin-bottom: 0.3rem;
            }

            .metric-value {
                font-size: 2rem;
                font-weight: 700;
                margin-bottom: 0.8rem;
            }

            .progress-rail {
                position: relative;
                width: 100%;
                height: 0.85rem;
                border-radius: 999px;
                overflow: hidden;
                background: rgba(255, 255, 255, 0.06);
                border: 1px solid rgba(255, 255, 255, 0.05);
            }

            .progress-fill {
                height: 100%;
                border-radius: inherit;
                box-shadow: 0 0 28px rgba(77, 163, 255, 0.3);
            }

            .sub-metrics {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.8rem;
                margin-top: 1rem;
            }

            .sub-card {
                padding: 0.95rem;
                border-radius: 18px;
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.05);
            }

            .sub-card strong {
                display: block;
                margin-bottom: 0.25rem;
                font-size: 1.05rem;
            }

            .sub-card span {
                color: var(--muted);
                font-size: 0.84rem;
            }

            [data-testid="stProgressBar"] {
                margin-top: 0.75rem;
            }

            [data-testid="stProgressBar"] > div > div {
                background-color: rgba(255, 255, 255, 0.06);
            }

            [data-testid="stProgressBar"] > div > div > div > div {
                background: linear-gradient(90deg, #38bdf8, #8b5cf6);
            }

            .footer-card {
                margin-top: 1.1rem;
                text-align: center;
            }

            .footer-title {
                margin: 0 0 0.25rem;
                font-size: 1rem;
                font-weight: 600;
            }

            .footer-copy {
                font-size: 0.92rem;
                line-height: 1.7;
            }

            @media (max-width: 900px) {
                .hero-grid,
                .result-grid {
                    grid-template-columns: 1fr;
                }

                .hero-stats {
                    grid-template-columns: 1fr;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_navbar():
    st.markdown(
        """
        <div class="nav-card">
            <div class="nav-wrap">
                <div class="brand">
                    <div class="brand-mark">AI</div>
                    <div class="brand-copy">
                        <h1>Deepfake Detection</h1>
                        <p>Startup-grade forensic intelligence dashboard</p>
                    </div>
                </div>
                <div class="badge">Secure AI Screening</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-grid">
                <div>
                    <div class="eyebrow">AI Media Integrity</div>
                    <h2 class="hero-title">
                        <span class="gradient-text">Deepfake Detection System</span>
                    </h2>
                    <p class="hero-subtitle">
                        Detect fake media using AI with high accuracy. Upload suspicious images or videos,
                        preview the content instantly, and review a clean confidence-based result with
                        explainable model feedback.
                    </p>
                    <div class="hero-stats">
                        <div class="stat-card">
                            <div class="stat-value">Image + Video</div>
                            <p class="stat-copy">Analyze both media types in one streamlined workflow.</p>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">Grad-CAM</div>
                            <p class="stat-copy">Interpret visual attention to understand model focus.</p>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">Face Extraction</div>
                            <p class="stat-copy">Robust preprocessing with MTCNN for cleaner inference.</p>
                        </div>
                    </div>
                </div>
                <div class="hero-side">
                    <div class="radar-ring"></div>
                    <div class="badge">Cybersecurity-grade AI review</div>
                    <div style="height: 0.9rem;"></div>
                    <p class="hero-subtitle" style="font-size: 0.98rem;">
                        Built for live demos, student projects, and rapid prototype validation with a premium dark interface.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notices(notices):
    for notice in notices:
        st.markdown(
            f"""
            <div class="notice-card">
                <p class="notice-title">Model Notice</p>
                <p class="notice-text">{notice}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_upload_intro():
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-heading">
                <p class="eyebrow">Upload & Analyze</p>
                <h3 class="section-title">Media Forensics Console</h3>
                <p class="section-copy">
                    Drag and drop a file, preview the uploaded media, then run the detector to generate a confidence-based verdict.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_preview_header(title, description):
    st.markdown(
        f"""
        <div class="preview-frame">
            <p class="preview-label">{title}</p>
            <p class="section-copy" style="font-size: 0.92rem; margin-bottom: 0.8rem;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_loading_state(message):
    st.markdown(
        f"""
        <div class="loader-shell">
            <div class="loader-dot"></div>
            <div>
                <p class="loader-title">Analyzing Media</p>
                <p class="loader-copy">{message}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_section(label, confidence, probability, summary_copy, media_meta, threshold=0.5):
    is_real = label == "REAL"
    pill_class = "pill-real" if is_real else "pill-fake"
    progress_color = "linear-gradient(90deg, #22c55e, #86efac)" if is_real else "linear-gradient(90deg, #ef4444, #fb7185)"

    st.markdown(
        f"""
        <div class="section-heading" style="margin-top: 1rem;">
            <p class="eyebrow">Result</p>
            <h3 class="section-title">Detection Outcome</h3>
            <p class="section-copy">
                AI prediction and confidence visualization generated from the current upload.
            </p>
        </div>
        <div class="result-card">
            <div class="result-grid">
                <div>
                    <div class="result-pill {pill_class}">{label}</div>
                    <h4 class="result-headline">{label} Media Detected</h4>
                    <p class="result-copy">{summary_copy}</p>
                    <div class="sub-metrics">
                        <div class="sub-card">
                            <strong>{media_meta}</strong>
                            <span>Inference context</span>
                        </div>
                        <div class="sub-card">
                            <strong>{probability:.2f}%</strong>
                            <span>Fake probability</span>
                        </div>
                    </div>
                </div>
                <div class="metric-panel">
                    <div class="metric-label">Confidence Score</div>
                    <div class="metric-value">{confidence:.2f}%</div>
                    <div class="progress-rail">
                        <div class="progress-fill" style="width: {confidence:.2f}%; background: {progress_color};"></div>
                    </div>
                    <div class="sub-metrics">
                        <div class="sub-card">
                            <strong>{label}</strong>
                            <span>Predicted class</span>
                        </div>
                        <div class="sub-card">
                            <strong>{threshold:.3f}</strong>
                            <span>Decision threshold</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        """
        <div class="footer-card">
            <p class="footer-title">Deepfake Detection System</p>
            <p class="footer-copy">
                Premium AI-powered media verification interface built for accurate analysis, clean communication,
                and polished demo-ready presentation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def process_image(image_pil, extractor, transform):
    """Extract face and transform it for the model."""
    face_pil = extractor.extract_face_from_image(image_pil)
    if face_pil is None:
        return None, None

    input_tensor = transform(face_pil).unsqueeze(0)
    return face_pil, input_tensor


def analyze_image(model, device, extractor, transform, image, threshold, temperature):
    face_pil, input_tensor = process_image(image, extractor, transform)
    if face_pil is None:
        return {"error": "No face detected in the image. Please upload a clearer frontal face image."}

    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        output = model(input_tensor)
        probability = torch.sigmoid(output / max(temperature, 1e-3)).item()

    pred_class = 1 if probability >= threshold else 0
    confidence = (probability if pred_class == 1 else (1.0 - probability)) * 100
    label = "FAKE" if pred_class == 1 else "REAL"

    result = {
        "label": label,
        "confidence": confidence,
        "probability": probability * 100,
        "threshold": threshold,
        "face_pil": face_pil,
        "input_tensor": input_tensor.cpu(),
        "summary": (
            "The uploaded image stayed below the tuned fake-risk threshold."
            if label == "REAL"
            else "The uploaded image crossed the tuned fake-risk threshold and was classified as suspicious."
        ),
        "meta": "Single-image analysis",
    }
    return result


def analyze_video(model, device, extractor, transform, uploaded_file, frames_to_process, threshold, temperature):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_file.write(uploaded_file.read())
    temp_file.flush()

    try:
        faces = extractor.process_video(temp_file.name, num_frames=frames_to_process)
        if len(faces) == 0:
            return {"error": "No faces were detected in the uploaded video. Try a clearer clip with a visible face."}

        tensor_faces = [transform(face) for face in faces]
        video_tensor = torch.stack(tensor_faces).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model.forward_video(video_tensor)
            probability = torch.sigmoid(output / max(temperature, 1e-3)).item()

        pred_class = 1 if probability >= threshold else 0
        confidence = (probability if pred_class == 1 else (1.0 - probability)) * 100
        label = "FAKE" if pred_class == 1 else "REAL"

        result = {
            "label": label,
            "confidence": confidence,
            "probability": probability * 100,
            "threshold": threshold,
            "face_pil": faces[0],
            "input_tensor": tensor_faces[0].unsqueeze(0).cpu(),
            "summary": (
                "The sampled frames stayed below the tuned fake-risk threshold."
                if label == "REAL"
                else "Across the sampled frames, the model crossed the tuned fake-risk threshold."
            ),
            "meta": f"{len(faces)} frames analyzed",
            "temp_path": temp_file.name,
        }
        return result
    finally:
        try:
            temp_file.close()
        except OSError:
            pass


def render_explainability(face_pil, input_tensor, model, title_suffix):
    st.markdown(
        """
        <div class="section-heading" style="margin-top: 1rem;">
            <p class="eyebrow">Explainability</p>
            <h3 class="section-title">Grad-CAM Focus Map</h3>
            <p class="section-copy">
                Visual explanation of the face regions that influenced the model during inference.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        face_np_resized = np.array(face_pil.resize((224, 224)))
        grad_cam_img, _ = get_grad_cam_image(model, input_tensor, face_np_resized)

        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown('<div class="preview-frame"><p class="preview-label">Detected Face</p></div>', unsafe_allow_html=True)
            st.image(face_pil.resize((224, 224)), use_container_width=True)
        with col2:
            st.markdown(
                f'<div class="preview-frame"><p class="preview-label">Grad-CAM {title_suffix}</p></div>',
                unsafe_allow_html=True,
            )
            st.image(grad_cam_img, use_container_width=True)
    except Exception as exc:
        st.warning(f"Grad-CAM could not be generated for this sample. {exc}")


def main():
    inject_styles()

    st.markdown('<div class="app-shell"><div class="backdrop-orb orb-one"></div><div class="backdrop-orb orb-two"></div></div>', unsafe_allow_html=True)

    render_navbar()
    st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)
    render_hero()
    st.markdown('<div style="height: 1.2rem;"></div>', unsafe_allow_html=True)

    model, device, notices = load_model()
    threshold, temperature = load_decision_config()
    extractor = load_extractor()

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    if notices:
        render_notices(notices)

    upload_col, side_col = st.columns([1.35, 0.65], gap="large")

    with upload_col:
        render_upload_intro()

        media_type = st.radio("Media Type", ("Image", "Video"), horizontal=True, label_visibility="collapsed")

        if media_type == "Image":
            uploaded_file = st.file_uploader(
                "Upload an image",
                type=["jpg", "jpeg", "png"],
                help="Supported formats: JPG, JPEG, PNG",
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload a video",
                type=["mp4", "avi"],
                help="Supported formats: MP4, AVI",
            )

        st.markdown(
            """
            <div class="action-hint">
                <div class="chip">Drag and drop supported</div>
                <div class="chip">High-contrast dark workspace</div>
                <div class="chip">Responsive presentation-ready UI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        result = None

        if media_type == "Image" and uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)
            render_preview_header("Uploaded Preview", "Inspect the image before running the model.")
            st.image(image, use_container_width=True)

            st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)
            if st.button("Analyze Image", type="primary", use_container_width=True):
                render_loading_state("Extracting the face and generating an image-level authenticity prediction.")
                time.sleep(0.35)
                result = analyze_image(model, device, extractor, transform, image, threshold, temperature)

        elif media_type == "Video" and uploaded_file is not None:
            frames_to_process = st.slider("Frames to analyze", min_value=5, max_value=30, value=12)
            temp_preview = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            temp_preview.write(uploaded_file.getvalue())
            temp_preview.flush()

            st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)
            render_preview_header("Uploaded Preview", "Review the clip and choose how many frames to sample for inference.")
            st.video(temp_preview.name)

            st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)
            if st.button("Analyze Video", type="primary", use_container_width=True):
                render_loading_state("Sampling frames, extracting faces, and aggregating a video-level prediction.")
                time.sleep(0.35)
                result = analyze_video(
                    model,
                    device,
                    extractor,
                    transform,
                    uploaded_file,
                    frames_to_process,
                    threshold,
                    temperature,
                )

    with side_col:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-heading">
                    <p class="eyebrow">Workflow</p>
                    <h3 class="section-title">How It Works</h3>
                    <p class="section-copy">
                        Upload media, let the pipeline isolate valid faces, then review the authenticity score and visual explanation.
                    </p>
                </div>
                <div class="sub-metrics">
                    <div class="sub-card">
                        <strong>1. Upload</strong>
                        <span>Select image or video media.</span>
                    </div>
                    <div class="sub-card">
                        <strong>2. Extract</strong>
                        <span>MTCNN isolates facial regions.</span>
                    </div>
                    <div class="sub-card">
                        <strong>3. Infer</strong>
                        <span>EfficientNet estimates authenticity.</span>
                    </div>
                    <div class="sub-card">
                        <strong>4. Explain</strong>
                        <span>Grad-CAM reveals focus areas.</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if "result" not in st.session_state:
        st.session_state.result = None

    if result is not None:
        st.session_state.result = result

    if st.session_state.result is not None:
        stored_result = st.session_state.result
        if "error" in stored_result:
            st.error(stored_result["error"])
        else:
            render_result_section(
                stored_result["label"],
                stored_result["confidence"],
                stored_result["probability"],
                stored_result["summary"],
                stored_result["meta"],
                stored_result.get("threshold", threshold),
            )
            render_explainability(
                stored_result["face_pil"],
                stored_result["input_tensor"],
                model,
                "(attention heatmap)",
            )

    render_footer()


if __name__ == "__main__":
    main()
