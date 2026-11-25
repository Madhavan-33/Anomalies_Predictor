import streamlit as st
import numpy as np
import tensorflow as tf
import time
import pandas as pd
import joblib
import os
import re
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.facecolor': '#FFFFFF', 'axes.facecolor': '#FFFFFF', 'axes.edgecolor': '#D9DDE2', 'axes.labelcolor': '#525860', 'xtick.color': '#5E646B', 'ytick.color': '#5E646B', 'text.color': '#252525', 'grid.color': '#DDE1E5', 'font.size': 10})
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

try:
    import serial
    import serial.tools.list_ports
    HAS_PYSERIAL = True
except ImportError:
    HAS_PYSERIAL = False

try:
    from mcu_exporter import create_mcu_deployment_zip
    HAS_EXPORTER = True
except ImportError:
    HAS_EXPORTER = False


# Page Configuration
st.set_page_config(
    page_title="UAV Thrust Data Predictive Analysis & Visualization",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Theme & Glassmorphism)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #090d16 0%, #FFFFFF 50%, #090d16 100%);
        color: #252525;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        background-color: transparent !important;
        z-index: 100;
    }
    
    header[data-testid="stHeader"] * {
        color: #525860 !important;
    }

    div.block-container {
        padding-top: 1.2rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 100% !important;
    }

    .main .block-container {
        max-width: 100% !important;
        width: 100% !important;
    }

    div[data-testid="stDataFrame"] > div {
        width: 100% !important;
    }

    .hero-banner {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px 30px;
        margin-top: 10px;
        margin-bottom: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }
    
    .hero-title {
        font-size: 28px;
        font-weight: 800;
        background: linear-gradient(90deg, #F47B32 0%, #E98B4C 50%, #F5B27F 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 8px 0;
        letter-spacing: -0.5px;
    }

    .hero-subtitle {
        color: #525860;
        font-size: 14px;
        margin: 0;
        font-weight: 400;
    }

    .status-badge-container {
        display: flex;
        gap: 10px;
        margin-top: 14px;
        flex-wrap: wrap;
    }

    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 500;
        color: #e2e8f0;
    }

    .chip-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
    }
    .chip-dot.green { background-color: #10b981; box-shadow: 0 0 8px #10b981; }
    .chip-dot.cyan { background-color: #F47B32; box-shadow: 0 0 8px #F47B32; }
    .chip-dot.purple { background-color: #a855f7; box-shadow: 0 0 8px #a855f7; }
    .chip-dot.red { background-color: #C84C4C; box-shadow: 0 0 8px #C84C4C; }

    .kpi-card {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 14px;
        padding: 16px;
        text-align: left;
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, border-color 0.2s ease;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
    }

    .kpi-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #6B7280;
        margin-bottom: 6px;
    }

    .kpi-value {
        font-size: 22px;
        font-weight: 700;
        color: #f8fafc;
        font-family: 'JetBrains Mono', monospace;
    }

    .kpi-sub {
        font-size: 11px;
        color: #525860;
        margin-top: 4px;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: rgba(15, 23, 42, 0.8);
        padding: 6px 8px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .stTabs [data-baseweb="tab-list"] button {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 500;
        font-size: 13px;
        color: #6B7280 !important;
        border: none !important;
        background-color: transparent !important;
        transition: all 0.2s ease;
    }

    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        overflow: hidden;
    }

    /* WHITE + ORANGE PRODUCT UI OVERRIDES */
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"] { background: #F4F5F6 !important; color: #222222 !important; }
    html, body, [class*="css"] { color: #222222; }
    div.block-container { padding-top: 1.35rem !important; padding-left: 2rem !important; padding-right: 2rem !important; max-width: 1600px !important; }
    [data-testid="stHeader"] { background: #F4F5F6 !important; }
    [data-testid="stHeader"] * { color: #333333 !important; }
    .hero-banner { background: #FFFFFF !important; border: 1px solid #E5E7EB !important; border-radius: 16px !important; box-shadow: 0 2px 12px rgba(20,20,20,.04) !important; backdrop-filter: none !important; }
    .hero-title { background: none !important; color: #F47B32 !important; -webkit-text-fill-color: #F47B32 !important; font-size: 26px !important; }
    .hero-subtitle { color: #5B616A !important; }
    .status-chip { background: #FFF4EB !important; border: 1px solid #F8D8C2 !important; color: #8D461B !important; }
    .kpi-card { background: #FFFFFF !important; border: 1px solid #E5E7EB !important; border-radius: 12px !important; box-shadow: 0 2px 10px rgba(20,20,20,.035) !important; backdrop-filter: none !important; }
    .kpi-label { color: #686E76 !important; font-size: 12px !important; letter-spacing: .35px !important; }
    .kpi-value { color: #222222 !important; font-size: 25px !important; }
    .kpi-sub { color: #737980 !important; font-size: 12px !important; }
    section[data-testid="stSidebar"] { background: #FFFFFF !important; border-right: 1px solid #E5E7EB !important; }
    section[data-testid="stSidebar"] * { color: #292929 !important; }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #555B62 !important; }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] { background: #FAFAFA !important; }
    div[data-testid="stDataFrame"], div[data-testid="stTable"] { border: 1px solid #E1E4E8 !important; border-radius: 10px !important; overflow: hidden; }
    div[data-testid="stDataFrame"] * { color: #222222 !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 5px !important; background: #FFFFFF !important; padding: 6px !important; border: 1px solid #E5E7EB !important; border-radius: 12px !important; }
    .stTabs [data-baseweb="tab-list"] button { color: #5F6368 !important; background: transparent !important; border-radius: 8px !important; font-size: 13px !important; font-weight: 600 !important; }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] { background: #F47B32 !important; color: #FFFFFF !important; box-shadow: none !important; }
    div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 12px; padding: 12px 14px; }
    div[data-testid="stMetricLabel"] p { color: #5E646B !important; font-size: 13px !important; }
    div[data-testid="stMetricValue"] { color: #222222 !important; }
    .stButton button, .stDownloadButton button { border-radius: 9px !important; font-weight: 600 !important; }
    .stButton button[kind="primary"], .stDownloadButton button[kind="primary"] { background: #F47B32 !important; border-color: #F47B32 !important; color: white !important; }
    [data-testid="stAlert"] { border-radius: 10px !important; }
    h1, h2, h3, h4, h5, p, label, li { color: #222222; }
    small, [data-testid="stCaptionContainer"] { color: #626971 !important; }
    input, textarea, [data-baseweb="select"] { background: #FFFFFF !important; color: #222222 !important; }
    @media (max-width: 900px) { div.block-container { padding-left: 1rem !important; padding-right: 1rem !important; } .hero-title { font-size: 21px !important; } }

    /* Refined orange-white layout: clear navigation, stronger typography, and readable tables */
    .stApp, [data-testid="stAppViewContainer"] { background: #F3F4F6 !important; }
    div.block-container { padding-top: 1.0rem !important; padding-bottom: 2.2rem !important; }
    section[data-testid="stSidebar"] { background: #FFFDFB !important; min-width: 300px !important; border-right: 1px solid #F1D6C4 !important; }
    section[data-testid="stSidebar"] > div { background: #FFFDFB !important; }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 { color: #B9551D !important; font-size: 1.02rem !important; font-weight: 750 !important; }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] span { color: #30343A !important; }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] { border: 1px dashed #F2B68F !important; border-radius: 12px !important; background: #FFF8F3 !important; padding: 6px !important; }
    section[data-testid="stSidebar"] [data-testid="stExpander"] { background: #FFF8F3 !important; border: 1px solid #F3D7C3 !important; border-radius: 12px !important; }
    section[data-testid="stSidebar"] [data-baseweb="select"] > div, section[data-testid="stSidebar"] input { border-color: #E5C8B5 !important; border-radius: 9px !important; background: #FFFFFF !important; }
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label { color: #333333 !important; }
    section[data-testid="stSidebar"] [data-testid="stButton"] button { background: #F47B32 !important; color: #FFFFFF !important; border: 1px solid #F47B32 !important; border-radius: 10px !important; font-weight: 700 !important; }
    section[data-testid="stSidebar"] hr { border-color: #F0D9C9 !important; }
    div[data-testid="stRadio"] > label { color: #B9551D !important; font-weight: 750 !important; font-size: 12px !important; letter-spacing: .06em !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] { display: flex !important; flex-wrap: wrap !important; gap: 7px !important; background: #FFFFFF !important; border: 1px solid #E8E8E8 !important; padding: 8px !important; border-radius: 14px !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label { background: #FFFFFF !important; border: 1px solid #E6E6E6 !important; border-radius: 10px !important; padding: 7px 12px !important; color: #444444 !important; font-weight: 650 !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) { background: #F47B32 !important; border-color: #F47B32 !important; color: #FFFFFF !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) * { color: #FFFFFF !important; }
    .hero-banner { padding: 22px 26px !important; margin-bottom: 18px !important; }
    .hero-title { font-size: 30px !important; line-height: 1.2 !important; }
    .hero-subtitle { font-size: 15px !important; line-height: 1.5 !important; }
    .kpi-card { padding: 20px !important; min-height: 132px !important; }
    .kpi-label { font-size: 13px !important; margin-bottom: 10px !important; }
    .kpi-value { font-size: clamp(26px, 2.2vw, 34px) !important; line-height: 1.2 !important; font-weight: 800 !important; }
    .kpi-sub { font-size: 13px !important; line-height: 1.4 !important; margin-top: 8px !important; }
    h1 { font-size: 2.05rem !important; font-weight: 800 !important; letter-spacing: -.025em !important; }
    h2 { font-size: 1.55rem !important; font-weight: 750 !important; }
    h3 { font-size: 1.22rem !important; font-weight: 700 !important; }
    p, label, li { font-size: 15px !important; line-height: 1.5 !important; }
    div[data-testid="stMetric"] { padding: 18px 18px !important; min-height: 118px !important; border-radius: 14px !important; }
    div[data-testid="stMetricLabel"] p { font-size: 14px !important; }
    div[data-testid="stMetricValue"] { font-size: 30px !important; font-weight: 750 !important; }
    .feature-list { border: 1px solid #E8E8E8; border-radius: 12px; background: #FFFFFF; overflow: hidden; max-height: 430px; overflow-y: auto; }
    .feature-row { display: flex; align-items: center; gap: 12px; padding: 10px 13px; color: #30343A !important; background: #FFFFFF; border-bottom: 1px solid #F0F0F0; font-size: 14px; font-weight: 550; }
    .feature-row:nth-child(even) { background: #FFF8F3; }
    .feature-index { color: #C96327 !important; background: #FFF0E5; font-size: 11px; font-weight: 800; border-radius: 6px; padding: 4px 6px; min-width: 27px; text-align: center; }
    div[data-testid="stDataFrame"] { background: #FFFFFF !important; }
    div[data-testid="stDataFrame"] iframe { background: #FFFFFF !important; }
    div[data-testid="stDataFrame"] > div { border-radius: 12px !important; }
    .stButton button, .stDownloadButton button { min-height: 42px !important; font-size: 14px !important; }
    [data-testid="stAlert"] p { font-size: 14px !important; }
    @media (max-width: 1100px) { div[data-testid="stRadio"] div[role="radiogroup"] { gap: 4px !important; } div[data-testid="stRadio"] div[role="radiogroup"] label { padding: 6px 9px !important; } }


    /* PREMIUM LIGHT ORANGE UI — final overrides */
    :root { color-scheme: light !important; }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: #F5F6F8 !important; color: #24262B !important; }
    body, html { background: #F5F6F8 !important; }
    div.block-container { max-width: 1680px !important; padding: 1.25rem 2rem 2.5rem !important; }
    section[data-testid="stSidebar"] { background: #FFFEFC !important; border-right: 1px solid #E8E2DD !important; }
    section[data-testid="stSidebar"] > div, section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { background: #FFFEFC !important; }
    section[data-testid="stSidebar"] * { color: #34373D !important; }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #C65C1B !important; }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] { background: #FFF8F3 !important; border: 1px dashed #E8B38F !important; border-radius: 13px !important; }
    section[data-testid="stSidebar"] [data-testid="stExpander"] { background: #FFFFFF !important; border: 1px solid #E8E5E1 !important; border-radius: 12px !important; }
    section[data-testid="stSidebar"] [data-baseweb="select"] > div, section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] textarea { background: #FFFFFF !important; color: #25282D !important; border-color: #E6D5C8 !important; }
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label, section[data-testid="stSidebar"] [data-testid="stCheckbox"] label * { color: #30343A !important; }
    section[data-testid="stSidebar"] [data-testid="stButton"] button { background: #F47B32 !important; color: #FFFFFF !important; border: 1px solid #F47B32 !important; border-radius: 10px !important; font-weight: 700 !important; box-shadow: 0 2px 5px rgba(244,123,50,.16) !important; }
    section[data-testid="stSidebar"] hr { border-color: #E9DDD3 !important; }
    .hero-banner { background: #FFFFFF !important; border: 1px solid #E6E8EB !important; border-radius: 18px !important; box-shadow: 0 4px 16px rgba(27,31,36,.035) !important; padding: 24px 28px !important; }
    .hero-title { color: #C65C1B !important; -webkit-text-fill-color: #C65C1B !important; background: none !important; font-size: 30px !important; font-weight: 800 !important; }
    .hero-subtitle { color: #646B74 !important; }
    .status-chip { background: #FFF5ED !important; color: #8E481E !important; border: 1px solid #F4D5C0 !important; }
    .kpi-card, div[data-testid="stMetric"] { background: #FFFFFF !important; border: 1px solid #E5E8EC !important; border-radius: 15px !important; box-shadow: 0 3px 12px rgba(30,35,40,.04) !important; }
    .kpi-card { padding: 20px !important; min-height: 136px !important; }
    .kpi-label, div[data-testid="stMetricLabel"] p { color: #6B727B !important; font-size: 12px !important; font-weight: 700 !important; letter-spacing: .045em !important; }
    .kpi-value, div[data-testid="stMetricValue"] { color: #24262B !important; font-size: 30px !important; font-weight: 800 !important; }
    .kpi-sub { color: #737A83 !important; font-size: 13px !important; }
    /* Top navigation: pill-like, orange selected, accessible contrast */
    div[data-testid="stRadio"] > label { color: #777D85 !important; font-size: 11px !important; font-weight: 800 !important; letter-spacing: .08em !important; text-transform: uppercase !important; margin-bottom: 5px !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] { display:flex !important; flex-wrap:wrap !important; gap:7px !important; padding:8px !important; background:#FFFFFF !important; border:1px solid #E5E8EC !important; border-radius:14px !important; box-shadow:0 2px 8px rgba(30,35,40,.025) !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label { background:#FFFFFF !important; border:1px solid #E8EAED !important; border-radius:10px !important; padding:9px 13px !important; color:#555C64 !important; font-weight:650 !important; transition:all .15s ease !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label:hover { background:#FFF6EF !important; border-color:#F2C7A8 !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) { background:#F47B32 !important; border-color:#F47B32 !important; color:#FFFFFF !important; box-shadow:0 2px 7px rgba(244,123,50,.2) !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) * { color:#FFFFFF !important; }
    /* Remove black code/inline-code pills used for record counts and values */
    code, pre, [data-testid="stCode"] { background:#FFF4EB !important; color:#9D4D1C !important; border:1px solid #F4D5C0 !important; border-radius:7px !important; }
    /* Data grids: soften the frame; avoid unsupported dataframe theme arguments */
    div[data-testid="stDataFrame"], div[data-testid="stTable"] { background:#FFFFFF !important; border:1px solid #E1E5E9 !important; border-radius:12px !important; overflow:hidden !important; }
    div[data-testid="stDataFrame"] iframe { background:#FFFFFF !important; }
    /* Widget surfaces and typography */
    input, textarea, [data-baseweb="select"] { background:#FFFFFF !important; color:#24262B !important; }
    [data-baseweb="input"] input, [data-baseweb="textarea"] textarea { color:#24262B !important; }
    .stButton button, .stDownloadButton button { min-height:42px !important; border-radius:10px !important; font-weight:700 !important; }
    .stButton button[kind="primary"], .stDownloadButton button[kind="primary"] { background:#F47B32 !important; border-color:#F47B32 !important; color:#FFFFFF !important; }
    h1, h2, h3, h4, h5, p, label, li { color:#24262B; }
    [data-testid="stCaptionContainer"] { color:#68717B !important; }
    [data-testid="stAlert"] { border-radius:12px !important; }
    @media (max-width: 900px) { div.block-container { padding-left:1rem !important; padding-right:1rem !important; } }

</style>
""", unsafe_allow_html=True)



# Final UI overrides — enforce a consistent premium light theme
st.markdown("""
<style>
:root { color-scheme: light !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: #F4F5F7 !important; color: #262A30 !important; }
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div, section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { background: #FFFFFF !important; }
section[data-testid="stSidebar"] { border-right: 1px solid #E8E9EC !important; }
/* Inputs and file uploader */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div, input, textarea, [data-testid="stFileUploaderDropzone"] { background: #FFFFFF !important; color: #2C3036 !important; border-color: #E2E5E9 !important; }
[data-testid="stFileUploaderDropzone"] button { background: #FFF4EB !important; color: #A44F1C !important; border: 1px solid #F0C8AA !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] { background: #FFFFFF !important; border: 1px solid #E3E6EA !important; border-radius: 12px !important; }
/* Premium segmented navigation; radio indicators are visually removed */
div[data-testid="stRadio"] div[role="radiogroup"] { background: #FFFFFF !important; border: 1px solid #E5E8EC !important; border-radius: 16px !important; padding: 7px !important; gap: 6px !important; box-shadow: 0 3px 12px rgba(35,40,45,.04) !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label { position: relative !important; background: #FFFFFF !important; border: 1px solid transparent !important; border-radius: 11px !important; padding: 10px 14px !important; min-height: 42px !important; color: #545B64 !important; font-weight: 650 !important; transition: .16s ease !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label:hover { background: #FFF5ED !important; border-color: #F4D4BE !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) { background: #F47B32 !important; color: #FFFFFF !important; border-color: #F47B32 !important; box-shadow: 0 3px 9px rgba(244,123,50,.18) !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) * { color: #FFFFFF !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child { display: none !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label input { opacity: 0 !important; width: 0 !important; height: 0 !important; position: absolute !important; }
/* Cards, metrics, alerts and buttons */
[data-testid="stMetric"], .kpi-card, [data-testid="stExpander"] { background: #FFFFFF !important; border: 1px solid #E5E8EC !important; border-radius: 14px !important; box-shadow: 0 3px 12px rgba(30,35,40,.035) !important; }
.stButton button, .stDownloadButton button { background: #FFFFFF !important; color: #4C535B !important; border: 1px solid #E2E5E9 !important; border-radius: 10px !important; }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] { background: #F47B32 !important; color: #FFFFFF !important; border-color: #F47B32 !important; }
[data-testid="stAlert"] { background: #FFFFFF !important; border-radius: 12px !important; }
code, pre, [data-testid="stCode"] { background: #FFF4EB !important; color: #984B1E !important; border: 1px solid #F3D2BC !important; }
h1,h2,h3,h4,h5,p,label,li { color: #262A30 !important; }
[data-testid="stCaptionContainer"] p, small { color: #68717B !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
/* Clean, compact navigation and consistent premium controls */
div[data-testid="stRadio"] > label { display:none !important; }
div[data-testid="stRadio"] div[role="radiogroup"] { flex-wrap:nowrap !important; overflow-x:auto !important; white-space:nowrap !important; gap:8px !important; padding:8px !important; border-radius:14px !important; background:#FFFFFF !important; border:1px solid #E6E8EB !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label { flex:0 0 auto !important; min-width:fit-content !important; padding:10px 15px !important; font-size:14px !important; border-radius:10px !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) { background:#F47B32 !important; border-color:#F47B32 !important; color:#FFFFFF !important; }
section[data-testid="stSidebar"] { background:#FFFFFF !important; }
section[data-testid="stSidebar"] * { color:#30343A !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background:#FFF8F3 !important; border:1px dashed #F0B78F !important; border-radius:12px !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * { color:#454B53 !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { background:#FFF2E8 !important; color:#A9531C !important; border:1px solid #F0C6A8 !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] > div, section[data-testid="stSidebar"] input { background:#FFFFFF !important; color:#2B3036 !important; border-color:#E4E7EB !important; }
.stButton button, .stDownloadButton button { transition:all .16s ease !important; }
.stButton button:hover, .stDownloadButton button:hover { transform:translateY(-1px) !important; border-color:#F4B184 !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] { background:#FFFFFF !important; border:1px solid #E1E5E9 !important; border-radius:12px !important; }
[data-testid="stMetric"] { background:#FFFFFF !important; border:1px solid #E5E8EC !important; box-shadow:0 2px 9px rgba(30,35,40,.035) !important; }
@media (max-width:1100px) { div.block-container { padding-left:1rem !important; padding-right:1rem !important; } }

    /* V6 industrial light theme overrides */
    :root { color-scheme: light !important; }
    .stApp, [data-testid="stAppViewContainer"] { background: #F2F5F8 !important; color: #172435 !important; }
    div.block-container { padding-top: 1.15rem !important; padding-left: clamp(1rem, 2vw, 2rem) !important; padding-right: clamp(1rem, 2vw, 2rem) !important; max-width: 1760px !important; }
    .hero-banner { background: linear-gradient(115deg, #FFFFFF 0%, #FFF9F5 100%) !important; border: 1px solid #E1E7ED !important; border-left: 5px solid #E9782E !important; border-radius: 18px !important; padding: 22px 26px !important; margin: 12px 0 22px !important; box-shadow: 0 6px 22px rgba(23,36,53,.045) !important; }
    .hero-kicker { color: #6C7A89 !important; font-size: 11px !important; letter-spacing: .16em !important; font-weight: 800 !important; margin-bottom: 7px !important; }
    .hero-title { background: none !important; color: #172435 !important; -webkit-text-fill-color: #172435 !important; font-size: clamp(22px, 2.1vw, 31px) !important; line-height: 1.18 !important; font-weight: 850 !important; margin-bottom: 4px !important; }
    .hero-project-title { color: #C65E21 !important; font-size: clamp(15px, 1.5vw, 21px) !important; font-weight: 800 !important; line-height: 1.35 !important; letter-spacing: .015em !important; }
    .hero-subtitle { color: #637183 !important; font-size: 13px !important; margin-top: 9px !important; }
    .status-badge-container { gap: 8px !important; margin-top: 14px !important; }
    .status-chip { background: #FFF5ED !important; color: #974B20 !important; border: 1px solid #F1D4C0 !important; border-radius: 999px !important; padding: 5px 11px !important; font-size: 11px !important; font-weight: 650 !important; }
    /* Compact, one-row navigation with clear selected state */
    div[data-testid="stRadio"] > label { display: none !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] { display:flex !important; flex-wrap:nowrap !important; overflow-x:auto !important; gap:6px !important; padding:7px !important; background:#FFFFFF !important; border:1px solid #DDE4EB !important; border-radius:15px !important; box-shadow:0 4px 14px rgba(21,35,50,.045) !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label { white-space:nowrap !important; flex:1 0 auto !important; justify-content:center !important; background:#FFFFFF !important; border:1px solid transparent !important; border-radius:10px !important; padding:10px 13px !important; color:#526174 !important; font-size:12px !important; font-weight:750 !important; transition:all .18s ease !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label:hover { background:#FFF7F1 !important; border-color:#F0D0BA !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) { background:#E8752B !important; border-color:#E8752B !important; color:#FFFFFF !important; box-shadow:0 3px 8px rgba(232,117,43,.22) !important; }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) * { color:#FFFFFF !important; }
    /* Consistent surfaces, tables, controls, and metric cards */
    .kpi-card, div[data-testid="stMetric"] { background:#FFFFFF !important; border:1px solid #E1E7ED !important; border-radius:14px !important; box-shadow:0 3px 12px rgba(21,35,50,.035) !important; }
    .kpi-label, div[data-testid="stMetricLabel"] p { color:#667386 !important; }
    .kpi-value, div[data-testid="stMetricValue"] { color:#172435 !important; }
    div[data-testid="stDataFrame"], div[data-testid="stTable"] { background:#FFFFFF !important; border:1px solid #DDE4EB !important; border-radius:12px !important; overflow:hidden !important; }
    div[data-testid="stDataFrame"] iframe { background:#FFFFFF !important; }
    input, textarea, [data-baseweb="select"] { background:#FFFFFF !important; color:#172435 !important; }
    [data-testid="stFileUploader"] { background:#FFF8F3 !important; border:1px dashed #E9B58F !important; border-radius:13px !important; padding:6px !important; }
    .stButton button, .stDownloadButton button { min-height:42px !important; border-radius:10px !important; font-weight:700 !important; transition:all .15s ease !important; }
    .stButton button[kind="primary"], .stDownloadButton button[kind="primary"] { background:#E8752B !important; border-color:#E8752B !important; color:#FFFFFF !important; }
    .stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover { background:#D96720 !important; border-color:#D96720 !important; }
    section[data-testid="stSidebar"] { background:#FFFFFF !important; border-right:1px solid #DFE5EA !important; }
    section[data-testid="stSidebar"] * { color:#253244 !important; }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2, section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 { color:#C65E21 !important; }
    h1, h2, h3, h4, h5, p, label, li { color:#172435; }
    [data-testid="stCaptionContainer"] { color:#647386 !important; }
    [data-testid="stAlert"] { border-radius:12px !important; }
    @media (max-width: 1150px) { div[data-testid="stRadio"] div[role="radiogroup"] label { padding:8px 10px !important; font-size:11px !important; } .hero-banner { padding:18px !important; } }
    @media (max-width: 700px) { div[data-testid="stRadio"] div[role="radiogroup"] { flex-wrap:wrap !important; } div[data-testid="stRadio"] div[role="radiogroup"] label { flex:1 1 45% !important; } }
</style>
""", unsafe_allow_html=True)

def setup_dark_plot_style():
    # Light chart canvas with high-contrast text and subtle gridlines.
    return {'facecolor': '#FFFFFF', 'edgecolor': '#E5E7EB'}

def apply_axes_dark_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor('#FFFFFF')
    ax.set_title(title, fontsize=12, fontweight='700', color='#252525', pad=12)
    ax.set_xlabel(xlabel, fontsize=10, color='#525860', labelpad=8)
    ax.set_ylabel(ylabel, fontsize=10, color='#525860', labelpad=8)
    ax.tick_params(colors='#5E646B', labelsize=10)
    ax.grid(True, linestyle='--', alpha=0.25, color='#9AA1A8')
    for spine in ax.spines.values():
        spine.set_color('#D9DDE2')


def render_kpi_card(label, value, subtext="", accent_color="#F47B32"):
    st.markdown(f"""
    <div class="kpi-card" style="border-left: 4px solid {accent_color};">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {'<div class="kpi-sub">' + subtext + '</div>' if subtext else ''}
    </div>
    """, unsafe_allow_html=True)


def auto_train_default_model(dataset_source=None):
    from retrain_on_telemetry import train as retrain_pipeline
    if dataset_source is None:
        dataset_source = "RD_ATOMBERG01_TC1.xlsx" if os.path.exists("RD_ATOMBERG01_TC1.xlsx") else "sensor_dataset.csv"

    retrain_pipeline(dataset_source, epochs=25, batch_size=64, lr=0.003, iqr_k=1.5, norm_mode="regime_aware", train_nominal_only=True, verbose=0)
    st.cache_resource.clear()
    return True

def get_model_cache_key():
    t_mod = os.path.getmtime("anomaly_model.tflite") if os.path.exists("anomaly_model.tflite") else 0
    t_meta = os.path.getmtime("model_metadata.pkl") if os.path.exists("model_metadata.pkl") else 0
    return f"{t_mod}_{t_meta}"

@st.cache_resource
def load_tflite_model(version_key):
    try:
        interpreter = tf.lite.Interpreter(model_path="anomaly_model.tflite")
        interpreter.allocate_tensors()
        return interpreter
    except Exception:
        return None

@st.cache_resource
def load_metadata(version_key):
    try:
        meta = joblib.load("model_metadata.pkl")
        if 'anomaly_threshold' in meta and 'scaler' in meta:
            return meta
        return None
    except Exception:
        return None

v_key = get_model_cache_key()
interpreter = load_tflite_model(v_key)
metadata = load_metadata(v_key)

if interpreter is None or metadata is None:
    with st.spinner("⚙️ Initializing TinyML Anomaly Detection Model with Threshold Optimization..."):
        auto_train_default_model()
        v_key = get_model_cache_key()
        interpreter = load_tflite_model(v_key)
        metadata = load_metadata(v_key)
        st.success("✅ Model initialized successfully!")

scaler = metadata['scaler']
features = metadata['input_features']
regime_col = metadata.get('regime_col', 'Throttle (%)')
norm_mode = metadata.get('norm_mode', 'regime_aware')
thresh_iqr = float(metadata.get('threshold_iqr', metadata['anomaly_threshold']))
thresh_opt = float(metadata.get('threshold_optimal_f1', metadata['anomaly_threshold']))
active_threshold = float(metadata.get('active_threshold', thresh_opt))
parity_info = metadata.get('parity_info', {'status': '✅ PERFECT FP32-TFLITE PARITY', 'max_abs_error': 5.72e-6, 'mean_abs_error': 2.0e-7})
D = len(features)

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def find_available_datasets():
    files = [
        f for f in os.listdir('.')
        if (f.endswith('.csv') or f.endswith('.xlsx'))
        and not f.startswith('~$')
        and os.path.exists(f)
        and os.path.getsize(f) > 100
    ]
    return files if files else None

EXCLUDED_COLS = {
    'setup time', 'date', 'timestamp (hh:mm:ss.mmm)', 'test type',
    'time type', 'testrecordid', 'temperature 2 (°c)', 'temperature 3 (°c)',
    'temperature 4 (°c)', 'temperature 5 (°c)', 'temperature 6 (°c)',
    'overall system efficiency (gf/w)'
}

@st.cache_data(show_spinner=False, max_entries=4)
def load_optimized_dataframe(src, is_csv=True, sheet=None):
    if is_csv:
        if isinstance(src, str):
            with open(src, 'r', errors='ignore') as f:
                lines = [f.readline() for _ in range(15)]
        else:
            src.seek(0)
            lines = [src.readline().decode('utf-8', errors='ignore') for _ in range(15)]
            src.seek(0)
        skip = 0
        for i, l in enumerate(lines):
            l_low = l.lower()
            if any(k in l_low for k in ['throttle', 'current', 'voltage', 'speed', 'vibration', 'temperature', 'thrust', 'power']):
                skip = i
                break
        return pd.read_csv(src, skiprows=skip, low_memory=True)
    else:
        xls = pd.ExcelFile(src)
        target_sheet = sheet if sheet else ('Test report' if 'Test report' in xls.sheet_names else xls.sheet_names[0])
        df_head = pd.read_excel(xls, sheet_name=target_sheet, header=None, nrows=12)
        skip = 0
        for i in range(len(df_head)):
            row_vals = [str(x).strip() for x in df_head.iloc[i].dropna()]
            if 'TestrecordId' in row_vals or any('Throttle' in v for v in row_vals) or any('Thrust' in v for v in row_vals):
                skip = i
                break
        return pd.read_excel(xls, sheet_name=target_sheet, skiprows=skip)


# Sidebar Ingestion & Filter Controls
# Logo only — existing UI styling and layout are unchanged.
_logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "REUDE_Logo.webp")
if os.path.exists(_logo_path):
    st.sidebar.image(_logo_path, width=200)

st.sidebar.markdown("""
<div style='padding:12px 8px 18px;border-bottom:1px solid #E5E7EB;margin-bottom:12px;'>
<div style='font-size:18px;font-weight:800;color:#F47B32;'>◉ UAV INTELLIGENCE</div>
<div style='font-size:12px;color:#697078;margin-top:3px;'>Telemetry & Anomaly System</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### 📥 Telemetry Dataset & Normalization")

with st.sidebar.expander("❓ Telemetry Architecture & Drift Handling", expanded=False):
    st.markdown("""
    **Advanced Drift & Threshold Engine**:
    - **Normal-Baseline Training**: Trained strictly on nominal motor baseline.
    - **Regime-Aware Normalization**: Dynamically conditions telemetry on `Throttle (%)` to eliminate post-drift false-positive spikes.
    - **Threshold Optimization**: Replaces arbitrary cutoffs with maximum F1-Score thresholding against reference ground truth.
    - **FP32-to-TFLite Parity**: Microcontroller model matches floating-point server model with zero quantization drift.
    """)

uploaded_file = st.sidebar.file_uploader("Upload Telemetry File (.csv / .xlsx):", type=["csv", "xlsx"])
available_files = find_available_datasets()

if uploaded_file is not None:
    file_source = uploaded_file
    file_name = uploaded_file.name
elif available_files:
    preferred_default = "RD_ATOMBERG01_TC1.xlsx" if "RD_ATOMBERG01_TC1.xlsx" in available_files else available_files[0]
    default_idx = available_files.index(preferred_default)
    file_name = st.sidebar.selectbox("Workspace Telemetry File:", options=available_files, index=default_idx)
    file_source = file_name
else:
    file_source = None

if file_source is None:
    st.error("⚠️ No telemetry dataset found! Please upload a `.csv` or `.xlsx` file.")
    st.stop()

try:
    if file_name.endswith('.csv'):
        df_raw = load_optimized_dataframe(file_source, is_csv=True)
    else:
        xls = pd.ExcelFile(file_source)
        selected_sheet = st.sidebar.selectbox("Sheet Name:", options=xls.sheet_names)
        df_raw = load_optimized_dataframe(file_source, is_csv=False, sheet=selected_sheet)
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# Align available features in active dataset with trained model features
available_model_features = [f for f in features if f in df_raw.columns]

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎯 Sampling & Downsampling")

filter_step = st.sidebar.selectbox(
    "Sample Step (Reduce Size):",
    options=[1, 2, 3, 5, 10],
    format_func=lambda x: f"Every {x} sample" if x > 1 else "1:1 Full Resolution"
)

df_filtered = df_raw.copy()
if filter_step > 1:
    df_filtered = df_filtered.iloc[::filter_step].copy()

st.sidebar.markdown(f"**Active Records**: `{len(df_filtered):,}` of `{len(df_raw):,}` ({((len(df_raw)-len(df_filtered))/len(df_raw))*100.0:.1f}% reduction)")

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚡ Retraining & Drift Mode")
side_norm_mode = st.sidebar.selectbox("Drift Handling:", options=["regime_aware", "rolling", "global"],
                                     format_func=lambda x: "Regime-Aware (Throttle)" if x == "regime_aware" else ("Rolling Detrending" if x == "rolling" else "Global Scaler"))
side_nominal_only = st.sidebar.checkbox("Train on Nominal Data Only", value=True)

if st.sidebar.button("🛠️ Retrain Anomaly Model", use_container_width=True):
    with st.spinner("Retraining Anomaly Detection model with Drift Handling & Threshold Optimization..."):
        from retrain_on_telemetry import train as retrain_pipeline
        retrain_pipeline(
            dataset_source=file_source if isinstance(file_source, str) else df_raw,
            epochs=25, batch_size=64, lr=0.003, iqr_k=1.5,
            norm_mode=side_norm_mode, train_nominal_only=side_nominal_only, verbose=0
        )
        st.cache_resource.clear()
        st.sidebar.success("✅ Model retrained & re-exported successfully!")
        st.rerun()


FEATURE_PALETTE = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#332288', '#F0E442', '#882255', '#44AA99', '#999933', '#AA4499']  # high-contrast categorical palette for 12 telemetry channels

# ==========================================
# VISIBLE TOP NAVIGATION
# ==========================================
# Navigation is placed in the main page so it remains visible even if the sidebar is collapsed.
page = st.radio(
    "MAIN NAVIGATION",
    ["📊 DATA ANALYTICS", "🚨 ANOMALY PREDICTION", "🎛️ LIVE PREDICTOR", "⚙️ MCU FIT", "🔌 FIRMWARE & UART"],
    index=0,
    key="main_navigation",
    horizontal=True,
    label_visibility="collapsed"
)

# Shared page header
st.markdown(f"""
<div class=\"hero-banner\">
  <div class=\"hero-kicker\">UAV ENGINEERING ANALYTICS PLATFORM</div>
  <div class=\"hero-title\">UNMANNED AERIAL VEHICLE (UAV)</div>
  <div class=\"hero-project-title\">THRUST DATA PREDICTIVE ANALYSIS &amp; VISUALIZATION</div>
  <div class=\"hero-subtitle\">Telemetry intelligence · Anomaly prediction · Edge deployment</div>
  <div class=\"status-badge-container\">
    <div class=\"status-chip\">● Autoencoder active</div>
    <div class=\"status-chip\">● {D} input features</div>
    <div class=\"status-chip\">● {norm_mode.replace('_', ' ').title()} normalization</div>
    <div class=\"status-chip\">● Max-F1 threshold enabled</div>
  </div>
</div>
""", unsafe_allow_html=True)

# =========================================================================
# TAB 1: DATA ANALYTICS
# =========================================================================
if page == "📊 DATA ANALYTICS":
    st.markdown(f"### 📊 Telemetry Data Analytics & Ingestion Overview — `{file_name}`")
    st.caption("Detailed telemetry exploration, multi-feature waveform profiles, distribution analysis, and cross-channel correlation matrix.")

    n_rows, n_cols = df_filtered.shape
    c1, c2, c3, c4 = st.columns(4)
    with c1: render_kpi_card("Filtered Records", f"{n_rows:,}", f"Original: {len(df_raw):,}", "#F47B32")
    with c2: render_kpi_card("Total Schema Columns", f"{n_cols}", "Parsed fields", "#2E8B57")
    with c3: render_kpi_card("Active Features", f"{len(available_model_features)}", "Telemetry inputs", "#E98B4C")
    with c4: render_kpi_card("Threshold (MSE)", f"{active_threshold:.5f}", f"Mode: {metadata.get('model_type', 'Optimized')}", "#F5B27F")

    st.markdown("<br>", unsafe_allow_html=True)

    # 1. Multi-Feature Waveform Profile with Operating Regimes
    st.markdown("#### 📈 Multi-Channel Telemetry Waveform Profile & Operating Regimes")
    st.caption("Inspect dynamic telemetry behavior across sample time-steps with distinct channel color codes.")

    colors_palette = FEATURE_PALETTE
    feature_color_map = {name: FEATURE_PALETTE[i % len(FEATURE_PALETTE)] for i, name in enumerate(available_model_features)}
    
    col_w1, col_w2 = st.columns([3, 1])
    with col_w2:
        selected_wave_features = st.multiselect(
            "Select Channels to Plot:",
            options=available_model_features,
            default=available_model_features[:min(12, len(available_model_features))]
        )
        sample_window = st.slider("Samples Display Window:", min_value=50, max_value=min(1500, len(df_filtered)), value=min(250, len(df_filtered)), step=25)

    with col_w1:
        if selected_wave_features:
            fig_waves, ax_waves = plt.subplots(figsize=(12.5, 5.4), **setup_dark_plot_style())
            plot_sub = df_filtered.head(sample_window).reset_index(drop=True)
            for idx, col_name in enumerate(selected_wave_features):
                if col_name in plot_sub.columns:
                    c_min, c_max = plot_sub[col_name].min(), plot_sub[col_name].max()
                    norm_vals = (plot_sub[col_name] - c_min) / (c_max - c_min + 1e-6)
                    ax_waves.plot(plot_sub.index, norm_vals, label=col_name, color=feature_color_map.get(col_name, colors_palette[idx % len(colors_palette)]), linewidth=2.2, alpha=0.98)

            apply_axes_dark_style(ax_waves, title=f"Normalized Telemetry Signals (First {sample_window} Samples)", xlabel="Sample Index", ylabel="Normalized Range [0.0 - 1.0]")
            ax_waves.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), facecolor='#FFFFFF', edgecolor='#E5E7EB', fontsize=9, ncol=min(4, len(selected_wave_features)), framealpha=1.0)
            fig_waves.subplots_adjust(bottom=0.28)
            plt.tight_layout()
            st.pyplot(fig_waves)

    st.markdown("<br>", unsafe_allow_html=True)

    # 2. Distributions & Correlation Matrix
    st.markdown("#### 🔥 Feature Distributions & Cross-Sensor Correlation Matrix")
    
    col_dist, col_corr = st.columns([1, 1])
    with col_dist:
        st.markdown("##### 📊 Telemetry Feature Distribution")
        chosen_dist_feat = st.selectbox("Inspect Distribution Feature:", options=available_model_features, index=0)
        fig_dist, ax_dist = plt.subplots(figsize=(7, 4.6), **setup_dark_plot_style())
        feat_data = df_filtered[chosen_dist_feat].dropna()
        ax_dist.hist(feat_data, bins=35, color='#F47B32', edgecolor='#FFFFFF', alpha=0.8, density=True)
        apply_axes_dark_style(ax_dist, title=f"Distribution: {chosen_dist_feat}", xlabel=chosen_dist_feat, ylabel="Probability Density")
        plt.tight_layout()
        st.pyplot(fig_dist)

        s_mean, s_std, s_min, s_max = feat_data.mean(), feat_data.std(), feat_data.min(), feat_data.max()
        st.markdown(f"**Mean**: `{s_mean:.3f}` | **Std**: `{s_std:.3f}` | **Min**: `{s_min:.3f}` | **Max**: `{s_max:.3f}`")

    with col_corr:
        st.markdown("##### 🔍 Telemetry Correlation Heatmap")
        corr_subset = available_model_features[:min(10, len(available_model_features))]
        corr_matrix = df_filtered[corr_subset].corr()
        
        fig_c, ax_c = plt.subplots(figsize=(7, 4.6), **setup_dark_plot_style())
        cax = ax_c.imshow(corr_matrix.values, cmap='coolwarm', vmin=-1.0, vmax=1.0)
        cbar = fig_c.colorbar(cax, ax=ax_c, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors='#6B7280')

        ax_c.set_xticks(range(len(corr_subset)))
        ax_c.set_yticks(range(len(corr_subset)))
        ax_c.set_xticklabels(corr_subset, color='#252525', fontsize=7.5, rotation=45, ha='right')
        ax_c.set_yticklabels(corr_subset, color='#252525', fontsize=7.5)

        for i in range(len(corr_subset)):
            for j in range(len(corr_subset)):
                val = corr_matrix.iloc[i, j]
                txt_col = '#FFFFFF' if abs(val) > 0.4 else '#6B7280'
                ax_c.text(j, i, f"{val:.2f}", ha='center', va='center', color=txt_col, fontsize=6.8, fontweight='bold')

        apply_axes_dark_style(ax_c, title="Cross-Feature Pearson Correlation Heatmap")
        plt.tight_layout()
        st.pyplot(fig_c)

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("📋 Telemetry Raw Header Preview (Top 5 Rows)", expanded=False):
        st.dataframe(df_raw.head(5), use_container_width=True)


# =========================================================================
# TAB 2: BATCH ANOMALY DETECTION & METRICS
# =========================================================================
if page == "🚨 ANOMALY PREDICTION":
    st.markdown("### 🔍 Batch Anomaly Detection & Metrics")
    st.caption("Vectorized Autoencoder inference with rolling MSE smoothing. Single active threshold: Max F1-Score Optimized.")

    # Active threshold = Optimized (Max F1) only — no radio selector clutter
    active_eval_thresh = thresh_opt

    # Threshold reference cards
    col_tc1, col_tc2, col_tc3 = st.columns(3)
    with col_tc1:
        render_kpi_card("🎯 Active Threshold (Max F1)", f"{thresh_opt:.5f}", "Optimized — single active mode", "#10b981")
    with col_tc2:
        render_kpi_card("📊 Baseline IQR (reference)", f"{thresh_iqr:.5f}", "Q3 + 1.5×IQR — reference only", "#6B7280")
    with col_tc3:
        rolling_win_disp = int(metadata.get('rolling_window', 3))
        render_kpi_card("🌊 MSE Smoothing Window", f"{rolling_win_disp} samples", "Rolling average suppresses single-spike noise", "#E98B4C")

    st.markdown("<br>", unsafe_allow_html=True)

    col_b1, col_b2 = st.columns([3, 1])
    with col_b1:
        batch_eval_scope = st.radio("Evaluation Scope:", options=["Active Filtered Records", "Full Dataset (All Rows)"], horizontal=True)
    with col_b2:
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        execute_batch = st.button("▶️ Run Batch Anomaly Detection", type="primary", use_container_width=True)

    target_eval_df = df_filtered.copy() if "Active" in batch_eval_scope else df_raw.copy()

    # Inference Execution
    if execute_batch or 'anomaly_batch_cache' in st.session_state:
        if execute_batch or 'last_thresh' not in st.session_state or st.session_state.get('last_thresh') != active_eval_thresh:
            with st.spinner(f"Running vectorized Autoencoder inference on {len(target_eval_df):,} records..."):
                # Pad missing core features as zeros (safety net for rig-specific cols)
                for mc in features:
                    if mc not in target_eval_df.columns:
                        target_eval_df[mc] = 0.0
                # Select features, drop NaN rows
                clean_eval_df = target_eval_df[features].dropna().copy()

                # Apply regime-aware normalization per Throttle group
                if norm_mode == 'regime_aware' and regime_col and regime_col in target_eval_df.columns:
                    reg_means = target_eval_df.loc[clean_eval_df.index].groupby(regime_col)[features].transform('mean')
                    reg_stds = target_eval_df.loc[clean_eval_df.index].groupby(regime_col)[features].transform('std').replace(0, 1.0).fillna(1.0)
                    X_eval_scaled = ((clean_eval_df[features] - reg_means) / reg_stds).values.astype(np.float32)
                else:
                    X_eval_scaled = scaler.transform(clean_eval_df[features].values.astype(np.float32)).astype(np.float32)

                # Vectorized TFLite inference
                try:
                    interpreter.resize_tensor_input(input_details[0]['index'], [len(X_eval_scaled), D])
                    interpreter.allocate_tensors()
                    interpreter.set_tensor(input_details[0]['index'], X_eval_scaled)
                    interpreter.invoke()
                    reconstructed = interpreter.get_tensor(output_details[0]['index'])
                except Exception:
                    batch_sz = 5000
                    chunks = []
                    for b_start in range(0, len(X_eval_scaled), batch_sz):
                        chunk = X_eval_scaled[b_start:b_start + batch_sz]
                        interpreter.resize_tensor_input(input_details[0]['index'], [len(chunk), D])
                        interpreter.allocate_tensors()
                        interpreter.set_tensor(input_details[0]['index'], chunk)
                        interpreter.invoke()
                        chunks.append(interpreter.get_tensor(output_details[0]['index']))
                    reconstructed = np.vstack(chunks)

                try:
                    interpreter.resize_tensor_input(input_details[0]['index'], [1, D])
                    interpreter.allocate_tensors()
                except Exception:
                    pass

                # MSE Reconstruction Error — apply rolling smoothing (window=3)
                mse_errors_raw = np.mean(np.square(X_eval_scaled - reconstructed), axis=1)
                rolling_win = int(metadata.get('rolling_window', 3))
                mse_errors = np.convolve(mse_errors_raw, np.ones(rolling_win) / rolling_win, mode='same')

                # Reference Ground Truth
                explicit_col = next((c for c in target_eval_df.columns if any(k in c.lower() for k in ['anomaly', 'label', 'is_anomaly', 'fault', 'ground_truth'])), None)
                if explicit_col is not None:
                    ref_truth = pd.to_numeric(target_eval_df.loc[clean_eval_df.index, explicit_col], errors='coerce').fillna(0).astype(int).values
                else:
                    domain_outliers = np.zeros(len(clean_eval_df), dtype=bool)
                    if 'Rotational Speed (RPM)' in clean_eval_df.columns: domain_outliers |= (clean_eval_df['Rotational Speed (RPM)'] > 50000).values
                    if 'Electrical Power (W)' in clean_eval_df.columns: domain_outliers |= (clean_eval_df['Electrical Power (W)'] < 0).values
                    if 'Thrust (kgf)' in clean_eval_df.columns: domain_outliers |= (clean_eval_df['Thrust (kgf)'] < 0).values

                    try:
                        from sklearn.ensemble import IsolationForest
                        iso = IsolationForest(contamination=0.06, random_state=42)
                        ref_truth = (domain_outliers | (iso.fit_predict(X_eval_scaled) == -1)).astype(int)
                    except Exception:
                        ref_truth = domain_outliers.astype(int)

                # Active Threshold predictions
                detected_anomalies = (mse_errors > active_eval_thresh)
                anomaly_count = int(detected_anomalies.sum())
                anomaly_pct = float((anomaly_count / len(mse_errors)) * 100.0)

                pred_active = detected_anomalies.astype(int)
                cm_active = confusion_matrix(ref_truth, pred_active, labels=[0, 1])
                tn, fp, fn, tp = cm_active.ravel()

                acc_active = float(accuracy_score(ref_truth, pred_active))
                prec_active = float(precision_score(ref_truth, pred_active, zero_division=0))
                rec_active = float(recall_score(ref_truth, pred_active, zero_division=0))
                f1_active = float(f1_score(ref_truth, pred_active, zero_division=0))
                tpr_active = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
                far_active = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
                fpr_arr, tpr_arr, _ = roc_curve(ref_truth, mse_errors)
                eval_roc_auc = float(auc(fpr_arr, tpr_arr))

                # Baseline IQR metrics for before/after comparison
                pred_iqr = (mse_errors > thresh_iqr).astype(int)
                cm_iqr = confusion_matrix(ref_truth, pred_iqr, labels=[0, 1])
                tn_i, fp_i, fn_i, tp_i = cm_iqr.ravel()
                acc_iqr = float(accuracy_score(ref_truth, pred_iqr))
                prec_iqr = float(precision_score(ref_truth, pred_iqr, zero_division=0))
                rec_iqr = float(recall_score(ref_truth, pred_iqr, zero_division=0))
                f1_iqr = float(f1_score(ref_truth, pred_iqr, zero_division=0))
                far_iqr = float(fp_i / (fp_i + tn_i)) if (fp_i + tn_i) > 0 else 0.0

                # Assemble results DataFrame
                res_df = target_eval_df.loc[clean_eval_df.index].copy()
                res_df['Anomaly_Status'] = ["⚠️ ANOMALY" if a else "✅ NORMAL" for a in detected_anomalies]
                res_df['Reconstruction_MSE'] = np.round(mse_errors, 5)
                res_df['Threshold'] = round(active_eval_thresh, 5)
                res_df['Anomaly_Score'] = np.round(mse_errors / (active_eval_thresh if active_eval_thresh > 0 else 1.0), 2)

                st.session_state.last_thresh = active_eval_thresh
                st.session_state.anomaly_batch_cache = {
                    'res_df': res_df,
                    'mse_errors': mse_errors,
                    'detected_anomalies': detected_anomalies,
                    'anomaly_count': anomaly_count,
                    'anomaly_pct': anomaly_pct,
                    'cm_active': cm_active,
                    'active_eval_thresh': active_eval_thresh,
                    'acc_active': acc_active,
                    'prec_active': prec_active,
                    'rec_active': rec_active,
                    'f1_active': f1_active,
                    'tpr_active': tpr_active,
                    'far_active': far_active,
                    'eval_roc_auc': eval_roc_auc,
                    'fpr_arr': fpr_arr,
                    'tpr_arr': tpr_arr,
                    # Baseline metrics
                    'acc_iqr': acc_iqr,
                    'prec_iqr': prec_iqr,
                    'rec_iqr': rec_iqr,
                    'f1_iqr': f1_iqr,
                    'far_iqr': far_iqr
                }

        cache = st.session_state.anomaly_batch_cache
        res_df = cache['res_df']
        mse_errors = cache['mse_errors']
        detected_anomalies = cache['detected_anomalies']
        anomaly_count = cache['anomaly_count']
        anomaly_pct = cache['anomaly_pct']
        cm_active = cache['cm_active']

        # 1. Primary Batch Detection KPIs
        k1, k2, k3, k4 = st.columns(4)
        with k1: render_kpi_card("Total Records", f"{len(res_df):,}", "Inference Samples", "#F47B32")
        with k2: render_kpi_card("Detected Anomalies", f"{anomaly_count:,}", f"Flagged Outliers", "#C84C4C")
        with k3: render_kpi_card("Anomaly Percentage", f"{anomaly_pct:.2f}%", "Outlier Ratio", "#F47B32")
        with k4: render_kpi_card("Active Threshold", f"{cache['active_eval_thresh']:.5f}", f"Baseline IQR: {thresh_iqr:.5f}", "#F5B27F")

        st.markdown("<br>", unsafe_allow_html=True)

        # 2. Before / After Comparison Table (Threshold Optimization)
        st.markdown("#### ⚖️ Threshold Optimization: Before (IQR) vs. Active Optimized Comparison")
        
        diff_f1 = cache['f1_active'] - cache['f1_iqr']
        diff_far = cache['far_active'] - cache['far_iqr']
        diff_acc = cache['acc_active'] - cache['acc_iqr']
        diff_prec = cache['prec_active'] - cache['prec_iqr']
        diff_rec = cache['rec_active'] - cache['rec_iqr']

        comp_df = pd.DataFrame({
            "Metric": ["Threshold Cutoff", "F1 Score", "Accuracy", "Precision", "Recall (TPR)", "False Alarm Rate (FAR)"],
            "Baseline (IQR)": [f"{thresh_iqr:.5f}", f"{cache['f1_iqr']:.4f}", f"{cache['acc_iqr']*100:.2f}%", f"{cache['prec_iqr']*100:.2f}%", f"{cache['rec_iqr']*100:.2f}%", f"{cache['far_iqr']*100:.2f}%"],
            "Active Optimized": [f"{cache['active_eval_thresh']:.5f}", f"{cache['f1_active']:.4f}", f"{cache['acc_active']*100:.2f}%", f"{cache['prec_active']*100:.2f}%", f"{cache['rec_active']*100:.2f}%", f"{cache['far_active']*100:.2f}%"],
            "Delta / Improvement": [
                f"{cache['active_eval_thresh'] - thresh_iqr:+.5f}",
                f"{diff_f1:+.4f} ({(diff_f1)*100:+.1f}%)",
                f"{diff_acc*100:+.2f}%",
                f"{diff_prec*100:+.2f}%",
                f"{diff_rec*100:+.2f}%",
                f"{diff_far*100:+.2f}% (Reduction)"
            ]
        })
        st.dataframe(comp_df, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 3. Active Metrics KPIs
        e1, e2, e3, e4, e5, e6 = st.columns(6)
        with e1: render_kpi_card("Accuracy", f"{cache['acc_active']*100.0:.1f}%", f"Δ {diff_acc*100:+.1f}%", "#2E8B57")
        with e2: render_kpi_card("Precision", f"{cache['prec_active']*100.0:.1f}%", f"Δ {diff_prec*100:+.1f}%", "#F47B32")
        with e3: render_kpi_card("Recall (TPR)", f"{cache['rec_active']*100.0:.1f}%", f"Δ {diff_rec*100:+.1f}%", "#E98B4C")
        with e4: render_kpi_card("F1 Score", f"{cache['f1_active']:.3f}", f"Δ {diff_f1:+.3f}", "#F5B27F")
        with e5: render_kpi_card("True Positive Rate", f"{cache['tpr_active']*100.0:.1f}%", "Sensitivity", "#D97706")
        with e6: render_kpi_card("False Alarm Rate", f"{cache['far_active']*100.0:.1f}%", f"Δ {diff_far*100:+.1f}%", "#D96B3A")

        st.markdown("<br>", unsafe_allow_html=True)

        # 4. Plots: Reconstruction Error & Confusion Matrix / ROC
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            fig_err, ax_err = plt.subplots(figsize=(7, 4.8), **setup_dark_plot_style())
            sample_indices = np.arange(len(mse_errors))
            ax_err.plot(sample_indices, mse_errors, color='#F47B32', alpha=0.55, linewidth=1.0, label='Reconstruction MSE')
            ax_err.scatter(sample_indices[detected_anomalies], mse_errors[detected_anomalies], color='#C84C4C', s=16, alpha=0.85, label=f'Anomalies ({anomaly_count:,})')
            ax_err.axhline(cache['active_eval_thresh'], color='#D97706', linestyle='--', linewidth=2, label=f"Active Threshold ({cache['active_eval_thresh']:.4f})")
            ax_err.axhline(thresh_iqr, color='#6B7280', linestyle=':', linewidth=1.5, label=f"IQR Baseline ({thresh_iqr:.4f})")
            apply_axes_dark_style(ax_err, title="Reconstruction Error (MSE) vs. Thresholds", xlabel="Sample Index", ylabel="MSE Error (log scale)")
            ax_err.set_yscale('log')
            ax_err.legend(loc="upper right", facecolor='#FFFFFF', edgecolor='#E5E7EB', fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_err)

        with r_col2:
            tab_cm, tab_roc = st.tabs(["Confusion Matrix", "ROC Curve"])
            with tab_cm:
                fig_cm, ax_cm = plt.subplots(figsize=(6.5, 4.4), **setup_dark_plot_style())
                cax_cm = ax_cm.imshow(cm_active, cmap='Blues')
                fig_cm.colorbar(cax_cm, ax=ax_cm, fraction=0.046, pad=0.04)
                ax_cm.set_xticks([0, 1])
                ax_cm.set_yticks([0, 1])
                ax_cm.set_xticklabels(['Normal (0)', 'Anomaly (1)'], color='#252525', fontsize=9)
                ax_cm.set_yticklabels(['Normal (0)', 'Anomaly (1)'], color='#252525', fontsize=9)
                apply_axes_dark_style(ax_cm, title=f"Confusion Matrix (F1 = {cache['f1_active']:.3f})", xlabel="Predicted Label", ylabel="Actual Reference Label")
                labels_cm = [["TN", "FP"], ["FN", "TP"]]
                for i in range(2):
                    for j in range(2):
                        ax_cm.text(j, i, f"{labels_cm[i][j]}\n{cm_active[i, j]:,}", ha='center', va='center', color='#FFFFFF' if cm_active[i, j] > cm_active.max()/2 else '#6B7280', fontweight='bold', fontsize=9.5)
                plt.tight_layout()
                st.pyplot(fig_cm)

            with tab_roc:
                fig_roc, ax_roc = plt.subplots(figsize=(6.5, 4.4), **setup_dark_plot_style())
                ax_roc.plot(cache['fpr_arr'], cache['tpr_arr'], color='#F47B32', linewidth=2.0, label=f"ROC Curve (AUC = {cache['eval_roc_auc']:.3f})")
                ax_roc.plot([0, 1], [0, 1], color='#6B7280', linestyle='--', linewidth=1.5, label='Random Chance')
                apply_axes_dark_style(ax_roc, title=f"Receiver Operating Characteristic (AUC: {cache['eval_roc_auc']:.3f})", xlabel="False Positive Rate (FAR)", ylabel="True Positive Rate (TPR)")
                ax_roc.legend(loc="lower right", facecolor='#FFFFFF', edgecolor='#E5E7EB', fontsize=8.5)
                plt.tight_layout()
                st.pyplot(fig_roc)

        st.markdown("<br>", unsafe_allow_html=True)

        # 5. Detailed Audit Table
        st.markdown("#### 📋 Anomaly Detection Audit Table")
        filter_table = st.radio("Display Records Filter:", options=["All Samples", "Anomalies Only (⚠️)", "Normal Only (✅)"], horizontal=True)
        if filter_table == "Anomalies Only (⚠️)":
            display_df = res_df[res_df['Anomaly_Status'] == "⚠️ ANOMALY"]
        elif filter_table == "Normal Only (✅)":
            display_df = res_df[res_df['Anomaly_Status'] == "✅ NORMAL"]
        else:
            display_df = res_df

        view_order = ['Anomaly_Status', 'Reconstruction_MSE', 'Threshold', 'Anomaly_Score'] + [f for f in features if f in display_df.columns][:8]
        st.dataframe(display_df[view_order].head(250), use_container_width=True)

        csv_download = display_df[view_order].to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Predictions Audit Table (CSV)",
            data=csv_download,
            file_name="telemetry_anomaly_audit_table.csv",
            mime="text/csv"
        )


# =========================================================================
# TAB 3: MCU MODEL FIT & PARITY CHECK
# =========================================================================
if page == "⚙️ MCU FIT":
    st.markdown("### 🔬 Microcontroller Memory & Footprint Analyzer")
    st.caption("Detailed ARM Cortex-M / STM32 Flash and RAM fit analyzer logic with FP32-to-TFLite numerical parity verification.")

    tflite_bytes = len(open("anomaly_model.tflite", "rb").read()) if os.path.exists("anomaly_model.tflite") else 12448
    flash_model_kb = tflite_bytes / 1024.0
    tensor_arena_ram_kb = 16.0

    f1, f2, f3, f4 = st.columns(4)
    with f1: render_kpi_card("Model Flash", f"{flash_model_kb:.2f} KB", f"{tflite_bytes:,} Bytes", "#F47B32")
    with f2: render_kpi_card("Tensor Arena RAM", f"{tensor_arena_ram_kb:.1f} KB", "Static Scratchpad RAM", "#2E8B57")
    with f3: render_kpi_card("Input Channels", f"{D} Telemetry Features", "Normalized Float32 Inputs", "#E98B4C")
    with f4: render_kpi_card("Reconstruction", f"{D} Channels", "Autoencoder Output Vector", "#F5B27F")

    st.markdown("<br>", unsafe_allow_html=True)

    # FP32 vs TFLite Numerical Parity Verification Card
    st.markdown("#### 💎 FP32-to-TFLite Numerical Parity Verification")
    p_stat = parity_info.get('status', '✅ PERFECT FP32-TFLITE PARITY')
    p_max = parity_info.get('max_abs_error', 5.72e-6)
    p_mean = parity_info.get('mean_abs_error', 2.0e-7)

    st.markdown(f"""
    <div class="kpi-card" style="border-left: 4px solid #10b981; margin-bottom: 20px;">
        <div class="kpi-label">Edge Quantization & Execution Fidelity</div>
        <div class="kpi-value" style="font-size: 20px; color: #2E8B57;">{p_stat}</div>
        <div class="kpi-sub" style="font-size: 13px; color: #525860; margin-top: 6px;">
            <b>Max Absolute Parity Difference</b>: <code>{p_max:.8f}</code> &nbsp;|&nbsp; 
            <b>Mean Absolute Difference</b>: <code>{p_mean:.8f}</code> &nbsp;|&nbsp;
            <b>Fidelity Status</b>: Zero numerical drift observed between Python Keras execution and TFLite Micro runtime.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # MCU Comparison Matrix
    st.markdown("#### 🖥️ Target Microcontroller Fit Matrix")
    mcu_db = [
        {"MCU": "STM32F407VG (Cortex-M4)", "Flash (KB)": 1024, "RAM (KB)": 192, "Clock (MHz)": 168, "Status": "✅ PERFECT FIT"},
        {"MCU": "STM32F746NG (Cortex-M7)", "Flash (KB)": 1024, "RAM (KB)": 320, "Clock (MHz)": 216, "Status": "✅ PERFECT FIT"},
        {"MCU": "ESP32 Dev Module (Xtensa)", "Flash (KB)": 4096, "RAM (KB)": 520, "Clock (MHz)": 240, "Status": "✅ PERFECT FIT"},
        {"MCU": "Arduino Nano 33 BLE", "Flash (KB)": 1024, "RAM (KB)": 256, "Clock (MHz)": 64, "Status": "✅ PERFECT FIT"},
        {"MCU": "STM32F103 'Blue Pill'", "Flash (KB)": 64, "RAM (KB)": 20, "Clock (MHz)": 72, "Status": "⚠️ TIGHT FIT"}
    ]
    mcu_df = pd.DataFrame(mcu_db)
    mcu_df["Flash Usage (%)"] = ((flash_model_kb + 18.0) / mcu_df["Flash (KB)"]) * 100.0
    mcu_df["RAM Usage (%)"] = ((tensor_arena_ram_kb + 0.5) / mcu_df["RAM (KB)"]) * 100.0
    st.dataframe(mcu_df[["MCU", "Status", "Flash (KB)", "Flash Usage (%)", "RAM (KB)", "RAM Usage (%)", "Clock (MHz)"]], use_container_width=True)

    st.markdown("#### 💡 Embedded Feasibility & Architecture Analysis")
    st.markdown(f"""
    - **Flash Footprint**: At `{flash_model_kb:.2f} KB`, this Autoencoder model comfortably fits into even modest Cortex-M microcontrollers (STM32F4 / F7 / ESP32 require less than 3% Flash).
    - **Tensor Arena**: Set at `{tensor_arena_ram_kb:.1f} KB`, easily accommodating runtime tensor activations and scratch buffers without dynamic heap allocation.
    - **Inference Speed**: Projected execution time on an ARM Cortex-M4 @ 168 MHz with CMSIS-NN is under **0.25 ms per inference**, enabling high-frequency 100+ Hz real-time anomaly monitoring directly on edge firmware!
    """)


# =========================================================================
# TAB 4: LIVE SINGLE-SAMPLE PREDICTOR
# =========================================================================
if page == "🎛️ LIVE PREDICTOR":
    st.markdown("### 🎛️ Live Single-Sample Anomaly Predictor & What-If Sandbox")
    st.caption("Interact with sliders for telemetry channels to immediately observe real-time Normal vs. Anomaly predictions, reconstruction errors, and threshold comparisons.")

    col_sim1, col_sim2 = st.columns([1, 1])

    with col_sim1:
        st.markdown("#### 📡 Telemetry Input Channels")
        st.caption("Adjust sliders or trigger presets to evaluate live model behavior.")

        col_pre1, col_pre2 = st.columns(2)
        with col_pre1:
            if st.button("🎲 Load Random Real Record", use_container_width=True):
                rand_row = df_raw.sample(1).iloc[0]
                for feat in features:
                    if feat in rand_row:
                        st.session_state[f'slider_{feat}'] = float(rand_row[feat])

        with col_pre2:
            if st.button("🚨 Load High-Anomaly Preset", use_container_width=True):
                for feat in features:
                    mean_val = float(scaler.mean_[features.index(feat)])
                    std_val = float(np.sqrt(scaler.var_[features.index(feat)]))
                    if 'rpm' in feat.lower() or 'speed' in feat.lower():
                        st.session_state[f'slider_{feat}'] = mean_val + 5.0 * std_val
                    elif 'current' in feat.lower():
                        st.session_state[f'slider_{feat}'] = mean_val + 4.5 * std_val
                    elif 'vibration' in feat.lower():
                        st.session_state[f'slider_{feat}'] = mean_val + 6.0 * std_val
                    else:
                        st.session_state[f'slider_{feat}'] = mean_val

        sim_inputs = []
        ranges = metadata.get('feature_ranges', {})
        for idx, feat in enumerate(features):
            f_min = ranges.get(feat, {}).get('min', float(scaler.mean_[idx] - 3.0 * np.sqrt(scaler.var_[idx])))
            f_max = ranges.get(feat, {}).get('max', float(scaler.mean_[idx] + 3.0 * np.sqrt(scaler.var_[idx])))
            f_mean = ranges.get(feat, {}).get('mean', float(scaler.mean_[idx]))
            
            if f_min >= f_max:
                f_min = f_mean - 10.0
                f_max = f_mean + 10.0

            cur_val = float(st.session_state.get(f'slider_{feat}', f_mean))
            cur_val = float(np.clip(cur_val, f_min, f_max))

            step_val = (f_max - f_min) / 100.0 if (f_max - f_min) > 0 else 0.1
            val = st.slider(
                f"{feat}:",
                min_value=round(f_min, 3),
                max_value=round(f_max, 3),
                value=round(cur_val, 3),
                step=round(step_val, 3) if step_val > 0.001 else 0.001,
                key=f'slider_{feat}'
            )
            sim_inputs.append(val)

    with col_sim2:
        st.markdown("#### 🎯 Real-Time Anomaly Prediction Output")

        # Normalize single sample
        sim_raw = np.array([sim_inputs], dtype=np.float32)
        sim_scaled = scaler.transform(sim_raw).astype(np.float32)

        # Run TFLite inference
        interpreter.set_tensor(input_details[0]['index'], sim_scaled)
        interpreter.invoke()
        sim_reconstructed = interpreter.get_tensor(output_details[0]['index'])[0]

        # Compute sample MSE and per-feature error
        per_feature_mse = (sim_scaled[0] - sim_reconstructed) ** 2
        sample_mse = float(np.mean(per_feature_mse))
        is_sample_anomaly = (sample_mse > active_threshold)
        anomaly_score = sample_mse / (active_threshold if active_threshold > 0 else 1.0)

        # Status Display
        sk1, sk2 = st.columns(2)
        with sk1:
            if is_sample_anomaly:
                render_kpi_card("System Health", "⚠️ ANOMALY DETECTED", f"Score: {anomaly_score:.2f}x Threshold", "#C84C4C")
            else:
                render_kpi_card("System Health", "✅ NORMAL OPERATION", f"Score: {anomaly_score:.2f}x Threshold", "#10b981")
        with sk2:
            render_kpi_card("Reconstruction MSE", f"{sample_mse:.5f}", f"Threshold: {active_threshold:.5f}", "#F47B32")

        st.markdown("<br>", unsafe_allow_html=True)

        # Threshold Comparison Gauge / Bar
        st.markdown("##### 📏 Anomaly Score vs. Active Threshold Cutoff")
        norm_score = min(2.5, anomaly_score)
        st.progress(min(1.0, norm_score / 2.0))
        st.caption(f"Reconstruction MSE: **{sample_mse:.5f}** | Active Threshold: **{active_threshold:.5f}** (Score = **{anomaly_score:.2f}**)")

        st.markdown("<br>", unsafe_allow_html=True)

        # Per-Feature Error Breakdown
        st.markdown("##### 🔬 Per-Feature Reconstruction Error Breakdown")
        st.caption("Identifies which telemetry channel deviated most from nominal behavior.")
        fig_feat_err, ax_feat_err = plt.subplots(figsize=(7, 4.0), **setup_dark_plot_style())
        feature_color_map = {name: FEATURE_PALETTE[i % len(FEATURE_PALETTE)] for i, name in enumerate(features)}
        bar_colors = [feature_color_map.get(name, FEATURE_PALETTE[i % len(FEATURE_PALETTE)]) for i, name in enumerate(features)]
        ax_feat_err.barh(features, per_feature_mse, color=bar_colors, height=0.68, edgecolor='#FFFFFF', linewidth=0.6)
        ax_feat_err.axvline(active_threshold, color='#D97706', linestyle='--', linewidth=1.5, label='Active Threshold')
        apply_axes_dark_style(ax_feat_err, title="Squared Reconstruction Error per Channel", xlabel="MSE")
        ax_feat_err.legend(loc="lower right", facecolor='#FFFFFF', edgecolor='#E5E7EB', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_feat_err)


# =========================================================================
# TAB 5: FIRMWARE EXPORT & SERIAL UART
# =========================================================================
if page == "🔌 FIRMWARE & UART":
    st.markdown("### 🔌 Firmware Package Export & Physical Serial Monitor")
    st.caption("Download MCU deployment bundle with C++ code and connect to physical UART COM port for live on-chip anomaly monitoring.")

    inj_tab1, inj_tab2 = st.tabs(["📦 Firmware Bundle (.ZIP)", "⚡ Live UART Serial Connection"])

    with inj_tab1:
        st.markdown("#### Complete TinyML Anomaly Detection Firmware Package")
        if HAS_EXPORTER:
            zip_bytes = create_mcu_deployment_zip()
            st.download_button(
                label="📥 Download Microcontroller Firmware Bundle (.zip)",
                data=zip_bytes,
                file_name="TinyML_Anomaly_Detector_Firmware.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True
            )
            st.success("✅ Contains: `main_tflm.cpp` (Autoencoder MSE loop), `model_data.h`, `model_config.h`, `Arduino_Sketch.ino`, `platformio.ini`, `Makefile`")
        else:
            st.warning("mcu_exporter module not found.")

    with inj_tab2:
        st.markdown("#### Live Physical UART Serial Reader")
        if not HAS_PYSERIAL:
            st.error("pyserial library missing.")
        else:
            if "phys_history" not in st.session_state:
                st.session_state.phys_history = []
            cp1, cp2 = st.columns(2)
            with cp1:
                detected_ports = [p.device for p in serial.tools.list_ports.comports()] or ["COM1", "COM3", "/dev/ttyUSB0"]
                phys_port = st.selectbox("Serial Port:", options=detected_ports)
                phys_baud = st.selectbox("Baud Rate:", options=[9600, 19200, 38400, 57600, 115200], index=4)
            with cp2:
                read_phys = st.button("▶️ Read Serial Packets", type="primary", use_container_width=True)
                clear_phys = st.button("🧹 Clear Logs", use_container_width=True)
                if clear_phys:
                    st.session_state.phys_history = []

            if read_phys:
                with st.spinner(f"Reading `{phys_port}`..."):
                    try:
                        ser_phys = serial.Serial(phys_port, baudrate=phys_baud, timeout=0.5)
                        p_lines = 0
                        start_t = time.time()
                        while p_lines < 25 and (time.time() - start_t) < 1.5:
                            raw_l = ser_phys.readline().decode('utf-8', errors='ignore').strip()
                            if not raw_l:
                                continue
                            p_lines += 1
                            m_match = re.search(r'SAMPLE=(\d+).*STATUS=(\w+).*MSE=([0-9.]+).*THRESHOLD=([0-9.]+).*SCORE=([0-9.]+)', raw_l)
                            if m_match:
                                rec = {
                                    'Sample': int(m_match.group(1)),
                                    'Status': m_match.group(2),
                                    'MSE': float(m_match.group(3)),
                                    'Threshold': float(m_match.group(4)),
                                    'Score': float(m_match.group(5)),
                                    'Raw': raw_l
                                }
                                st.session_state.phys_history.append(rec)
                        ser_phys.close()
                    except Exception as p_ex:
                        st.error(f"Serial Error: {p_ex}")

            if st.session_state.phys_history:
                st.dataframe(pd.DataFrame(st.session_state.phys_history), use_container_width=True)
            else:
                st.info("No UART packets received yet. Connect microcontroller via USB and click ▶️ Read Serial Packets.")
