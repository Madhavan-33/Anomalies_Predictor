import os
import re
import html
import time
import base64
import textwrap
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

import mcu_catalog_engine as mcu_engine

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


FEATURE_PALETTE = [
    '#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00',
    '#332288', '#F0E442', '#882255', '#44AA99', '#999933', '#AA4499'
]

EXCLUDED_COLS = {
    'setup time', 'date', 'timestamp (hh:mm:ss.mmm)', 'test type',
    'time type', 'testrecordid', 'temperature 2 (°c)', 'temperature 3 (°c)',
    'temperature 4 (°c)', 'temperature 5 (°c)', 'temperature 6 (°c)',
    'overall system efficiency (gf/w)'
}

NAV_SECTIONS = [
    (
        "WORKSPACE",
        [
            ("home", "🏠", "Home"),
            ("analysis", "📈", "Analysis"),
            ("classify", "🚨", "Classify"),
            ("validate", "✅", "Validate"),
            ("dataset_analysis", "📊", "Dataset Analysis"),
        ],
    ),
    (
        "HARDWARE",
        [
            ("mcu_fit", "⚙️", "MCU Fit"),
            ("pcb_data", "🧩", "PCB Data"),
        ],
    ),
    (
        "ACTIVITY",
        [
            ("history", "🕒", "History"),
        ],
    ),
]

# Verified genuine product photograph sources & manufacturer attributions
BOARD_CATALOG_META = {
    "MCU-01": {
        "manufacturer": "STMicroelectronics",
        "attribution": "Photo: STMicroelectronics / Zephyr Project Docs",
        "source_url": "https://docs.zephyrproject.org/latest/_images/nucleo_h563zi.jpg",
    },
    "MCU-02": {
        "manufacturer": "STMicroelectronics",
        "attribution": "Photo: STMicroelectronics / Zephyr RTOS Repo",
        "source_url": "https://raw.githubusercontent.com/zephyrproject-rtos/zephyr/main/boards/st/nucleo_h503rb/doc/img/nucleo_h503rb.png",
    },
    "MCU-03": {
        "manufacturer": "STMicroelectronics",
        "attribution": "Photo: STMicroelectronics / Zephyr Project Docs",
        "source_url": "https://docs.zephyrproject.org/latest/_images/stm32f4_disco.jpg",
    },
    "MCU-04": {
        "manufacturer": "WeAct Studio (STM32F411)",
        "attribution": "Photo: STM32-base Open Hardware Docs",
        "source_url": "https://stm32-base.org/assets/img/boards/STM32F411CEU6_WeAct_Black_Pill_V2.0-1.jpg",
    },
    "MCU-05": {
        "manufacturer": "STMicroelectronics",
        "attribution": "Photo: STMicroelectronics / Zephyr Project Docs",
        "source_url": "https://docs.zephyrproject.org/latest/_images/nucleo_f446re.jpg",
    },
    "MCU-06": {
        "manufacturer": "STMicroelectronics",
        "attribution": "Photo: STMicroelectronics / Zephyr Project Docs",
        "source_url": "https://docs.zephyrproject.org/latest/_images/stm32f746g_disco.jpg",
    },
    "MCU-07": {
        "manufacturer": "STMicroelectronics",
        "attribution": "Photo: STMicroelectronics / Zephyr Project Docs",
        "source_url": "https://docs.zephyrproject.org/latest/_images/nucleo_h743zi.jpg",
    },
    "MCU-08": {
        "manufacturer": "Generic / STMicroelectronics MCU",
        "attribution": "Photo: Wikimedia Commons (CC BY-SA 4.0)",
        "source_url": "https://commons.wikimedia.org/wiki/File:Blue_Pill.jpg",
    },
    "MCU-09": {
        "manufacturer": "Espressif Systems",
        "attribution": "Photo: Espressif Systems Official Docs",
        "source_url": "https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/_images/esp32-devkitc-board.png",
    },
    "MCU-10": {
        "manufacturer": "Espressif Systems",
        "attribution": "Photo: Espressif Systems Official Docs",
        "source_url": "https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32s3/_images/esp32-s3-devkitc-1-v1.1-isometric.png",
    },
    "MCU-11": {
        "manufacturer": "Arduino",
        "attribution": "Photo: Arduino Official Store",
        "source_url": "https://store-usa.arduino.cc/cdn/shop/files/ABX00030_03.front_934x700.jpg?v=1727102894",
    },
}


THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ── Global light reset (White + Yellow-Orange theme preserved) ── */
:root {
    color-scheme: light !important;
    --st-header-h: 2.75rem;
}
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #24262B;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: #F5F6F8 !important;
    color: #24262B !important;
}
body, html { background: #F5F6F8 !important; }

/* Keep ancestors overflow-visible so sticky header attaches reliably */
[data-testid="stMainBlockContainer"],
[data-testid="stVerticalBlock"] {
    overflow: visible !important;
}

/* ── Streamlit Top Toolbar ── */
header[data-testid="stHeader"] {
    background: rgba(245, 246, 248, 0.96) !important;
    backdrop-filter: blur(6px);
    height: 2.75rem !important;
    min-height: 2.75rem !important;
    z-index: 100 !important;
}
header[data-testid="stHeader"] * { color: #525860 !important; }

/* ── Main content compact padding ── */
div.block-container,
[data-testid="stMainBlockContainer"] {
    padding-top: 0.45rem !important;
    padding-left: clamp(0.85rem, 1.5vw, 1.5rem) !important;
    padding-right: clamp(0.85rem, 1.5vw, 1.5rem) !important;
    padding-bottom: 1.5rem !important;
    max-width: 100% !important;
}

/* Consistent spacing between blocks */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}

/* Zero-height hidden iframe container for JS scroll helper */
[data-testid="stElementContainer"]:has(iframe[height="0"]),
.element-container:has(iframe[height="0"]) {
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}

/* ── Fixed Compact Left Sidebar ── */
@media (min-width: 769px) {
    section[data-testid="stSidebar"] {
        min-width: 244px !important;
        max-width: 260px !important;
        width: 250px !important;
    }
}
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    background: #FFFFFF !important;
}
section[data-testid="stSidebar"] { border-right: 1px solid #E5E7EB !important; }
section[data-testid="stSidebar"] * { color: #30343A !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 0.65rem 0.75rem 0.9rem 0.75rem !important;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #C65C1B !important; }
section[data-testid="stSidebar"] hr { border-color: #EFE6DE !important; margin: 6px 0 !important; }

.sb-section-label {
    font-size: 10px !important;
    font-weight: 800 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #8C949E !important;
    margin: 8px 4px 4px 4px !important;
}

/* Sidebar navigation buttons */
section[data-testid="stSidebar"] [data-testid="stButton"] button {
    width: 100% !important;
    justify-content: flex-start !important;
    text-align: left !important;
    min-height: 32px !important;
    padding: 4px 10px !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #3D434B !important;
    border: 1px solid transparent !important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover {
    background: #FFF7F1 !important;
    color: #C65C1B !important;
    border-color: #F4D5BE !important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
    background: #FFF2E8 !important;
    color: #C65C1B !important;
    border: 1px solid #F4B184 !important;
    border-left: 4px solid #F47B32 !important;
    font-weight: 700 !important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] * {
    color: #C65C1B !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #FFF8F3 !important;
    border: 1px dashed #E8B38F !important;
    border-radius: 10px !important;
    padding: 6px !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * { color: #454B53 !important; font-size: 12px !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background: #FFF2E8 !important; color: #A9531C !important; border: 1px solid #F0C6A8 !important;
    min-height: 28px !important; padding: 2px 8px !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: #FFFFFF !important; border: 1px solid #E8E5E1 !important; border-radius: 10px !important;
}

/* ── Separate Sticky Title Card & Workflow Tracker ── */
[data-testid="stElementContainer"]:has(#uav-sticky-header),
.element-container:has(#uav-sticky-header) {
    position: sticky !important;
    top: var(--st-header-h, 2.75rem) !important;
    z-index: 95 !important;
    background: #F5F6F8 !important;
    padding: 2px 0 6px !important;
    margin: 0 0 6px !important;
}

#uav-sticky-header {
    display: flex;
    flex-direction: column;
    gap: 6px;
    width: 100%;
    transition: gap .2s ease;
}

.uav-title-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    min-width: 0;
    width: 100%;
    box-sizing: border-box;
    background: #FFFFFF;
    border: 1px solid #E4E7EC;
    border-left: 4px solid #F47B32;
    border-radius: 10px;
    padding: 7px 14px;
    box-shadow: 0 2px 8px rgba(23,36,53,.035);
    transition: padding .2s ease, box-shadow .2s ease;
}

.uav-hdr-title {
    flex: 1 1 auto;
    min-width: 0;
    margin: 0 !important;
    color: #24262B !important;
    font-size: clamp(13px, 1.18vw, 16.5px);
    font-weight: 800;
    line-height: 1.25;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    transition: font-size .2s ease;
}

.uav-hdr-meta {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
}

.uav-meta-badge {
    font-size: 11px;
    font-weight: 650;
    color: #974B20 !important;
    background: #FFF5ED;
    border: 1px solid #F1D4C0;
    border-radius: 999px;
    padding: 2px 9px;
    white-space: nowrap;
}

.uav-tracker-card {
    width: 100%;
    box-sizing: border-box;
    background: #FFFBF7;
    border: 1px solid #F1D4C0;
    border-radius: 10px;
    padding: 6px 12px;
    box-shadow: 0 2px 6px rgba(23,36,53,.025);
    transition: padding .2s ease, box-shadow .2s ease;
}

.uav-hdr-tracker {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    width: 100%;
}

.uav-wf-head {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
}

.uav-wf-label {
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: #C65C1B !important;
    white-space: nowrap;
}

.uav-wf-count {
    font-size: 10.5px;
    font-weight: 800;
    color: #974B20 !important;
    background: #FEE9D6;
    padding: 1px 8px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
}

.uav-wf-pills {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}

.wf-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    font-weight: 650;
    padding: 3px 9px;
    border-radius: 7px;
    white-space: nowrap;
    line-height: 1.2;
    transition: padding .2s ease, font-size .2s ease;
}
.wf-pill-done { background: #ECFDF5; color: #15803d !important; border: 1px solid #BBF7D0; }
.wf-pill-curr { background: #FFF2E8; color: #C65C1B !important; border: 1px solid #F47B32; }
.wf-pill-pend { background: #FFFFFF; color: #6E7681 !important; border: 1px solid #E2E5E9; }

/* Smooth compact scrolled state */
#uav-sticky-header.is-scrolled { gap: 4px; }
#uav-sticky-header.is-scrolled .uav-title-card { padding: 4px 12px; box-shadow: 0 3px 10px rgba(23,36,53,.06); }
#uav-sticky-header.is-scrolled .uav-hdr-title { font-size: clamp(12px, 1.0vw, 14.5px); }
#uav-sticky-header.is-scrolled .uav-tracker-card { padding: 4px 10px; box-shadow: 0 3px 10px rgba(23,36,53,.05); }
#uav-sticky-header.is-scrolled .wf-pill { padding: 2px 7px; font-size: 10px; }

@media (max-width: 1100px) {
    .uav-hdr-meta { display: none; }
}
@media (max-width: 700px) {
    .uav-hdr-title { font-size: 12.5px; }
    .wf-pill { font-size: 9.5px; padding: 2px 6px; }
}

/* ── Inputs / Selects / Dropdowns ── */
input, textarea { background: #FFFFFF !important; color: #24262B !important; }
[data-baseweb="select"] > div,
[data-baseweb="select"] [data-testid="stSelectbox"],
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    background: #FFFFFF !important;
    color: #24262B !important;
    border-color: #E2E5E9 !important;
}
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
ul[data-baseweb="menu"] {
    background: #FFFFFF !important;
    color: #24262B !important;
    border: 1px solid #E2E5E9 !important;
    border-radius: 10px !important;
}
[data-baseweb="option"],
[role="option"],
li[data-baseweb="menu-item"] {
    background: #FFFFFF !important;
    color: #24262B !important;
}
[data-baseweb="option"]:hover,
[role="option"]:hover,
li[data-baseweb="menu-item"]:hover {
    background: #FFF5ED !important;
    color: #C65C1B !important;
}
[data-baseweb="option"][aria-selected="true"],
[role="option"][aria-selected="true"] {
    background: #FEE9D6 !important;
    color: #C65C1B !important;
}
[data-baseweb="tag"] {
    background: #FFF0E5 !important;
    color: #9D4514 !important;
    border: 1px solid #F4C8AA !important;
    border-radius: 6px !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {
    background: #FFFFFF !important; color: #25282D !important; border-color: #E6D5C8 !important;
}

/* ── Aligned Engineering Tables & DataFrames ── */
.eng-table-wrap {
    width: 100%;
    overflow-x: auto;
    background: #FFFFFF;
    border: 1px solid #DDE4EB;
    border-radius: 11px;
    box-shadow: 0 2px 8px rgba(21, 35, 50, 0.03);
}
.eng-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    line-height: 1.35;
    color: #24262B;
    margin: 0;
}
.eng-table thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background: #FFF5ED;
    color: #9D4514;
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 8px 10px;
    border-bottom: 2px solid #F47B32;
    white-space: nowrap;
}
.eng-table tbody td {
    padding: 6px 10px;
    border-bottom: 1px solid #EEF1F4;
    vertical-align: middle;
    color: #24262B;
}
.eng-table tbody tr:nth-child(even) { background: #FFFDFB; }
.eng-table tbody tr:hover { background: #FFF7F1; }
.eng-table .num-cell {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.eng-table .wrap-cell {
    white-space: normal;
    word-break: break-word;
    max-width: 280px;
}
.eng-table .nowrap-cell { white-space: nowrap; }

div[data-testid="stDataFrame"],
div[data-testid="stTable"] {
    background: #FFFFFF !important;
    border: 1px solid #DDE4EB !important;
    border-radius: 11px !important;
    overflow: hidden !important;
}
div[data-testid="stDataFrame"] iframe { background: #FFFFFF !important; }
div[data-testid="stDataFrame"] > div { border-radius: 11px !important; }
div[data-testid="stDataFrame"] * { color: #24262B !important; }

/* ── File uploader (main area) ── */
[data-testid="stFileUploader"],
[data-testid="stFileUploaderDropzone"] {
    background: #FFF8F3 !important;
    border: 1px dashed #E9B58F !important;
    border-radius: 11px !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: #FFF4EB !important; color: #A44F1C !important; border: 1px solid #F0C8AA !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 5px !important; background: #FFFFFF !important;
    padding: 4px !important; border: 1px solid #E5E7EB !important; border-radius: 10px !important;
}
.stTabs [data-baseweb="tab-list"] button {
    color: #5F6368 !important; background: transparent !important;
    border-radius: 7px !important; font-size: 12.5px !important; font-weight: 600 !important;
    padding: 6px 12px !important;
}
.stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
    background: #F47B32 !important; color: #FFFFFF !important; box-shadow: none !important;
}

/* ── Radio pills ── */
div[data-testid="stRadio"] > label { font-weight: 600 !important; color: #30343A !important; font-size: 12.5px !important; }
div[data-testid="stRadio"] div[role="radiogroup"] {
    display: flex !important; flex-wrap: wrap !important;
    gap: 5px !important; padding: 4px !important;
    background: #FFFFFF !important; border: 1px solid #DDE4EB !important;
    border-radius: 10px !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label {
    white-space: nowrap !important;
    justify-content: center !important; background: #FFFFFF !important;
    border: 1px solid transparent !important; border-radius: 7px !important;
    padding: 5px 10px !important; color: #526174 !important;
    font-size: 12px !important; font-weight: 600 !important; transition: all .15s ease !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child { display: none !important; }
div[data-testid="stRadio"] div[role="radiogroup"] label input {
    opacity: 0 !important; width: 0 !important; height: 0 !important; position: absolute !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: #FFF7F1 !important; border-color: #F0D0BA !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: #F47B32 !important; border-color: #F47B32 !important;
    color: #FFFFFF !important; box-shadow: 0 2px 5px rgba(244,123,50,.2) !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) * { color: #FFFFFF !important; }

/* ── Compact KPI / Metric cards ── */
.kpi-card, div[data-testid="stMetric"] {
    background: #FFFFFF !important; border: 1px solid #E1E7ED !important;
    border-radius: 11px !important; box-shadow: 0 2px 8px rgba(21,35,50,.03) !important;
}
.kpi-card { padding: 11px 14px !important; min-height: 82px !important; height: 100%; box-sizing: border-box; }
.kpi-label, div[data-testid="stMetricLabel"] p {
    color: #667386 !important; font-size: 10.5px !important; font-weight: 700 !important;
    letter-spacing: .04em !important; text-transform: uppercase; line-height: 1.25 !important;
}
.kpi-value, div[data-testid="stMetricValue"] {
    color: #24262B !important; font-size: clamp(16px, 1.35vw, 20px) !important;
    font-weight: 800 !important; line-height: 1.2 !important; margin-top: 3px !important;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.kpi-sub {
    color: #737A83 !important; font-size: 11px !important; margin-top: 2px; line-height: 1.25;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}

/* ── Compact Engineering & Board Cards ── */
.eng-card {
    background: #FFFFFF;
    border: 1px solid #E1E7ED;
    border-radius: 11px;
    padding: 12px 14px;
    box-shadow: 0 2px 8px rgba(21,35,50,.028);
    margin-bottom: 8px;
    box-sizing: border-box;
}
.eng-card-eq {
    min-height: 150px;
}
.board-card {
    background: #FFFFFF;
    border: 1px solid #E1E7ED;
    border-top: 4px solid #F47B32;
    border-radius: 11px;
    padding: 12px 14px;
    box-shadow: 0 2px 8px rgba(21,35,50,.03);
    margin-bottom: 6px;
    box-sizing: border-box;
}
.board-img-box {
    width: 100%;
    height: 142px;
    background: #FFFBF7;
    border: 1px solid #EFE3D8;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 8px;
    margin-bottom: 9px;
    box-sizing: border-box;
    overflow: hidden;
}
.board-img-box img {
    max-width: 100%;
    max-height: 100%;
    width: auto;
    height: auto;
    object-fit: contain;
    display: block;
}
.board-img-fallback {
    text-align: center;
    color: #8C6D58;
    font-size: 11.5px;
    font-weight: 600;
    line-height: 1.35;
}
.board-card-title {
    font-size: 14.5px;
    font-weight: 800;
    color: #24262B;
    margin-bottom: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.board-card-sub {
    font-size: 11.5px;
    color: #C65C1B;
    font-weight: 700;
    margin-bottom: 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.board-spec-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    font-size: 12px;
    padding: 3px 0;
    border-bottom: 1px solid #F3F4F6;
}
.board-spec-row:last-child { border-bottom: none; }
.board-spec-k { color: #68717B; font-weight: 500; white-space: nowrap; }
.board-spec-v {
    color: #24262B;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    text-align: right;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ── Expanders & Buttons ── */
[data-testid="stExpander"] {
    background: #FFFFFF !important; border: 1px solid #E5E8EC !important; border-radius: 11px !important;
}
.stButton button, .stDownloadButton button {
    min-height: 36px !important; border-radius: 9px !important;
    font-weight: 700 !important; font-size: 12.5px !important; transition: all .15s ease !important;
    background: #FFFFFF !important; color: #4C535B !important; border: 1px solid #E2E5E9 !important;
}
.stButton button:hover, .stDownloadButton button:hover {
    border-color: #F4B184 !important;
}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {
    background: #F47B32 !important; border-color: #F47B32 !important; color: #FFFFFF !important;
}
.stButton button[kind="primary"] * { color: #FFFFFF !important; }
.stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover {
    background: #D96720 !important; border-color: #D96720 !important;
}

/* ── Headings, Alerts & Code ── */
h3 { font-size: 1.12rem !important; margin: 0.15rem 0 0.15rem 0 !important; font-weight: 800 !important; }
h4 { font-size: 0.96rem !important; margin: 0.35rem 0 0.15rem 0 !important; font-weight: 750 !important; }
h5 { font-size: 0.86rem !important; margin: 0.25rem 0 0.15rem 0 !important; font-weight: 700 !important; }
[data-testid="stAlert"] { background: #FFFFFF !important; border-radius: 10px !important; padding: 0.5rem 0.85rem !important; }
[data-testid="stAlert"] p { font-size: 13px !important; color: #24262B !important; }
code, pre, [data-testid="stCode"] {
    background: #FFF4EB !important; color: #9D4D1C !important;
    border: 1px solid #F4D5C0 !important; border-radius: 6px !important;
}
h1, h2, h3, h4, h5, p, label, li { color: #24262B !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, small {
    color: #68717B !important; font-size: 12px !important;
}
</style>
"""


def render_html(raw_html):
    """Renders HTML safely without triggering CommonMark 4-space indented code blocks."""
    cleaned = "\n".join(line.lstrip() for line in textwrap.dedent(raw_html).splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def setup_plot_style():
    return {'facecolor': '#FFFFFF', 'edgecolor': '#E5E7EB'}


def apply_axes_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor('#FFFFFF')
    ax.set_title(title, fontsize=10.5, fontweight='700', color='#252525', pad=8)
    ax.set_xlabel(xlabel, fontsize=9, color='#525860', labelpad=5)
    ax.set_ylabel(ylabel, fontsize=9, color='#525860', labelpad=5)
    ax.tick_params(colors='#5E646B', labelsize=8.5)
    ax.grid(True, linestyle='--', alpha=0.25, color='#9AA1A8')
    for spine in ax.spines.values():
        spine.set_color('#D9DDE2')


def render_kpi_card(label, value, subtext="", accent_color="#F47B32"):
    sub_html = f"<div class='kpi-sub'>{html.escape(str(subtext))}</div>" if subtext else ""
    render_html(
        f"<div class='kpi-card' style='border-left: 4px solid {accent_color};'>"
        f"<div class='kpi-label'>{html.escape(str(label))}</div>"
        f"<div class='kpi-value' title='{html.escape(str(value))}'>{html.escape(str(value))}</div>"
        f"{sub_html}"
        f"</div>"
    )


def render_aligned_table(df, col_align=None, wrap_cols=None, max_height=None):
    """
    Renders a clean, pixel-aligned engineering table with matched header/cell
    alignment, tabular numeric formatting, distinct warm header, and controlled wrapping.
    """
    if df is None or len(df) == 0:
        st.info("No records to display.")
        return

    col_align = col_align or {}
    wrap_cols = set(wrap_cols or [])

    ths = []
    for col in df.columns:
        is_num = pd.api.types.is_numeric_dtype(df[col])
        align = col_align.get(col, "right" if is_num else "left")
        ths.append(f"<th style='text-align:{align};'>{html.escape(str(col))}</th>")

    rows_html = []
    for _, row in df.iterrows():
        tds = []
        for col in df.columns:
            val = row[col]
            is_num = pd.api.types.is_numeric_dtype(df[col])
            align = col_align.get(col, "right" if is_num else "left")
            if col in wrap_cols:
                cls = "wrap-cell"
            elif align == "right":
                cls = "num-cell"
            else:
                cls = "nowrap-cell"

            if pd.isna(val):
                val_str = "—"
            elif isinstance(val, float) and not is_num:
                val_str = f"{val:.3f}"
            else:
                val_str = str(val)

            tds.append(f"<td class='{cls}' style='text-align:{align};'>{html.escape(val_str)}</td>")
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    max_h_style = f"max-height:{int(max_height)}px; overflow-y:auto;" if max_height else ""
    table_html = (
        f"<div class='eng-table-wrap' style='{max_h_style}'>"
        f"<table class='eng-table'>"
        f"<thead><tr>{''.join(ths)}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_dataframe_aligned(df, column_config=None, height=None):
    """Consistent Streamlit dataframe renderer with hidden index and full container width."""
    kwargs = {"width": "stretch", "hide_index": True}
    if column_config:
        kwargs["column_config"] = column_config
    if height is not None:
        kwargs["height"] = int(height)
    st.dataframe(df, **kwargs)


def _get_workflow_items():
    wf = st.session_state.get('workflow_state', {})
    return [
        ("Dataset", wf.get('dataset', False)),
        ("Analysis", wf.get('analysis', False)),
        ("Classification", wf.get('classification', False)),
        ("Validation", wf.get('validation', False)),
        ("MCU Fit", wf.get('mcu_fit', False)),
    ]


def render_workflow_tracker():
    """Returns single-line compact HTML for the Engineering Quality Gate."""
    stages = _get_workflow_items()
    completed_cnt = sum(1 for _, done in stages if done)
    found_current = False
    pills = []
    for name, done in stages:
        if done:
            pills.append(f"<span class='wf-pill wf-pill-done'>✓ {name}</span>")
        elif not found_current:
            found_current = True
            pills.append(f"<span class='wf-pill wf-pill-curr'>● {name}</span>")
        else:
            pills.append(f"<span class='wf-pill wf-pill-pend'>○ {name}</span>")

    return (
        "<div class='uav-hdr-tracker'>"
        "<div class='uav-wf-head'>"
        "<span class='uav-wf-label'>Engineering Quality Gate</span>"
        f"<span class='uav-wf-count'>{completed_cnt}/{len(stages)}</span>"
        "</div>"
        f"<div class='uav-wf-pills'>{''.join(pills)}</div>"
        "</div>"
    )


def render_sticky_header(ctx, page_label):
    """
    Renders separate sticky Title Card + Workflow Tracker Card without any leading
    4-space indentation so Markdown never turns closing </div> tags into code blocks.
    """
    tracker_html = render_workflow_tracker()
    D = ctx['D']
    file_name = ctx['file_name']

    header_html = (
        "<div id='uav-sticky-header'>"
        "<div class='uav-title-card'>"
        "<div class='uav-hdr-title' title='Unmanned Aerial Vehicle (UAV) Thrust Data Predictive Analysis & Visualization'>"
        "⚡ Unmanned Aerial Vehicle (UAV) Thrust Data Predictive Analysis &amp; Visualization"
        "</div>"
        "<div class='uav-hdr-meta'>"
        f"<span class='uav-meta-badge'>{html.escape(page_label)}</span>"
        f"<span class='uav-meta-badge'>{D} ch · {html.escape(str(file_name))}</span>"
        "</div>"
        "</div>"
        f"<div class='uav-tracker-card'>{tracker_html}</div>"
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)

    components.html(
        """
        <script>
        (function() {
            try {
                const pWin = window.parent;
                const pDoc = pWin.document;
                const hdr = pDoc.getElementById('uav-sticky-header');
                if (!hdr) return;

                function syncTopOffset() {
                    const stHdr = pDoc.querySelector('header[data-testid="stHeader"]');
                    if (stHdr) {
                        const h = Math.round(stHdr.getBoundingClientRect().height);
                        if (h > 0) pDoc.documentElement.style.setProperty('--st-header-h', h + 'px');
                    }
                }

                function updateScrollState() {
                    const mainEl = pDoc.querySelector('section[data-testid="stMain"]');
                    const appEl = pDoc.querySelector('[data-testid="stAppViewContainer"]');
                    const y = Math.max(
                        pWin.scrollY || 0,
                        pDoc.documentElement.scrollTop || 0,
                        mainEl ? mainEl.scrollTop : 0,
                        appEl ? appEl.scrollTop : 0
                    );
                    if (y > 24) {
                        hdr.classList.add('is-scrolled');
                    } else {
                        hdr.classList.remove('is-scrolled');
                    }
                }

                syncTopOffset();
                updateScrollState();

                if (!pWin.__uavStickyAttached) {
                    pWin.__uavStickyAttached = true;
                    pWin.addEventListener('resize', syncTopOffset, { passive: true });
                    pWin.addEventListener('scroll', updateScrollState, { passive: true });
                    pDoc.addEventListener('scroll', updateScrollState, { capture: true, passive: true });
                }
            } catch (e) {}
        })();
        </script>
        """,
        height=0,
    )


def get_board_manufacturer(board_id, board_name="", family=""):
    """Returns genuine manufacturer from verified catalog metadata."""
    if board_id in BOARD_CATALOG_META:
        return BOARD_CATALOG_META[board_id]["manufacturer"]
    fam_low = str(family).lower()
    name_low = str(board_name).lower()
    if "stm32" in fam_low or "stm32" in name_low:
        return "STMicroelectronics"
    if "esp32" in fam_low or "esp32" in name_low:
        return "Espressif Systems"
    if "nrf" in fam_low or "arduino" in name_low:
        return "Arduino"
    if "custom" in fam_low or "custom" in name_low:
        return "Custom Hardware Target"
    return str(family) or "Hardware Target"


def get_board_attribution(board_id):
    return BOARD_CATALOG_META.get(board_id, {}).get("attribution", "")


@st.cache_data(show_spinner=False)
def _load_image_b64(img_path):
    ext = os.path.splitext(img_path)[1].lower().lstrip('.')
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def render_board_image_html(board_id, board_name="", family=""):
    """Returns fixed-height HTML box with object-fit: contain photo or clean fallback."""
    img_path = find_board_image(board_id, board_name)
    if img_path is not None:
        try:
            data_uri = _load_image_b64(img_path)
            return (
                "<div class='board-img-box'>"
                f"<img src='{data_uri}' alt='{html.escape(str(board_name))}' />"
                "</div>"
            )
        except Exception:
            pass
    return (
        "<div class='board-img-box'>"
        "<div class='board-img-fallback'>"
        f"🔧 {html.escape(str(family))}<br/>"
        "<span style='font-weight:500; font-size:10.5px;'>Custom Template (No Photo)</span>"
        "</div></div>"
    )


def auto_train_default_model(dataset_source=None):
    from retrain_on_telemetry import train as retrain_pipeline
    if dataset_source is None:
        dataset_source = "RD_ATOMBERG01_TC1.xlsx" if os.path.exists("RD_ATOMBERG01_TC1.xlsx") else "sensor_dataset.csv"
    retrain_pipeline(
        dataset_source, epochs=25, batch_size=64, lr=0.003,
        iqr_k=1.5, norm_mode="regime_aware", train_nominal_only=True, verbose=0
    )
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


def find_available_datasets():
    files = [
        f for f in os.listdir('.')
        if (f.endswith('.csv') or f.endswith('.xlsx'))
        and not f.startswith('~$')
        and f != 'MCU_Boards_Spec_Catalog.xlsx'
        and os.path.exists(f)
        and os.path.getsize(f) > 100
    ]
    return sorted(files) if files else None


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


def load_active_mcu_catalog(catalog_path="MCU_Boards_Spec_Catalog.xlsx"):
    """Loads MCU catalog from Excel + any user-created custom boards in session state."""
    if 'mcu_catalog_df' not in st.session_state:
        try:
            st.session_state.mcu_catalog_df = mcu_engine.load_mcu_catalog(catalog_path, sheet_name="MCU_Specs")
        except Exception as e:
            st.error(f"Error loading MCU Catalog '{catalog_path}': {e}")
            st.session_state.mcu_catalog_df = pd.DataFrame(columns=mcu_engine.MCU_SPECS_COLUMNS)

    base_catalog = st.session_state.mcu_catalog_df.copy()
    if st.session_state.get('custom_boards_list'):
        custom_df = pd.DataFrame(st.session_state.custom_boards_list)
        custom_df['Usable_Flash_KB'] = (custom_df['Total_Flash_KB'] - custom_df['Reserved_Flash_Overhead_KB']).clip(lower=0.0)
        custom_df['Usable_SRAM_KB'] = (custom_df['Total_SRAM_KB'] - custom_df['Reserved_SRAM_Overhead_KB']).clip(lower=0.0)
        active_catalog = pd.concat([base_catalog, custom_df], ignore_index=True).drop_duplicates(subset=['Board_ID'], keep='last')
    else:
        active_catalog = base_catalog
    return active_catalog


def find_board_image(board_id, board_name=""):
    """Looks up an actual board image asset on disk if present; never fabricates images."""
    candidate_dirs = ["board_images", "assets/boards", "public/boards"]
    exts = [".png", ".jpg", ".jpeg", ".webp"]
    slug_name = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(board_name)).strip('_')
    slug_id = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(board_id)).strip('_')
    for d in candidate_dirs:
        if not os.path.isdir(d):
            continue
        for stem in [str(board_id), slug_id, slug_name]:
            if not stem:
                continue
            for ext in exts:
                p = os.path.join(d, f"{stem}{ext}")
                if os.path.exists(p):
                    return p
    return None


def init_session_state():
    defaults = {
        'active_page': 'home',
        'derived_features': {},
        'custom_boards_list': [],
        'activity_history': [],
        'workflow_state': {
            'dataset': False,
            'analysis': False,
            'classification': False,
            'validation': False,
            'mcu_fit': False,
        },
        'phys_history': [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def log_activity(activity_type, dataset="-", board="-", model_version="-", status="Completed", summary="", details=None, dedup_key=None):
    """Appends a real operation event into session_state.activity_history (no fake entries)."""
    if 'activity_history' not in st.session_state:
        st.session_state.activity_history = []
    if dedup_key:
        if 'logged_dedup_keys' not in st.session_state:
            st.session_state.logged_dedup_keys = set()
        if dedup_key in st.session_state.logged_dedup_keys:
            return
        st.session_state.logged_dedup_keys.add(dedup_key)

    entry = {
        'id': len(st.session_state.activity_history) + 1,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'date': datetime.now().strftime("%Y-%m-%d"),
        'activity_type': activity_type,
        'dataset': dataset,
        'board': board,
        'model_version': model_version,
        'status': status,
        'summary': summary,
        'details': details or {},
    }
    st.session_state.activity_history.insert(0, entry)


def run_batch_anomaly_inference(ctx, target_eval_df, scope_label):
    """
    Executes the exact existing vectorized TFLite Autoencoder inference,
    rolling MSE smoothing, threshold evaluation, and metrics computation.
    Shared between Classify and Validate without duplicating logic.
    """
    features = ctx['features']
    scaler = ctx['scaler']
    regime_col = ctx['regime_col']
    norm_mode = ctx['norm_mode']
    interpreter = ctx['interpreter']
    input_details = ctx['input_details']
    output_details = ctx['output_details']
    D = ctx['D']
    active_eval_thresh = ctx['thresh_opt']
    thresh_iqr = ctx['thresh_iqr']
    metadata = ctx['metadata']

    eval_df = target_eval_df.copy()
    for mc in features:
        if mc not in eval_df.columns:
            eval_df[mc] = 0.0
    clean_eval_df = eval_df[features].dropna().copy()

    if norm_mode == 'regime_aware' and regime_col and regime_col in eval_df.columns:
        reg_means = eval_df.loc[clean_eval_df.index].groupby(regime_col)[features].transform('mean')
        reg_stds = eval_df.loc[clean_eval_df.index].groupby(regime_col)[features].transform('std').replace(0, 1.0).fillna(1.0)
        X_eval_scaled = ((clean_eval_df[features] - reg_means) / reg_stds).values.astype(np.float32)
    else:
        X_eval_scaled = scaler.transform(clean_eval_df[features].values.astype(np.float32)).astype(np.float32)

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

    sq_err_matrix = np.square(X_eval_scaled - reconstructed)
    mse_errors_raw = np.mean(sq_err_matrix, axis=1)
    rolling_win = int(metadata.get('rolling_window', 3))
    mse_errors = np.convolve(mse_errors_raw, np.ones(rolling_win) / rolling_win, mode='same')

    explicit_col = next(
        (c for c in eval_df.columns if any(k in c.lower() for k in ['anomaly', 'label', 'is_anomaly', 'fault', 'ground_truth'])),
        None
    )
    if explicit_col is not None:
        ref_truth = pd.to_numeric(eval_df.loc[clean_eval_df.index, explicit_col], errors='coerce').fillna(0).astype(int).values
    else:
        domain_outliers = np.zeros(len(clean_eval_df), dtype=bool)
        if 'Rotational Speed (RPM)' in clean_eval_df.columns:
            domain_outliers |= (clean_eval_df['Rotational Speed (RPM)'] > 50000).values
        if 'Electrical Power (W)' in clean_eval_df.columns:
            domain_outliers |= (clean_eval_df['Electrical Power (W)'] < 0).values
        if 'Thrust (kgf)' in clean_eval_df.columns:
            domain_outliers |= (clean_eval_df['Thrust (kgf)'] < 0).values
        try:
            from sklearn.ensemble import IsolationForest
            iso = IsolationForest(contamination=0.06, random_state=42)
            ref_truth = (domain_outliers | (iso.fit_predict(X_eval_scaled) == -1)).astype(int)
        except Exception:
            ref_truth = domain_outliers.astype(int)

    detected_anomalies = (mse_errors > active_eval_thresh)
    anomaly_count = int(detected_anomalies.sum())
    normal_count = int(len(mse_errors) - anomaly_count)
    anomaly_pct = float((anomaly_count / len(mse_errors)) * 100.0) if len(mse_errors) > 0 else 0.0

    pred_active = detected_anomalies.astype(int)
    cm_active = confusion_matrix(ref_truth, pred_active, labels=[0, 1])
    tn, fp, fn, tp = cm_active.ravel()

    acc_active = float(accuracy_score(ref_truth, pred_active))
    prec_active = float(precision_score(ref_truth, pred_active, zero_division=0))
    rec_active = float(recall_score(ref_truth, pred_active, zero_division=0))
    f1_active = float(f1_score(ref_truth, pred_active, zero_division=0))
    tpr_active = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    far_active = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    try:
        fpr_arr, tpr_arr, _ = roc_curve(ref_truth, mse_errors)
        eval_roc_auc = float(auc(fpr_arr, tpr_arr))
    except Exception:
        fpr_arr, tpr_arr = np.array([0.0, 1.0]), np.array([0.0, 1.0])
        eval_roc_auc = 0.5

    pred_iqr = (mse_errors > thresh_iqr).astype(int)
    cm_iqr = confusion_matrix(ref_truth, pred_iqr, labels=[0, 1])
    tn_i, fp_i, fn_i, tp_i = cm_iqr.ravel()
    acc_iqr = float(accuracy_score(ref_truth, pred_iqr))
    prec_iqr = float(precision_score(ref_truth, pred_iqr, zero_division=0))
    rec_iqr = float(recall_score(ref_truth, pred_iqr, zero_division=0))
    f1_iqr = float(f1_score(ref_truth, pred_iqr, zero_division=0))
    far_iqr = float(fp_i / (fp_i + tn_i)) if (fp_i + tn_i) > 0 else 0.0

    per_feat_mse_all = np.mean(sq_err_matrix, axis=0)
    per_feat_mse_anom = np.mean(sq_err_matrix[detected_anomalies], axis=0) if anomaly_count > 0 else per_feat_mse_all

    res_df = eval_df.loc[clean_eval_df.index].copy()
    res_df['Anomaly_Status'] = ["⚠️ ANOMALY" if a else "✅ NORMAL" for a in detected_anomalies]
    res_df['Reconstruction_MSE'] = np.round(mse_errors, 5)
    res_df['Threshold'] = round(active_eval_thresh, 5)
    res_df['Anomaly_Score'] = np.round(mse_errors / (active_eval_thresh if active_eval_thresh > 0 else 1.0), 2)

    cache = {
        'dataset_name': ctx['file_name'],
        'scope_label': scope_label,
        'res_df': res_df,
        'mse_errors': mse_errors,
        'mse_errors_raw': mse_errors_raw,
        'per_feat_mse_all': per_feat_mse_all,
        'per_feat_mse_anom': per_feat_mse_anom,
        'detected_anomalies': detected_anomalies,
        'anomaly_count': anomaly_count,
        'normal_count': normal_count,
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
        'acc_iqr': acc_iqr,
        'prec_iqr': prec_iqr,
        'rec_iqr': rec_iqr,
        'f1_iqr': f1_iqr,
        'far_iqr': far_iqr,
        'evaluated_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    st.session_state.last_thresh = active_eval_thresh
    st.session_state.anomaly_batch_cache = cache
    st.session_state.workflow_state['classification'] = True
    return cache
