import streamlit as st
from PIL import Image, ImageEnhance
import torch
import torch.nn.functional as F
from transformers import SiglipProcessor, SiglipModel
import io, base64, sqlite3, json, numpy as np
import cv2, requests
from collections import Counter, defaultdict
import datetime as _dt
import time

st.set_page_config(
    page_title="PropVision-X Elite",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# PREMIUM UI CSS — injected at runtime
# ─────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>

/* ── ROOT THEME ─────────────────────────────────────────── */
:root {
    --gold:        #C9A84C;
    --gold-light:  #E8C96A;
    --gold-dim:    rgba(201,168,76,0.15);
    --bg-deep:     #080C18;
    --bg-card:     rgba(14,20,40,0.92);
    --bg-glass:    rgba(255,255,255,0.04);
    --border:      rgba(201,168,76,0.22);
    --border-soft: rgba(255,255,255,0.07);
    --text-primary:#F0EDE6;
    --text-muted:  #8A8FA8;
    --accent-teal: #2EC4B6;
    --accent-red:  #E05C4B;
    --accent-green:#3DBE7A;
    --radius:      12px;
    --radius-lg:   18px;
}

/* ── APP BACKGROUND ─────────────────────────────────────── */
.stApp {
    background: var(--bg-deep) !important;
    background-image:
        radial-gradient(ellipse 80% 50% at 50% -10%, rgba(201,168,76,0.08) 0%, transparent 70%),
        radial-gradient(ellipse 60% 40% at 90% 90%, rgba(46,196,182,0.05) 0%, transparent 60%);
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text-primary) !important;
}

/* ── HIDE DEFAULT STREAMLIT CHROME ──────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; padding-bottom: 2rem !important; }

/* ── SIDEBAR ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1022 0%, #080c18 100%) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }
[data-testid="stSidebar"] .stMetric {
    background: var(--gold-dim);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.6rem 1rem !important;
}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: var(--gold) !important;
    font-family: 'Playfair Display', serif !important;
    font-size: 2rem !important;
}

/* ── SIDEBAR BUTTONS ─────────────────────────────────────── */
[data-testid="stSidebar"] .stButton > button {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border-soft) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    padding: 0.5rem 1rem !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--gold-dim) !important;
    border-color: var(--border) !important;
    color: var(--gold-light) !important;
}

/* ── TABS ────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border-soft) !important;
    gap: 0.25rem !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.6rem 1.2rem !important;
    border-radius: var(--radius) var(--radius) 0 0 !important;
    border: 1px solid transparent !important;
    border-bottom: none !important;
    transition: all 0.2s ease !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--gold) !important;
    background: var(--gold-dim) !important;
}
.stTabs [aria-selected="true"] {
    color: var(--gold) !important;
    background: var(--gold-dim) !important;
    border-color: var(--border) !important;
    border-bottom-color: transparent !important;
}
.stTabs [data-baseweb="tab-highlight"] { background: var(--gold) !important; height: 2px !important; }

/* ── CARDS / CONTAINERS ──────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius-lg) !important;
    backdrop-filter: blur(12px) !important;
    padding: 1rem 1rem 0.8rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
[data-testid="stVerticalBlockBorderWrapper"] > div:hover {
    border-color: var(--border) !important;
    box-shadow: 0 4px 24px rgba(201,168,76,0.08) !important;
}

/* ── METRICS ─────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius) !important;
    padding: 0.5rem 0.7rem !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.72rem !important;
    color: var(--text-muted) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif !important;
    color: var(--text-primary) !important;
    font-size: 1.3rem !important;
}
[data-testid="stMetricDelta"] { font-size: 0.72rem !important; }

/* ── PROGRESS BARS ───────────────────────────────────────── */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, var(--gold), var(--gold-light)) !important;
    border-radius: 99px !important;
}
[data-testid="stProgressBar"] > div {
    background: rgba(255,255,255,0.06) !important;
    border-radius: 99px !important;
    height: 6px !important;
}
[data-testid="stProgressBar"] p {
    font-size: 0.72rem !important;
    color: var(--text-muted) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── PRIMARY BUTTONS ─────────────────────────────────────── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--gold) 0%, var(--gold-light) 100%) !important;
    color: #0a0f1e !important;
    border: none !important;
    border-radius: var(--radius) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.04em !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 16px rgba(201,168,76,0.3) !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 24px rgba(201,168,76,0.45) !important;
    transform: translateY(-1px) !important;
}

/* ── SECONDARY BUTTONS ───────────────────────────────────── */
.stButton > button:not([kind="primary"]) {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border-soft) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:not([kind="primary"]):hover {
    border-color: var(--border) !important;
    color: var(--gold) !important;
    background: var(--gold-dim) !important;
}

/* ── INPUTS ──────────────────────────────────────────────── */
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 2px var(--gold-dim) !important;
}
.stTextInput label, .stSelectbox label, .stSlider label,
.stCheckbox label, .stExpander summary {
    color: var(--text-muted) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}

/* ── SLIDER ──────────────────────────────────────────────── */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: var(--gold) !important;
    border: 2px solid var(--gold-light) !important;
}
[data-baseweb="slider"] [data-testid="stTickBarMin"],
[data-baseweb="slider"] [data-testid="stTickBarMax"] {
    color: var(--text-muted) !important;
}

/* ── EXPANDER ────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary { color: var(--text-muted) !important; }

/* ── FILE UPLOADER ───────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--bg-glass) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius-lg) !important;
    transition: all 0.2s ease !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--gold) !important;
    background: var(--gold-dim) !important;
}
[data-testid="stFileUploader"] * { color: var(--text-muted) !important; }

/* ── ALERTS ──────────────────────────────────────────────── */
[data-testid="stAlert"][kind="success"] {
    background: rgba(61,190,122,0.10) !important;
    border: 1px solid rgba(61,190,122,0.3) !important;
    border-radius: var(--radius) !important;
    color: #3DBE7A !important;
}
[data-testid="stAlert"][kind="warning"] {
    background: rgba(201,168,76,0.10) !important;
    border: 1px solid rgba(201,168,76,0.3) !important;
    border-radius: var(--radius) !important;
    color: var(--gold-light) !important;
}
[data-testid="stAlert"][kind="error"] {
    background: rgba(224,92,75,0.10) !important;
    border: 1px solid rgba(224,92,75,0.3) !important;
    border-radius: var(--radius) !important;
    color: #E05C4B !important;
}
[data-testid="stAlert"][kind="info"] {
    background: rgba(46,196,182,0.08) !important;
    border: 1px solid rgba(46,196,182,0.25) !important;
    border-radius: var(--radius) !important;
    color: var(--accent-teal) !important;
}

/* ── DIVIDER ─────────────────────────────────────────────── */
hr {
    border-color: var(--border-soft) !important;
    margin: 0.75rem 0 !important;
}

/* ── CAPTION / SMALL TEXT ────────────────────────────────── */
.stCaption, small, [data-testid="stCaptionContainer"] {
    color: var(--text-muted) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.76rem !important;
}

/* ── IMAGES ──────────────────────────────────────────────── */
[data-testid="stImage"] img {
    border-radius: var(--radius) !important;
    border: 1px solid var(--border-soft) !important;
}

/* ── SCROLLBAR ───────────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: var(--gold); }

/* ── CHECKBOX ────────────────────────────────────────────── */
.stCheckbox [data-testid="stWidgetLabel"] { color: var(--text-muted) !important; }

/* ── SPINNER ─────────────────────────────────────────────── */
[data-testid="stSpinner"] { color: var(--gold) !important; }

/* ── MAIN TITLE ──────────────────────────────────────────── */
h1 {
    font-family: 'Playfair Display', serif !important;
    background: linear-gradient(135deg, var(--gold) 0%, var(--gold-light) 60%, #fff 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    font-size: 2.2rem !important;
    letter-spacing: -0.01em !important;
    margin-bottom: 0.3rem !important;
}
h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--text-primary) !important;
}
h2 { font-size: 1.5rem !important; }
h3 { font-size: 1.15rem !important; color: var(--gold) !important; }

/* ── MARKDOWN BOLD ───────────────────────────────────────── */
strong { color: var(--gold-light) !important; }

/* ── SELECT BOX OPTIONS ──────────────────────────────────── */
[data-testid="stSelectbox"] > div > div > div {
    color: var(--text-primary) !important;
    background: #0e1428 !important;
}

</style>
"""

# ─────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────
MODEL_ID   = "google/siglip-base-patch16-224"
BATCH_SIZE = 16
DB_PATH    = "propvision.db"

ROOM_PROMPTS = {
    "bedroom":     ["a photo of a bedroom with a bed and pillows",
                    "a bedroom interior with mattress and wardrobe",
                    "a sleeping room with bedding and curtains"],
    "bathroom":    ["a photo of a bathroom with toilet and sink",
                    "a bathroom interior with shower and bathtub",
                    "a washroom with tiles and mirror and basin"],
    "kitchen":     ["a photo of a kitchen with stove and cabinets",
                    "a kitchen interior with refrigerator and countertop",
                    "a cooking area with oven and kitchen appliances"],
    "living_room": ["a photo of a living room with sofa and coffee table",
                    "a sitting room with television and couch",
                    "a lounge area with carpet and armchair"],
    "exterior":    ["a photo of the exterior of a house or building",
                    "an outdoor view of a property with garden or driveway",
                    "outside view of a home with balcony or terrace"],
    "pooja_room":  ["a photo of a pooja room with idols and diyas",
                    "a Hindu prayer room with altar and incense sticks",
                    "a pooja mandir room with deity statues and flowers",
                    "an Indian prayer room with oil lamp and religious decor",
                    "a home temple room with brass idols and puja items"],
    "other":       ["a photo of a hallway corridor or storage room",
                    "a utility room garage or unidentified interior space"],
}
STYLE_PROMPTS = {
    "Indian Traditional": ["traditional Indian home with wooden furniture and brass decor",
                           "South Indian style room with granite floor and teakwood pillars",
                           "Indian heritage home with mosaic tiles and vintage furniture"],
    "South Indian":       ["South Indian thinnai verandah with pillars",
                           "Tamil Nadu style house with oxide floor and courtyard",
                           "Kerala traditional home with wooden carved ceiling"],
    "Modern Minimalist":  ["modern minimalist interior with white walls and clean lines",
                           "contemporary minimalist room with neutral colors"],
    "Luxury Premium":     ["luxury premium interior with marble floors and chandelier",
                           "high-end luxury room with designer furniture and gold accents"],
    "Colonial Heritage":  ["colonial heritage building with arched windows and wooden beams",
                           "British colonial style room with high ceilings"],
    "Industrial":         ["industrial style interior with exposed brick and metal pipes"],
    "Scandinavian":       ["Scandinavian interior with light wood and white walls"],
    "Bohemian":           ["bohemian eclectic interior with colorful textiles and plants"],
}
SPATIAL_PROMPTS = {
    "kitchen_right_of_living":   "a floor plan where kitchen is to the right of the living room",
    "kitchen_left_of_living":    "a floor plan where kitchen is to the left of the living room",
    "bathroom_adjacent_bedroom": "a floor plan showing bathroom connected directly to bedroom",
    "open_plan_kitchen_dining":  "an open plan kitchen connected to dining area without walls",
    "kitchen_dining_connected":  "a photo showing kitchen and dining room in the same open space",
    "living_dining_open":        "a living room and dining room in one continuous open space",
}
PRIVACY_RISK_PROMPTS = {
    "prescription_medicine": ["prescription medicine bottle visible on shelf or counter",
                              "medication pills and pharmacy bottles on table"],
    "personal_documents":    ["personal letters bills or mail visible on table",
                              "documents with personal address or name on desk"],
    "computer_screen":       ["computer monitor or laptop screen showing private information",
                              "TV screen or display with visible personal data"],
    "family_photos":         ["framed family photographs hanging on wall",
                              "personal photo frames with identifiable people on shelf"],
    "childs_name":           ["child name written on bedroom wall art or letter decor",
                              "personalized name sign or letters in a kids room"],
    "car_number_plate":      ["car license plate number clearly visible in driveway",
                              "vehicle registration plate readable in exterior photo",
                              "car number plate visible in parking lot or parking garage",
                              "vehicle with readable license plate indoors or outdoors",
                              "car with number plate in basement parking area"],
    "door_lock":             ["door lock mechanism type and brand clearly visible",
                              "deadbolt smart lock model shown close up on door"],
    "alarm_panel":           ["security alarm panel keypad brand visible on wall",
                              "burglar alarm control unit showing make and model"],
    "valuables":             ["safe deposit box or visible valuables in room",
                              "expensive jewelry watches or cash left out in open"],
    "security_camera":       ["security camera angle revealing surveillance blind spot",
                              "CCTV placement exposing gap in camera coverage"],
    "illegal_alteration":    ["unauthorized structural modification to building interior",
                              "illegal extension or unpermitted construction visible"],
    "fire_safety":           ["missing fire extinguisher or smoke alarm detector",
                              "blocked fire exit or absent fire safety equipment"],
    "electrical_hazard":     ["exposed electrical wires or dangerous wiring in room",
                              "overloaded power strip or electrical safety hazard"],
}
RISK_META = {
    "prescription_medicine": {"type": 1, "type_label": "Personal Data",    "label": "Prescription Medicine", "severity": "high",     "icon": "💊"},
    "personal_documents":    {"type": 1, "type_label": "Personal Data",    "label": "Personal Documents",    "severity": "high",     "icon": "📄"},
    "computer_screen":       {"type": 1, "type_label": "Personal Data",    "label": "Computer Screen",       "severity": "high",     "icon": "🖥️"},
    "family_photos":         {"type": 1, "type_label": "Personal Data",    "label": "Family Photos (GDPR)",  "severity": "medium",   "icon": "🖼️"},
    "childs_name":           {"type": 1, "type_label": "Personal Data",    "label": "Child's Name Visible",  "severity": "high",     "icon": "👶"},
    "car_number_plate":      {"type": 1, "type_label": "Personal Data",    "label": "Car Number Plate",      "severity": "high",     "icon": "🚗"},
    "door_lock":             {"type": 2, "type_label": "Security Risk",    "label": "Door Lock Visible",     "severity": "high",     "icon": "🔐"},
    "alarm_panel":           {"type": 2, "type_label": "Security Risk",    "label": "Alarm Panel Exposed",   "severity": "critical", "icon": "🚨"},
    "valuables":             {"type": 2, "type_label": "Security Risk",    "label": "Valuables Visible",     "severity": "high",     "icon": "💰"},
    "security_camera":       {"type": 2, "type_label": "Security Risk",    "label": "Camera Blind Spots",    "severity": "critical", "icon": "📷"},
    "illegal_alteration":    {"type": 3, "type_label": "Legal Compliance", "label": "Illegal Alterations",   "severity": "critical", "icon": "⚠️"},
    "fire_safety":           {"type": 3, "type_label": "Legal Compliance", "label": "Missing Fire Safety",   "severity": "critical", "icon": "🔥"},
    "electrical_hazard":     {"type": 3, "type_label": "Legal Compliance", "label": "Electrical Hazards",    "severity": "critical", "icon": "⚡"},
}
FRAUD_RISK_PROMPTS = {
    "watermark_visible":       ["real estate agency watermark or logo overlaid on property photo",
                                "stock photo watermark text visible on interior image",
                                "photo with Getty Images Shutterstock or Alamy watermark",
                                "property image with agency branding or copyright text overlay",
                                "99acres MagicBricks Housing watermark on property listing photo"],
    "stock_photo_staging":     ["perfectly staged luxury interior with no personal belongings",
                                "overly professional real estate photography with perfect symmetry",
                                "model home or show flat with staged furniture and no lived-in items"],
    "luxury_mismatch":         ["ultra luxury interior with marble floors chandelier and designer furniture",
                                "high end penthouse or villa interior with panoramic city views"],
    "cgi_rendered_image":      ["computer generated 3D render of a property interior",
                                "CGI architectural visualization of a building or room",
                                "unrealistic perfect lighting suggesting a synthetic rendered image"],
    "geographic_mismatch":     ["tropical Bali or Southeast Asian villa style interior",
                                "European stone castle or manor house interior",
                                "overseas property architecture clearly not from India"],
    "style_inconsistency":     ["brand new never used interior with no signs of habitation",
                                "developer show flat interior used as a resale apartment photo"],
    "suspicious_professional": ["aerial drone photography of luxury estate or mansion property",
                                "twilight or dusk luxury property exterior professional shoot"],
}
FRAUD_RISK_META = {
    "watermark_visible":       {"type": 4, "type_label": "Image Fraud", "label": "Watermark / Stolen Image",   "severity": "critical", "icon": "🔏"},
    "stock_photo_staging":     {"type": 4, "type_label": "Image Fraud", "label": "Stock / Staged Photo",       "severity": "high",     "icon": "📸"},
    "luxury_mismatch":         {"type": 4, "type_label": "Image Fraud", "label": "Luxury Image Mismatch",      "severity": "high",     "icon": "🏰"},
    "cgi_rendered_image":      {"type": 4, "type_label": "Image Fraud", "label": "CGI / Rendered Image",       "severity": "critical", "icon": "🖥️"},
    "geographic_mismatch":     {"type": 4, "type_label": "Image Fraud", "label": "Geographic Mismatch",        "severity": "critical", "icon": "🌍"},
    "style_inconsistency":     {"type": 4, "type_label": "Image Fraud", "label": "Style / Property Mismatch",  "severity": "high",     "icon": "🎭"},
    "suspicious_professional": {"type": 4, "type_label": "Image Fraud", "label": "Suspicious Pro Photography", "severity": "medium",   "icon": "🎯"},
}
FRAUD_THRESHOLD  = 0.22
RISK_THRESHOLD   = 0.20
SEVERITY_ORDER   = {"critical": 0, "high": 1, "medium": 2, "low": 3}
FRAUD_VERDICT    = {
    (True,  True,  True):  ("FRAUDULENT", "🔴", "Block immediately"),
    (True,  True,  False): ("FRAUDULENT", "🔴", "Block immediately"),
    (True,  False, True):  ("FRAUDULENT", "🔴", "Block immediately"),
    (True,  False, False): ("FRAUDULENT", "🔴", "Block immediately"),
    (False, True,  True):  ("SUSPICIOUS",  "🟠", "Needs manual review"),
    (False, True,  False): ("SUSPICIOUS",  "🟠", "Needs manual review"),
    (False, False, True):  ("SUSPICIOUS",  "🟠", "Needs manual review"),
    (False, False, False): ("CLEAR",       "🟢", "Safe to publish"),
}
PROPERTY_QUALITY_SCORE_PROMPTS = {
    "luxury":       ["luxury high-end premium interior with marble floors chandeliers and designer furniture",
                     "expensive upscale property with gold accents premium finishes and opulent decor",
                     "luxurious opulent interior with high-end materials and sophisticated decor"],
    "cleanliness":  ["very clean tidy well-organized spotless room with no clutter or mess",
                     "immaculate pristine clean interior neatly maintained and in perfect order",
                     "sparkling clean well-maintained property room without any mess or dirt"],
    "spaciousness": ["large open spacious room with high ceilings and plenty of open space",
                     "wide expansive airy interior with open floor plan and generous proportions",
                     "large roomy spacious interior with open layout and lots of room to move"],
    "brightness":   ["bright well-lit room with natural light streaming through large windows",
                     "sun-filled bright airy interior with excellent natural illumination",
                     "well-lit bright cheerful room with lots of natural light and open windows"],
}
BLURRY_SHARPNESS_THRESHOLD = 200.0
BLURRY_REMOVE_THRESHOLD    = 100.0
DUPLICATE_SIM_THRESHOLD    = 0.95
CATEGORY_META = {
    "bedroom":     {"icon": "🛏️", "label": "Bedroom"},
    "bathroom":    {"icon": "🚿", "label": "Bathroom"},
    "kitchen":     {"icon": "🍳", "label": "Kitchen"},
    "living_room": {"icon": "🛋️", "label": "Living Room"},
    "exterior":    {"icon": "🏠", "label": "Exterior"},
    "pooja_room":  {"icon": "🪔", "label": "Pooja Room"},
    "other":       {"icon": "📦", "label": "Other"},
}
ROOM_SEQUENCE_ORDER = {
    "exterior":    1,
    "other":       2,
    "living_room": 3,
    "kitchen":     4,
    "bedroom":     5,
    "bathroom":    6,
    "pooja_room":  7,
}
SEQUENCE_LABELS = {
    1: "🏠 Exterior & Approach",
    2: "🚪 Entrance / Hall",
    3: "🛋️ Living Room",
    4: "🍳 Kitchen",
    5: "🛏️ Bedroom",
    6: "🚿 Bathroom",
    7: "🪔 Pooja Room",
}

ALL_PRIVACY_PROMPTS: list = []
PRIVACY_PROMPT_MAP:  list = []
for _rk, _ps in PRIVACY_RISK_PROMPTS.items():
    for _p in _ps:
        ALL_PRIVACY_PROMPTS.append(_p)
        PRIVACY_PROMPT_MAP.append(_rk)

ALL_FRAUD_PROMPTS: list = []
FRAUD_PROMPT_MAP:  list = []
for _fk, _fps in FRAUD_RISK_PROMPTS.items():
    for _fp in _fps:
        ALL_FRAUD_PROMPTS.append(_fp)
        FRAUD_PROMPT_MAP.append(_fk)

ALL_QUALITY_SCORE_PROMPTS: list = []
QUALITY_SCORE_PROMPT_MAP:  list = []
for _qk, _qps in PROPERTY_QUALITY_SCORE_PROMPTS.items():
    for _qp in _qps:
        ALL_QUALITY_SCORE_PROMPTS.append(_qp)
        QUALITY_SCORE_PROMPT_MAP.append(_qk)

ALL_ROOM_PROMPTS    = [p for ps in ROOM_PROMPTS.values()    for p in ps]
ALL_STYLE_PROMPTS   = [p for ps in STYLE_PROMPTS.values()   for p in ps]
ALL_SPATIAL_PROMPTS = list(SPATIAL_PROMPTS.values())
ALL_PROMPTS         = ALL_ROOM_PROMPTS + ALL_STYLE_PROMPTS + ALL_SPATIAL_PROMPTS


# ─────────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL, category TEXT NOT NULL,
            confidence REAL NOT NULL, scores TEXT NOT NULL,
            image_b64 TEXT NOT NULL, embedding BLOB NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER, filename TEXT,
            risk_count INTEGER, critical_count INTEGER,
            risks_json TEXT, blur_log_json TEXT,
            cleared INTEGER, checked_at TEXT
        )
    """)
    conn.commit()
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(images)")
    existing = {row[1] for row in cur.fetchall()}
    for col, defn in {
        "style":           "TEXT    NOT NULL DEFAULT 'Unknown'",
        "spatial":         "TEXT    NOT NULL DEFAULT '{}'",
        "quality":         "TEXT    NOT NULL DEFAULT '{}'",
        "face_count":      "INTEGER NOT NULL DEFAULT 0",
        "privacy_risks":   "TEXT    NOT NULL DEFAULT '[]'",
        "blur_log":        "TEXT    NOT NULL DEFAULT '[]'",
        "fraud_risks":     "TEXT    NOT NULL DEFAULT '[]'",
        "property_scores": "TEXT    NOT NULL DEFAULT '{}'",
        "is_duplicate":    "INTEGER NOT NULL DEFAULT 0",
        "dup_sim":         "REAL    NOT NULL DEFAULT 0.0",
    }.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE images ADD COLUMN {col} {defn}")
    conn.commit()
    conn.close()


def save_to_db(filename, category, confidence, style, all_scores,
               spatial_info, quality_info, face_count,
               privacy_risks, blur_log, fraud_risks,
               property_scores, is_duplicate, dup_sim,
               pil_img, embedding) -> int:
    buf      = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=72)
    img_b64  = base64.b64encode(buf.getvalue()).decode()
    emb_blob = embedding.astype(np.float32).tobytes()
    conn     = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO images "
        "(filename,category,confidence,style,scores,spatial,quality,"
        " face_count,privacy_risks,blur_log,fraud_risks,property_scores,"
        " is_duplicate,dup_sim,image_b64,embedding,created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (filename, category, confidence, style,
         json.dumps(all_scores), json.dumps(spatial_info), json.dumps(quality_info),
         face_count, json.dumps(privacy_risks), json.dumps(blur_log),
         json.dumps(fraud_risks), json.dumps(property_scores),
         int(is_duplicate), float(dup_sim),
         img_b64, emb_blob, _dt.datetime.now().isoformat())
    )
    new_id   = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    critical = sum(1 for r in privacy_risks if r.get("severity") == "critical")
    conn.execute(
        "INSERT INTO audit_log "
        "(image_id,filename,risk_count,critical_count,risks_json,blur_log_json,cleared,checked_at) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (new_id, filename, len(privacy_risks), critical,
         json.dumps(privacy_risks), json.dumps(blur_log),
         1 if len(privacy_risks) == 0 else 0,
         _dt.datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    return new_id


def get_db_stats():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM images")
    total = cur.fetchone()[0]
    cur.execute("SELECT category, COUNT(*) FROM images GROUP BY category")
    cats  = dict(cur.fetchall())
    conn.close()
    return {"total": total, "categories": cats}


def load_all_rows():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute(
        "SELECT id,filename,category,confidence,style,scores,spatial,quality,"
        "       face_count,COALESCE(privacy_risks,'[]'),COALESCE(blur_log,'[]'),"
        "       COALESCE(fraud_risks,'[]'),COALESCE(property_scores,'{}'),"
        "       COALESCE(is_duplicate,0),COALESCE(dup_sim,0.0),"
        "       image_b64,embedding FROM images ORDER BY id DESC"
    )
    raw = cur.fetchall()
    conn.close()
    rows, vecs = [], []
    for row in raw:
        (rid, fname, cat, conf, style, sj, spj, qj,
         fc, prj, blj, frj, psj, is_dup, dup_sim,
         img_b64, emb_blob) = row
        arr = np.frombuffer(emb_blob, dtype=np.float32).copy()
        vecs.append(arr)
        rows.append({
            "id":              rid,
            "filename":        fname,
            "category":        cat,
            "confidence":      conf,
            "style":           style or "Unknown",
            "all_scores":      json.loads(sj)   if sj   else {},
            "spatial":         json.loads(spj)  if spj  else {},
            "quality":         json.loads(qj)   if qj   else {},
            "face_count":      fc or 0,
            "privacy_risks":   json.loads(prj)  if prj  else [],
            "blur_log":        json.loads(blj)  if blj  else [],
            "fraud_risks":     json.loads(frj)  if frj  else [],
            "property_scores": json.loads(psj)  if psj  else {},
            "is_duplicate":    bool(is_dup),
            "dup_sim":         float(dup_sim),
            "image_b64":       img_b64,
        })
    matrix = np.stack(vecs, axis=0) if vecs else np.zeros((0, 0), dtype=np.float32)
    return rows, matrix


def load_all_embeddings():
    rows, matrix = load_all_rows()
    ids = [r["id"] for r in rows]
    return ids, matrix


def delete_image_from_db(image_id: int):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM images    WHERE id       = ?", (image_id,))
    conn.execute("DELETE FROM audit_log WHERE image_id = ?", (image_id,))
    conn.commit()
    conn.close()


def remove_duplicates_from_db() -> int:
    rows, matrix = load_all_rows()
    if len(rows) < 2:
        return 0
    mat_n = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    sim   = mat_n @ mat_n.T
    ids_to_delete: set = set()
    for i in range(len(rows)):
        if rows[i]["id"] in ids_to_delete:
            continue
        for j in range(i + 1, len(rows)):
            if rows[j]["id"] in ids_to_delete:
                continue
            if float(sim[i, j]) >= DUPLICATE_SIM_THRESHOLD:
                ids_to_delete.add(rows[j]["id"])
    if ids_to_delete:
        conn  = sqlite3.connect(DB_PATH)
        ph    = ",".join("?" * len(ids_to_delete))
        idlst = list(ids_to_delete)
        conn.execute(f"DELETE FROM images    WHERE id       IN ({ph})", idlst)
        conn.execute(f"DELETE FROM audit_log WHERE image_id IN ({ph})", idlst)
        conn.commit()
        conn.close()
    return len(ids_to_delete)


def remove_blurry_images_from_db() -> int:
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT id, quality FROM images")
    rows = cur.fetchall()
    ids_to_delete = []
    for rid, qj in rows:
        try:
            q = json.loads(qj) if qj else {}
            if float(q.get("sharpness", 9999)) < BLURRY_REMOVE_THRESHOLD:
                ids_to_delete.append(rid)
        except Exception:
            pass
    if ids_to_delete:
        ph = ",".join("?" * len(ids_to_delete))
        conn.execute(f"DELETE FROM images    WHERE id       IN ({ph})", ids_to_delete)
        conn.execute(f"DELETE FROM audit_log WHERE image_id IN ({ph})", ids_to_delete)
        conn.commit()
    conn.close()
    return len(ids_to_delete)


def remove_fraud_images_from_db() -> int:
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT id, fraud_risks FROM images")
    rows = cur.fetchall()
    ids_to_delete = []
    for rid, frj in rows:
        try:
            fr = json.loads(frj) if frj else []
            if len(fr) > 0:
                ids_to_delete.append(rid)
        except Exception:
            pass
    if ids_to_delete:
        ph = ",".join("?" * len(ids_to_delete))
        conn.execute(f"DELETE FROM images    WHERE id       IN ({ph})", ids_to_delete)
        conn.execute(f"DELETE FROM audit_log WHERE image_id IN ({ph})", ids_to_delete)
        conn.commit()
    conn.close()
    return len(ids_to_delete)


def clear_database() -> int:
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM images")
    count = cur.fetchone()[0]
    conn.execute("DELETE FROM images")
    conn.execute("DELETE FROM audit_log")
    conn.commit()
    conn.close()
    return count


# ─────────────────────────────────────────────────────────────────
# OPENCV HELPERS
# ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_face_cascade():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


def blur_faces(pil_img: Image.Image):
    try:
        cascade = load_face_cascade()
        cv_img  = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        gray    = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        faces   = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        count   = int(len(faces)) if len(faces) > 0 else 0
        for (x, y, w, h) in (faces if count else []):
            pad = int(min(w, h) * 0.15)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2 = min(cv_img.shape[1], x + w + pad)
            y2 = min(cv_img.shape[0], y + h + pad)
            roi = cv_img[y1:y2, x1:x2]
            k   = max(25, int(min(w, h) * 0.6))
            if k % 2 == 0: k += 1
            cv_img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)), count
    except Exception:
        return pil_img, 0


def detect_and_blur_license_plates(pil_img: Image.Image):
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    gray   = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    h_img, w_img = cv_img.shape[:2]
    count = 0
    for cascade_name in ["haarcascade_russian_plate_number.xml",
                         "haarcascade_licence_plate_rus_16stages.xml"]:
        try:
            cas = cv2.CascadeClassifier(cv2.data.haarcascades + cascade_name)
            if cas.empty():
                continue
            plates = cas.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2, minSize=(40, 12))
            if len(plates) > 0:
                for (x, y, w, h) in plates:
                    roi = cv_img[y:y+h, x:x+w]
                    k   = max(15, int(min(w, h) * 0.6))
                    if k % 2 == 0: k += 1
                    cv_img[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (k, k), 0)
                count += len(plates)
                break
        except Exception:
            continue
    if count == 0:
        try:
            _, thresh   = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255,
                                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if (2.0 <= w / max(h, 1) <= 6.0
                        and (w_img * h_img) * 0.002 <= w * h <= (w_img * h_img) * 0.03
                        and h >= 15):
                    roi = cv_img[y:y+h, x:x+w]
                    k   = max(15, int(min(w, h) * 0.6))
                    if k % 2 == 0: k += 1
                    cv_img[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (k, k), 0)
                    count += 1
        except Exception:
            pass
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)), count


def detect_watermark_opencv(pil_img: Image.Image):
    try:
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        gray   = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        h, w   = gray.shape
        if h < 50 or w < 50:
            return False, 0, ""
        score, signals = 0, []
        edges_a = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 30, 100)
        lines   = cv2.HoughLinesP(edges_a, 1, np.pi / 180,
                                  threshold=40, minLineLength=40, maxLineGap=8)
        diag_ratio = 0.0
        if lines is not None and len(lines) > 20:
            angles = [abs(np.degrees(np.arctan2(ln[0][3]-ln[0][1], ln[0][2]-ln[0][0]))) % 180
                      for ln in lines]
            ang_arr = np.array(angles)
            diag_ratio = int(np.sum(((ang_arr>20)&(ang_arr<70))|((ang_arr>110)&(ang_arr<160)))) / max(len(angles), 1)
        if diag_ratio > 0.33:
            score += 40; signals.append(f"diagonal({diag_ratio:.2f})")
        blur_b = cv2.GaussianBlur(gray.astype(float), (21, 21), 0)
        hp     = np.clip(gray.astype(float) - blur_b, 0, 255)
        wm_m   = (hp > 8).astype(np.uint8)
        hp_ratio = float(np.sum(wm_m)) / max(h * w, 1)
        if 0.005 < hp_ratio < 0.35:
            G = 6; ch, cw = max(1, h//G), max(1, w//G)
            wa = np.array([float(np.sum(wm_m[r*ch:(r+1)*ch, c*cw:(c+1)*cw]))
                           for r in range(G) for c in range(G)])
            wn = wa / wa.max() if wa.max() > 0 else wa
            if float(1.0 - np.std(wn)) > 0.72: score += 30; signals.append("hp_uniform")
            if float(np.mean(wn > 0.25)) > 0.35: score += 20; signals.append("hp_coverage")
        total_edge_ratio = float(np.sum(edges_a > 0)) / max(h * w, 1)
        if 0.005 < total_edge_ratio < 0.20:
            G2 = 8; ch2, cw2 = max(1, h//G2), max(1, w//G2)
            ea = np.array([float(np.sum(edges_a[r*ch2:(r+1)*ch2, c*cw2:(c+1)*cw2] > 0))
                           for r in range(G2) for c in range(G2)])
            en = ea / ea.max() if ea.max() > 0 else ea
            if float(1.0 - np.std(en)) > 0.75: score += 20; signals.append("edge_uniform")
            if float(np.mean(en > 0.15)) > 0.30: score += 10; signals.append("edge_coverage")
        if score >= 60:
            return True, min(99, score), "+".join(signals)
    except Exception:
        pass
    return False, 0, ""


def compute_quality_score(pil_img: Image.Image) -> dict:
    w, h   = pil_img.size
    pixels = w * h
    if   pixels >= 2_073_600: score, grade = 100, "A"
    elif pixels >=   921_600: score, grade =  80, "B"
    elif pixels >=   480_000: score, grade =  60, "C"
    elif pixels >=   307_200: score, grade =  40, "D"
    else:                     score, grade =  20, "F"
    arr       = np.array(pil_img.convert("RGB"))
    gray      = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    return {"score": score, "grade": grade,
            "resolution": f"{w}x{h}", "pixels": pixels,
            "sharpness": round(sharpness, 1),
            "is_blurry": bool(sharpness < BLURRY_SHARPNESS_THRESHOLD)}


# ─────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    try:
        processor = SiglipProcessor.from_pretrained(MODEL_ID)
        model     = SiglipModel.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            ti = processor(text=ALL_PROMPTS,               return_tensors="pt", padding="max_length", truncation=True)
            tf = F.normalize(model.text_model(**ti).pooler_output, dim=-1)
            pi = processor(text=ALL_PRIVACY_PROMPTS,       return_tensors="pt", padding="max_length", truncation=True)
            pf = F.normalize(model.text_model(**pi).pooler_output, dim=-1)
            fi = processor(text=ALL_FRAUD_PROMPTS,         return_tensors="pt", padding="max_length", truncation=True)
            ff = F.normalize(model.text_model(**fi).pooler_output, dim=-1)
            qi = processor(text=ALL_QUALITY_SCORE_PROMPTS, return_tensors="pt", padding="max_length", truncation=True)
            qf = F.normalize(model.text_model(**qi).pooler_output, dim=-1)
        return processor, model, tf, pf, ff, qf
    except Exception as exc:
        st.error(f"Model load failed: {exc}")
        st.stop()


# ─────────────────────────────────────────────────────────────────
# DECODE
# ─────────────────────────────────────────────────────────────────
N_ROOM    = len(ALL_ROOM_PROMPTS)
N_STYLE   = len(ALL_STYLE_PROMPTS)
N_SPATIAL = len(ALL_SPATIAL_PROMPTS)


def _decode_room(sims):
    s = sims[:N_ROOM]
    cat_scores, idx = {}, 0
    for cat, prompts in ROOM_PROMPTS.items():
        cat_scores[cat] = float(s[idx: idx + len(prompts)].max())
        idx += len(prompts)
    probs     = F.softmax(torch.tensor(list(cat_scores.values())) * 100, dim=0)
    prob_dict = {c: float(p) for c, p in zip(cat_scores, probs)}
    return max(prob_dict, key=prob_dict.get), max(prob_dict.values()), prob_dict


def _decode_style(sims):
    s = sims[N_ROOM: N_ROOM + N_STYLE]
    style_scores, idx = {}, 0
    for style, prompts in STYLE_PROMPTS.items():
        style_scores[style] = float(s[idx: idx + len(prompts)].max())
        idx += len(prompts)
    probs     = F.softmax(torch.tensor(list(style_scores.values())) * 80, dim=0)
    prob_dict = {st: float(p) for st, p in zip(style_scores, probs)}
    best      = max(prob_dict, key=prob_dict.get)
    return best, prob_dict[best]


def detect_privacy_risks(img_feat, privacy_text_features) -> list:
    feat = img_feat.unsqueeze(0) if img_feat.dim() == 1 else img_feat
    with torch.no_grad():
        sims = (feat @ privacy_text_features.T).squeeze(0)
    risk_scores: dict = {}
    for i, rk in enumerate(PRIVACY_PROMPT_MAP):
        score = float(sims[i])
        if rk not in risk_scores or score > risk_scores[rk]:
            risk_scores[rk] = score
    detected = []
    for rk, score in risk_scores.items():
        if score >= RISK_THRESHOLD:
            detected.append({"key": rk, "score": round(score, 3),
                             "confidence": int(score * 100), "source": "siglip",
                             **RISK_META[rk]})
    detected.sort(key=lambda x: (SEVERITY_ORDER.get(x["severity"], 9), -x["score"]))
    return detected


def detect_fraud_risks(img_feat, fraud_text_features) -> list:
    feat = img_feat.unsqueeze(0) if img_feat.dim() == 1 else img_feat
    with torch.no_grad():
        sims = (feat @ fraud_text_features.T).squeeze(0)
    fraud_scores: dict = {}
    for i, fk in enumerate(FRAUD_PROMPT_MAP):
        score = float(sims[i])
        if fk not in fraud_scores or score > fraud_scores[fk]:
            fraud_scores[fk] = score
    detected = []
    for fk, score in fraud_scores.items():
        if score >= FRAUD_THRESHOLD:
            detected.append({"key": fk, "score": round(score, 3),
                             "confidence": int(score * 100), "source": "siglip",
                             **FRAUD_RISK_META[fk]})
    detected.sort(key=lambda x: (SEVERITY_ORDER.get(x["severity"], 9), -x["score"]))
    return detected


def compute_property_scores(img_feat, quality_text_features) -> dict:
    feat = img_feat.unsqueeze(0) if img_feat.dim() == 1 else img_feat
    with torch.no_grad():
        sims = (feat @ quality_text_features.T).squeeze(0)
    cat_scores: dict = {}
    for i, qk in enumerate(QUALITY_SCORE_PROMPT_MAP):
        score = float(sims[i])
        if qk not in cat_scores or score > cat_scores[qk]:
            cat_scores[qk] = score
    return {qk: max(0, min(100, int(cat_scores.get(qk, 0.0) * 100)))
            for qk in PROPERTY_QUALITY_SCORE_PROMPTS}


def get_fraud_verdict(fraud_risks: list) -> dict:
    if not fraud_risks:
        return {"verdict": "CLEAR", "color": "🟢", "action": "Safe to publish"}
    sevs     = [r["severity"] for r in fraud_risks]
    verdict, color, action = FRAUD_VERDICT.get(
        ("critical" in sevs, "high" in sevs, "medium" in sevs),
        ("SUSPICIOUS", "🟠", "Needs manual review")
    )
    return {"verdict": verdict, "color": color, "action": action}


def classify_batch(images, processor, model,
                   text_features, privacy_text_features,
                   fraud_text_features, quality_text_features):
    rgb = [img.convert("RGB") if img.mode != "RGB" else img for img in images]
    with torch.no_grad():
        inp  = processor(images=rgb, return_tensors="pt")
        out  = model.vision_model(**inp)
        feat = F.normalize(out.pooler_output, dim=-1)
        sims = feat @ text_features.T
    results = []
    for i in range(len(images)):
        s                 = sims[i]
        cat, conf, scores = _decode_room(s)
        style, s_conf     = _decode_style(s)
        priv_risks        = detect_privacy_risks(feat[i], privacy_text_features)
        fraud_risks       = detect_fraud_risks(feat[i], fraud_text_features)
        prop_scores       = compute_property_scores(feat[i], quality_text_features)
        emb               = feat[i].cpu().numpy()
        results.append((cat, conf, scores, style, s_conf,
                        priv_risks, fraud_risks, prop_scores, emb))
    return results


def check_duplicate(embedding, existing_ids, existing_matrix):
    if len(existing_ids) == 0 or existing_matrix.shape[0] == 0:
        return None, 0.0
    e     = embedding / (np.linalg.norm(embedding) + 1e-8)
    mat_n = existing_matrix / (np.linalg.norm(existing_matrix, axis=1, keepdims=True) + 1e-8)
    sims  = mat_n @ e
    max_idx = int(np.argmax(sims))
    max_sim = float(sims[max_idx])
    if max_sim >= DUPLICATE_SIM_THRESHOLD:
        return existing_ids[max_idx], max_sim
    return None, 0.0


def semantic_search(query: str, processor, model, all_rows: list, matrix: np.ndarray, top_k: int = 30) -> list:
    if not query.strip() or len(all_rows) == 0 or matrix.shape[0] == 0:
        return []
    with torch.no_grad():
        ti  = processor(text=[query.strip()], return_tensors="pt", padding="max_length", truncation=True)
        qv  = F.normalize(model.text_model(**ti).pooler_output, dim=-1)
    q_np    = qv.squeeze(0).cpu().numpy().astype(np.float32)
    q_np    = q_np / (np.linalg.norm(q_np) + 1e-8)
    mat_n   = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    sims    = mat_n @ q_np
    ranked  = np.argsort(sims)[::-1][:top_k]
    results = []
    for idx in ranked:
        row = dict(all_rows[idx])
        row["search_score"] = round(float(sims[idx]), 3)
        results.append(row)
    return results


def get_filename_prefix(filename: str) -> str:
    stem = filename.rsplit(".", 1)[0]
    if "_" in stem:
        return stem.split("_")[0]
    return stem


# ─────────────────────────────────────────────────────────────────
# UI HELPERS — styled HTML components
# ─────────────────────────────────────────────────────────────────
def badge_html(text: str, color: str = "#C9A84C") -> str:
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:99px;'
        f'background:rgba({",".join(str(int(color.lstrip("#")[i:i+2],16)) for i in (0,2,4))},0.15);'
        f'border:1px solid {color}44;color:{color};font-size:0.72rem;'
        f'font-family:\'DM Sans\',sans-serif;letter-spacing:0.05em;">{text}</span>'
    )


def section_header(icon: str, title: str, subtitle: str = "") -> None:
    sub = f'<p style="margin:0;color:#8A8FA8;font-size:0.82rem;font-family:\'DM Sans\',sans-serif;">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""<div style="margin-bottom:1.2rem;">
          <h2 style="margin:0;font-family:'Playfair Display',serif;
               background:linear-gradient(135deg,#C9A84C,#E8C96A);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               font-size:1.5rem;">{icon} {title}</h2>
          {sub}
        </div>""",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────
# CARD
# ─────────────────────────────────────────────────────────────────
def pil_from_b64(b64_str: str) -> Image.Image:
    data = base64.b64decode(b64_str.split(",")[-1] if "," in b64_str else b64_str)
    return Image.open(io.BytesIO(data))


def render_card(data: dict, card_idx: int = 0, show_delete: bool = False):
    filename      = data.get("filename", "")
    img_src       = data.get("image") or data.get("image_b64", "")
    cat           = data.get("category", "other")
    conf          = data.get("confidence", 0.0)
    style         = data.get("style", "Unknown")
    style_conf    = data.get("style_conf", 0.8)
    pscores       = data.get("property_scores", {})
    quality       = data.get("quality", {})
    privacy_risks = data.get("privacy_risks", [])
    fraud_risks   = data.get("fraud_risks", [])
    blur_log      = data.get("blur_log", [])
    face_count    = data.get("face_count", 0)
    is_dup        = data.get("is_duplicate", False)
    dup_sim       = data.get("dup_sim", 0.0)
    img_id        = data.get("id")
    meta          = CATEGORY_META.get(cat, CATEGORY_META["other"])

    with st.container(border=True):
        if isinstance(img_src, Image.Image):
            st.image(img_src, use_container_width=True)
        else:
            try:
                st.image(pil_from_b64(img_src), use_container_width=True)
            except Exception:
                st.warning("Image unavailable")

        # filename + category badge row
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:6px;margin:4px 0;">'
            f'<span style="font-size:0.73rem;color:#8A8FA8;font-family:\'DM Sans\',sans-serif;'
            f'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;">📄 {filename}</span>'
            f'{badge_html(meta["icon"]+" "+meta["label"])}</div>',
            unsafe_allow_html=True,
        )

        if is_dup:
            st.error(f"⚠️ DUPLICATE — {int(dup_sim * 100)}% match · Not saved")
        if quality.get("is_blurry"):
            st.warning(f"⚠️ Blurry (sharpness: {quality.get('sharpness', 0)})")
        if face_count > 0:
            st.caption(f"🔒 {face_count} face(s) blurred")
        for b in blur_log:
            st.caption(f"🔵 {b}")

        st.progress(min(conf, 1.0), text=f"Room  {int(conf * 100)}%")

        # style badge
        st.markdown(badge_html(f"🎨 {style}", "#2EC4B6"), unsafe_allow_html=True)
        st.progress(min(style_conf, 1.0), text=f"Style  {int(style_conf * 100)}%")
        st.divider()

        c1, c2 = st.columns(2)
        c1.metric("💎 Luxury",       f"{pscores.get('luxury', 0)}%")
        c2.metric("✨ Cleanliness",   f"{pscores.get('cleanliness', 0)}%")
        c3, c4 = st.columns(2)
        c3.metric("📐 Spaciousness",  f"{pscores.get('spaciousness', 0)}%")
        c4.metric("💡 Brightness",    f"{pscores.get('brightness', 0)}%")
        st.divider()

        q_score = quality.get("score", 0)
        res     = quality.get("resolution", "")
        delta   = f"Grade {quality.get('grade', '?')}" + (f"  ·  {res}" if res else "")
        st.metric("📊 Overall Quality", f"{q_score}/100", delta)

        if quality.get("is_blurry"):
            st.warning("⚠️ Blurry — privacy & fraud checks skipped")
        else:
            if privacy_risks:
                n_crit = sum(1 for r in privacy_risks if r.get("severity") == "critical")
                if n_crit > 0:
                    st.error(f"🚨 {len(privacy_risks)} privacy risk(s) — {n_crit} CRITICAL")
                else:
                    st.warning(f"⚠️ {len(privacy_risks)} privacy risk(s)")
                for r in privacy_risks:
                    badge = "🔴" if r["severity"] == "critical" else "🟠" if r["severity"] == "high" else "🟡"
                    src   = " *(OpenCV)*" if r.get("source") == "opencv" else ""
                    st.caption(f"{badge} {r['icon']} {r['label']}{src}")
            else:
                st.success("🛡️ Privacy: Clear")

            fv = get_fraud_verdict(fraud_risks)
            if fv["verdict"] == "CLEAR":
                st.success("🔍 Fraud: Clear")
            elif fv["verdict"] == "SUSPICIOUS":
                st.warning("🔍 Fraud: SUSPICIOUS")
            else:
                st.error(f"🔍 Fraud: FRAUDULENT — {fv['action']}")
            for r in fraud_risks:
                badge = "🔴" if r["severity"] == "critical" else "🟠" if r["severity"] == "high" else "🟡"
                src   = " *(OpenCV)*" if r.get("source") == "opencv" else ""
                st.caption(f"{badge} {r['icon']} {r['label']}{src}")

        if show_delete and img_id is not None:
            st.divider()
            if st.button("🗑️ Remove", key=f"del_{card_idx}_{img_id}_{filename}",
                         use_container_width=True):
                return img_id

    return None


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_db()
    db_stats = get_db_stats()

    # ── Sidebar ───────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            '<h1 style="font-family:\'Playfair Display\',serif;'
            'background:linear-gradient(135deg,#C9A84C,#E8C96A);'
            '-webkit-background-clip:text;-webkit-text-fill-color:transparent;'
            'font-size:1.4rem;margin-bottom:0.2rem;">PropVision-X</h1>'
            '<p style="color:#8A8FA8;font-size:0.75rem;margin-top:0;'
            'font-family:\'DM Sans\',sans-serif;letter-spacing:0.08em;">ELITE · AI PROPERTY INTELLIGENCE</p>',
            unsafe_allow_html=True,
        )
        st.metric("Total Images", db_stats["total"])
        cats = db_stats.get("categories", {})
        if cats:
            cat_display = "  ".join(
                f"{CATEGORY_META.get(k, CATEGORY_META['other'])['icon']} {v}"
                for k, v in cats.items()
            )
            st.caption(cat_display)
        st.divider()

        st.markdown('<p style="color:#8A8FA8;font-size:0.72rem;text-transform:uppercase;'
                    'letter-spacing:0.1em;font-family:\'DM Sans\',sans-serif;">Maintenance</p>',
                    unsafe_allow_html=True)

        if st.button("⚡ Remove Duplicates", use_container_width=True, key="btn_dedup"):
            with st.spinner("Scanning..."):
                n = remove_duplicates_from_db()
            st.success(f"Removed {n} duplicate(s)") if n > 0 else st.info("No duplicates.")
            if n > 0: st.rerun()

        if st.button("⬜ Remove Blurry", use_container_width=True, key="btn_blurry"):
            with st.spinner("Scanning..."):
                n = remove_blurry_images_from_db()
            st.success(f"Removed {n} blurry image(s)") if n > 0 else st.info("None found.")
            if n > 0: st.rerun()

        if st.button("🔏 Remove Fraud", use_container_width=True, key="btn_fraud"):
            with st.spinner("Scanning..."):
                n = remove_fraud_images_from_db()
            st.success(f"Removed {n} fraud image(s)") if n > 0 else st.info("None found.")
            if n > 0: st.rerun()

        st.divider()
        if st.button("🚨 Clear All", use_container_width=True, key="btn_clear"):
            clear_database()
            st.rerun()

        st.markdown(
            '<div style="margin-top:2rem;padding:0.8rem;border-radius:10px;'
            'border:1px solid rgba(201,168,76,0.2);background:rgba(201,168,76,0.05);">'
            '<p style="color:#8A8FA8;font-size:0.7rem;margin:0;font-family:\'DM Sans\',sans-serif;">'
            '🏆 EXL Datathon PS-D2<br>Team: Data Dominators<br>'
            'SigLIP · SQLite · OpenCV</p></div>',
            unsafe_allow_html=True,
        )

    # ── Load model ────────────────────────────────────────────────
    with st.spinner("⚡ Loading AI Engine..."):
        processor, model, text_features, \
            privacy_text_features, fraud_text_features, \
            quality_text_features = load_model()

    existing_ids, existing_matrix = load_all_embeddings()

    # ── Hero Header ───────────────────────────────────────────────
    st.markdown(
        """<div style="margin-bottom:1.5rem;">
          <h1 style="margin-bottom:0.2rem;">🏠 Property Intelligence Dashboard</h1>
          <p style="color:#8A8FA8;font-family:'DM Sans',sans-serif;font-size:0.9rem;margin:0;">
            AI-powered property photo analysis &nbsp;·&nbsp; Privacy Shield &nbsp;·&nbsp;
            Fraud Detection &nbsp;·&nbsp; Semantic Search
          </p>
        </div>""",
        unsafe_allow_html=True,
    )

    # Stats bar
    total = db_stats["total"]
    cats  = db_stats.get("categories", {})
    n_priv  = 0
    n_fraud = 0
    try:
        rows_tmp, _ = load_all_rows()
        n_priv  = sum(1 for r in rows_tmp if len(r.get("privacy_risks",  [])) > 0)
        n_fraud = sum(1 for r in rows_tmp if len(r.get("fraud_risks", [])) > 0)
    except Exception:
        pass

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("📸 Total Images",   total)
    sc2.metric("🏷️ Room Types",     len(cats))
    sc3.metric("🛡️ Privacy Alerts", n_priv,  delta="flagged" if n_priv else "clear")
    sc4.metric("🔍 Fraud Alerts",   n_fraud, delta="flagged" if n_fraud else "clear")
    st.divider()

    tab_upload, tab_browse, tab_sequence, tab_search = st.tabs([
        "📤  Upload & Analyse",
        "📂  Browse & Manage",
        "🔢  Room Sequence",
        "🔎  Smart Search",
    ])

    # ══════════════════════════════════════════════════════════════
    # TAB 1 — UPLOAD & ANALYSE
    # ══════════════════════════════════════════════════════════════
    with tab_upload:
        section_header("📤", "Upload & Analyse",
                       "Drop property images below — AI analyses room type, style, quality, privacy risks and fraud signals instantly.")

        files = st.file_uploader(
            "Drag & drop images here or click to browse",
            type=["jpg", "png", "jpeg"],
            accept_multiple_files=True,
            label_visibility="visible",
        )
        enable_privacy = st.checkbox("🛡️  Enable Privacy Shield (auto-blur faces & number plates)", value=True)

        if not files:
            st.markdown(
                '<div style="text-align:center;padding:2rem;color:#8A8FA8;'
                'font-family:\'DM Sans\',sans-serif;font-size:0.88rem;">'
                '⬆️  Upload JPG / PNG images to begin analysis</div>',
                unsafe_allow_html=True,
            )
        elif st.button("⚡  Analyse Images", type="primary", key="btn_analyze", use_container_width=True):
            results = []
            prog    = st.progress(0, text="Initialising AI engine...")
            existing_ids, existing_matrix = load_all_embeddings()

            for i, f in enumerate(files):
                prog.progress((i + 1) / len(files), text=f"Analysing {f.name} ({i+1}/{len(files)})...")
                try:
                    img = Image.open(io.BytesIO(f.read())).convert("RGB")
                    img.thumbnail((512, 512))
                    quality     = compute_quality_score(img)
                    display_img = img.copy()
                    face_count  = 0
                    blur_log    = []
                    n_plates    = 0

                    if enable_privacy:
                        display_img, face_count = blur_faces(display_img)
                        display_img, n_plates   = detect_and_blur_license_plates(display_img)
                        if n_plates > 0:
                            blur_log.append(f"{n_plates} plate(s) blurred")

                    batch_res = classify_batch(
                        [img], processor, model,
                        text_features, privacy_text_features,
                        fraud_text_features, quality_text_features
                    )
                    (cat, conf, scores, style, s_conf,
                     priv_risks, fraud_risks, prop_scores, emb) = batch_res[0]

                    wm_detected, wm_conf, wm_detail = detect_watermark_opencv(img)
                    if wm_detected:
                        if not any(r["key"] == "watermark_visible" for r in fraud_risks):
                            fraud_risks.append({
                                "key": "watermark_visible", "score": round(wm_conf/100, 2),
                                "confidence": wm_conf, "source": "opencv",
                                **FRAUD_RISK_META["watermark_visible"],
                            })
                            blur_log.append(f"Watermark detected (OpenCV: {wm_detail})")

                    if n_plates > 0:
                        if not any(r["key"] == "car_number_plate" for r in priv_risks):
                            priv_risks.append({
                                "key": "car_number_plate", "score": 1.0,
                                "confidence": 100, "source": "opencv",
                                **RISK_META["car_number_plate"],
                            })

                    dup_id, dup_sim = check_duplicate(emb, existing_ids, existing_matrix)
                    is_dup = dup_id is not None
                    new_id = None

                    if not is_dup:
                        new_id = save_to_db(
                            f.name, cat, conf, style, scores,
                            {}, quality, face_count,
                            priv_risks, blur_log, fraud_risks,
                            prop_scores, False, 0.0,
                            display_img, emb
                        )
                        existing_ids.append(new_id)
                        if existing_matrix.shape[0] == 0:
                            existing_matrix = emb.reshape(1, -1)
                        else:
                            existing_matrix = np.vstack([existing_matrix, emb])

                    results.append({
                        "id": new_id, "filename": f.name, "image": display_img,
                        "category": cat, "confidence": conf, "all_scores": scores,
                        "style": style, "style_conf": s_conf, "quality": quality,
                        "face_count": face_count, "blur_log": blur_log,
                        "privacy_risks": priv_risks, "fraud_risks": fraud_risks,
                        "property_scores": prop_scores,
                        "is_duplicate": is_dup, "dup_sim": dup_sim,
                    })
                except Exception as exc:
                    st.error(f"Error processing {f.name}: {exc}")

            prog.empty()
            section_header("✅", "Analysis Results", f"{len(results)} image(s) processed")
            cols_r = st.columns(3)
            for idx, item in enumerate(results):
                with cols_r[idx % 3]:
                    render_card(item, card_idx=idx)

    # ══════════════════════════════════════════════════════════════
    # TAB 2 — BROWSE & MANAGE
    # ══════════════════════════════════════════════════════════════
    with tab_browse:
        section_header("📂", "Database Library",
                       "All analysed images stored locally. Click remove to delete individual entries.")
        db_now = get_db_stats()

        if db_now["total"] == 0:
            st.info("Database empty — upload images in the Upload tab first.")
        else:
            rows, _ = load_all_rows()
            st.caption(f"{len(rows)} image(s) in database")
            cols_b  = st.columns(3)
            for idx, row in enumerate(rows):
                with cols_b[idx % 3]:
                    action = render_card(row, card_idx=idx, show_delete=True)
                    if action:
                        delete_image_from_db(action)
                        st.rerun()

    # ══════════════════════════════════════════════════════════════
    # TAB 3 — ROOM SEQUENCE VIEW
    # ══════════════════════════════════════════════════════════════
    with tab_sequence:
        section_header("🔢", "Room Sequence View",
                       "Images grouped by filename prefix, arranged in walk-through order: Exterior → Hall → Living → Kitchen → Bedroom → Bathroom → Pooja Room")

        db_now3 = get_db_stats()
        if db_now3["total"] == 0:
            st.info("Database empty — upload images first.")
        else:
            all_rows, _ = load_all_rows()

            groups: dict = defaultdict(list)
            for row in all_rows:
                prefix = get_filename_prefix(row["filename"])
                groups[prefix].append(row)

            def natural_sort_key(k):
                return (0, int(k)) if k.isdigit() else (1, k.lower())

            sorted_prefixes = sorted(groups.keys(), key=natural_sort_key)

            st.info(f"Found **{len(sorted_prefixes)} house group(s)** from **{db_now3['total']} image(s)**")

            for house_num, prefix in enumerate(sorted_prefixes, start=1):
                house_rows = groups[prefix]
                sequenced = sorted(
                    house_rows,
                    key=lambda r: (
                        ROOM_SEQUENCE_ORDER.get(r.get("category", "other"), 99),
                        -r.get("quality", {}).get("score", 0)
                    )
                )

                st.divider()
                room_icons = "  ".join(
                    CATEGORY_META.get(r.get("category", "other"), CATEGORY_META["other"])["icon"]
                    for r in sequenced
                )
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:0.5rem;">'
                    f'<h3 style="margin:0;font-family:\'Playfair Display\',serif;color:#C9A84C;">'
                    f'House {prefix}</h3>'
                    f'<span style="color:#8A8FA8;font-size:0.82rem;font-family:\'DM Sans\',sans-serif;">'
                    f'{len(sequenced)} photo(s) · {room_icons}</span></div>',
                    unsafe_allow_html=True,
                )

                present_cats = {r.get("category", "other") for r in sequenced}
                all_expected = [
                    ("exterior",    "🏠", "Exterior"),
                    ("other",       "🚪", "Entrance"),
                    ("living_room", "🛋️", "Living Room"),
                    ("kitchen",     "🍳", "Kitchen"),
                    ("bedroom",     "🛏️", "Bedroom"),
                    ("bathroom",    "🚿", "Bathroom"),
                    ("pooja_room",  "🪔", "Pooja Room"),
                ]
                missing = [f"{icon} {label}" for cat, icon, label in all_expected if cat not in present_cats]
                if missing:
                    st.warning("⚠️ Missing: " + "  ·  ".join(missing))

                cols_s    = st.columns(3)
                col_track = 0

                for seq_pos, row in enumerate(sequenced, start=1):
                    cat   = row.get("category", "other")
                    meta  = CATEGORY_META.get(cat, CATEGORY_META["other"])
                    pos   = ROOM_SEQUENCE_ORDER.get(cat, 99)
                    label = SEQUENCE_LABELS.get(pos, "📦 Other")
                    conf  = row.get("confidence", 0.0)
                    q     = row.get("quality", {})

                    with cols_s[col_track % 3]:
                        with st.container(border=True):
                            st.markdown(
                                f'<div style="margin-bottom:4px;">'
                                f'{badge_html(f"Step {seq_pos}")}'
                                f'&nbsp;{badge_html(label, "#2EC4B6")}</div>',
                                unsafe_allow_html=True,
                            )
                            try:
                                st.image(pil_from_b64(row["image_b64"]), use_container_width=True)
                            except Exception:
                                st.warning("Image unavailable")
                            st.caption(f"📄 {row['filename']}")
                            st.markdown(f"**{meta['icon']} {meta['label']}**")
                            st.progress(min(conf, 1.0), text=f"Confidence: {int(conf * 100)}%")
                            st.markdown(f"🎨 {row.get('style', 'Unknown')}")
                            st.metric("📊 Quality", f"{q.get('score', 0)}/100", f"Grade {q.get('grade', '?')}")
                            if q.get("is_blurry"):
                                st.warning(f"⚠️ Blurry ({q.get('sharpness', 0)})")

                    col_track += 1

    # ══════════════════════════════════════════════════════════════
    # TAB 4 — SMART SEMANTIC SEARCH
    # ══════════════════════════════════════════════════════════════
    with tab_search:
        section_header("🔎", "Smart AI Search",
                       "Type anything in natural language — the AI understands meaning, not just keywords.")

        db_s = get_db_stats()
        if db_s["total"] == 0:
            st.info("Database is empty — upload images first.")
        else:
            all_rows_s, matrix_s = load_all_rows()

            # Search bar
            search_query = st.text_input(
                "What are you looking for?",
                placeholder="modular kitchen  ·  south indian bedroom  ·  pooja room with diyas  ·  bright living room  ·  luxury bathroom",
                key="sem_query",
            )

            # Quick chips
            st.markdown('<p style="color:#8A8FA8;font-size:0.78rem;font-family:\'DM Sans\',sans-serif;'
                        'margin:0.3rem 0 0.4rem;text-transform:uppercase;letter-spacing:0.06em;">Try these</p>',
                        unsafe_allow_html=True)
            chip_cols = st.columns(7)
            chips = ["pooja room", "modular kitchen", "luxury bathroom",
                     "south indian bedroom", "bright living room",
                     "exterior with garden", "spacious hall"]
            for ci, chip in enumerate(chips):
                if chip_cols[ci].button(chip, key=f"sem_chip_{ci}", use_container_width=True):
                    search_query = chip

            # Optional filters
            with st.expander("⚙️  Optional filters", expanded=False):
                fc1, fc2, fc3 = st.columns(3)
                grade_options  = ["All", "A (100)", "B (80)", "C (60)", "D (40)", "F (20)"]
                sel_grade      = fc1.selectbox("Min Quality Grade", grade_options, key="sem_grade")
                fraud_clear    = fc2.checkbox("Fraud-Free only",    value=False, key="sem_fraud")
                privacy_clear  = fc3.checkbox("Privacy-Clear only", value=False, key="sem_priv")
                fc4, fc5       = st.columns(2)
                min_luxury     = fc4.slider("Min Luxury %",     0, 100, 0, 5, key="sem_lux")
                min_brightness = fc5.slider("Min Brightness %", 0, 100, 0, 5, key="sem_bright")

            c_k, c_btn = st.columns([2, 1])
            top_k  = c_k.slider("Max results", 3, 30, 9, 3, key="sem_topk")
            run_sem = c_btn.button("🔎  Search", type="primary", key="sem_run", use_container_width=True)

            if run_sem and search_query and search_query.strip():
                with st.spinner(f'🔍 Searching for "{search_query}"...'):
                    raw = semantic_search(
                        search_query, processor, model,
                        all_rows_s, matrix_s, top_k=top_k * 3,
                    )

                grade_min_score = {
                    "All": 0, "A (100)": 100, "B (80)": 80,
                    "C (60)": 60, "D (40)": 40, "F (20)": 20,
                }
                min_score = grade_min_score.get(sel_grade, 0)

                filtered = []
                for row in raw:
                    q  = row.get("quality", {})
                    ps = row.get("property_scores", {})
                    if q.get("score", 0) < min_score:                          continue
                    if fraud_clear   and len(row.get("fraud_risks",   [])) > 0: continue
                    if privacy_clear and len(row.get("privacy_risks", [])) > 0: continue
                    if ps.get("luxury",     0) < min_luxury:                   continue
                    if ps.get("brightness", 0) < min_brightness:               continue
                    filtered.append(row)
                    if len(filtered) >= top_k:
                        break

                st.divider()
                if not filtered:
                    st.warning("No matching images found. Try a different query or relax filters.")
                else:
                    st.success(
                        f"**{len(filtered)}** best match(es) for **\"{search_query}\"** "
                        f"out of {db_s['total']} images."
                    )
                    cols_sem = st.columns(3)
                    for idx, row in enumerate(filtered):
                        cat   = row.get("category", "other")
                        meta  = CATEGORY_META.get(cat, CATEGORY_META["other"])
                        q     = row.get("quality", {})
                        ps    = row.get("property_scores", {})
                        score = row.get("search_score", 0.0)
                        fv    = get_fraud_verdict(row.get("fraud_risks", []))

                        with cols_sem[idx % 3]:
                            with st.container(border=True):
                                try:
                                    st.image(pil_from_b64(row["image_b64"]), use_container_width=True)
                                except Exception:
                                    st.warning("Image unavailable")

                                # Match score with gold bar
                                st.progress(min(max(score, 0.0), 1.0),
                                            text=f"AI Match: {int(score * 100)}%")
                                st.markdown(
                                    f'<div style="display:flex;gap:6px;align-items:center;margin:4px 0;">'
                                    f'<span style="font-size:0.72rem;color:#8A8FA8;font-family:\'DM Sans\',sans-serif;'
                                    f'overflow:hidden;text-overflow:ellipsis;flex:1;">📄 {row["filename"]}</span>'
                                    f'{badge_html(meta["icon"]+" "+meta["label"])}</div>',
                                    unsafe_allow_html=True,
                                )
                                st.markdown(badge_html(f"🎨 {row.get('style', 'Unknown')}", "#2EC4B6"),
                                            unsafe_allow_html=True)

                                m1, m2, m3, m4 = st.columns(4)
                                m1.metric("📊", f"{q.get('score',0)}", f"Gr {q.get('grade','?')}")
                                m2.metric("💎", f"{ps.get('luxury',0)}%")
                                m3.metric("✨", f"{ps.get('cleanliness',0)}%")
                                m4.metric("💡", f"{ps.get('brightness',0)}%")

                                if len(row.get("privacy_risks", [])) == 0:
                                    st.success("🛡️ Privacy: Clear")
                                else:
                                    st.warning(f"⚠️ {len(row.get('privacy_risks',[]))} risk(s)")

                                if fv["verdict"] == "CLEAR":
                                    st.success("🔍 Fraud: Clear")
                                elif fv["verdict"] == "SUSPICIOUS":
                                    st.warning("🔍 Suspicious")
                                else:
                                    st.error("🔍 FRAUDULENT")

                                if q.get("is_blurry"):
                                    st.warning("⚠️ Blurry")

            elif run_sem and not (search_query and search_query.strip()):
                st.warning("Please type something to search.")

    # ── Footer ────────────────────────────────────────────────────
    st.markdown(
        f'<div style="margin-top:2rem;padding:1rem 1.5rem;border-top:1px solid rgba(201,168,76,0.15);'
        f'display:flex;justify-content:space-between;align-items:center;">'
        f'<span style="font-family:\'Playfair Display\',serif;color:#C9A84C;font-size:0.9rem;">'
        f'PropVision-X Elite</span>'
        f'<span style="color:#8A8FA8;font-size:0.72rem;font-family:\'DM Sans\',sans-serif;">'
        f'Data Dominators · EXL Datathon PS-D2 · SigLIP · SQLite · OpenCV · '
        f'{_dt.datetime.now().strftime("%d %b %Y %H:%M")}</span></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
