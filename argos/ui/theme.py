"""The Argos look: a near-black dashboard with rounded panels, a violet-to-coral hero and lime accents.

Every colour is a named constant so ``tests/test_theme.py`` and ``docs/ACCESSIBILITY.md`` can measure the
WCAG contrast of each text/background pair. The stylesheet is one constant string: no user data is ever
interpolated into it, so injecting it as HTML is safe. No external fonts are fetched; the font stack falls
back to the reader's system UI font.
"""

from __future__ import annotations

import streamlit as st

# --- Palette ---------------------------------------------------------------------------------------------
BG = "#0B0B0F"  # page background (near-black)
PANEL = "#16161C"  # sidebar, tab bar, expanders (matches secondaryBackgroundColor in config.toml)
CARD = "#1E1E26"  # metric and stock cards
BORDER = "#2C2C36"  # hairline borders (decorative; every control also has a text label)
TEXT = "#F5F5F7"  # body text (off-white)
MUTED = "#A1A1AA"  # secondary text: captions, labels, axis ticks
LIME = "#E4FC7C"  # accent: primary button, active tab, the stock's line on the chart
INK = "#0B0B0F"  # text drawn on lime
WHITE = "#FFFFFF"

# The hero gradient: deep purple -> violet -> a burnt-coral glow in the top-right corner. The glow is dark
# enough that white text stays above 4.5:1 even at its brightest point, so text may sit anywhere on it.
HERO_DEEP = "#1A1238"
HERO_VIOLET = "#5B3B9E"
HERO_GLOW = "#B5523C"
HERO_STOPS = (HERO_DEEP, HERO_VIOLET, HERO_GLOW)
HERO_MUTED = "#FAF8FF"  # secondary text on the hero
HERO_CHIP = "#24194A"  # solid fill behind the hero's fact chips and badge

# Up/down accents on dark cards; a ▲/▼ symbol and a word always travel with them (never colour alone).
UP_GREEN = "#6EE7A0"
DOWN_RED = "#FF8A80"

FONT_STACK = (
    'Inter, Manrope, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
)

# WCAG 2.1 thresholds.
AA_TEXT = 4.5  # body text
AA_LARGE = 3.0  # large text (>= 24px, or >= 18.66px bold) and UI components
_LINEAR_CUTOFF = 0.03928
_LINEAR_DIVISOR = 12.92
_GAMMA_OFFSET, _GAMMA_SCALE, _GAMMA = 0.055, 1.055, 2.4
_LUMA = (0.2126, 0.7152, 0.0722)
_FLARE = 0.05
_HEX_DIGITS = 6
_CHANNEL_MAX = 255

# Text/background pairs that appear on the page, with the WCAG level each must meet.
CONTRAST_PAIRS: list[tuple[str, str, str, float]] = [
    ("Body text on page", TEXT, BG, AA_TEXT),
    ("Body text on panels/sidebar", TEXT, PANEL, AA_TEXT),
    ("Body text on cards", TEXT, CARD, AA_TEXT),
    ("Muted text on page", MUTED, BG, AA_TEXT),
    ("Muted text on panels", MUTED, PANEL, AA_TEXT),
    ("Muted text on cards", MUTED, CARD, AA_TEXT),
    ("Dark text on lime (primary button, active tab)", INK, LIME, AA_TEXT),
    ("Lime accent on page (focus, chart line)", LIME, BG, AA_LARGE),
    ("White text on hero, darkest stop", WHITE, HERO_DEEP, AA_TEXT),
    ("White text on hero, violet stop", WHITE, HERO_VIOLET, AA_TEXT),
    ("White text on hero, coral glow", WHITE, HERO_GLOW, AA_TEXT),
    ("Muted hero text on coral glow", HERO_MUTED, HERO_GLOW, AA_TEXT),
    ("Muted hero text on violet stop", HERO_MUTED, HERO_VIOLET, AA_TEXT),
    ("White text on hero chips", WHITE, HERO_CHIP, AA_TEXT),
    ("Lime chart line on violet stop", LIME, HERO_VIOLET, AA_LARGE),
    ("White chart line on violet stop", WHITE, HERO_VIOLET, AA_LARGE),
    ("Up text on cards", UP_GREEN, CARD, AA_TEXT),
    ("Down text on cards", DOWN_RED, CARD, AA_TEXT),
]


def _channel(value: int) -> float:
    """One sRGB channel (0-255) to linear light."""
    c = value / _CHANNEL_MAX
    return c / _LINEAR_DIVISOR if c <= _LINEAR_CUTOFF else ((c + _GAMMA_OFFSET) / _GAMMA_SCALE) ** _GAMMA


def relative_luminance(hex_colour: str) -> float:
    """WCAG 2.1 relative luminance of a ``#RRGGBB`` colour."""
    digits = hex_colour.lstrip("#")
    if len(digits) != _HEX_DIGITS:
        raise ValueError(f"expected #RRGGBB, got {hex_colour!r}")
    rgb = [int(digits[i : i + 2], 16) for i in range(0, _HEX_DIGITS, 2)]
    return sum(w * _channel(c) for w, c in zip(_LUMA, rgb, strict=True))


def contrast_ratio(foreground: str, background: str) -> float:
    """WCAG contrast ratio between two colours (1.0 to 21.0, order does not matter)."""
    hi, lo = sorted((relative_luminance(foreground), relative_luminance(background)), reverse=True)
    return (hi + _FLARE) / (lo + _FLARE)


# --- Stylesheet ------------------------------------------------------------------------------------------
# data-testid selectors are Streamlit's public-ish hooks (1.68); class names are avoided because they change.
THEME_CSS = f"""<style>
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, [data-testid="stSidebar"] {{
  font-family: {FONT_STACK};
}}
.stApp {{ background: {BG}; }}
.stApp h1, .stApp h2, .stApp h3 {{ font-weight: 500; letter-spacing: -0.02em; }}
.stApp h2 {{ font-size: 1.7rem; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {MUTED}; opacity: 1; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.5rem; max-width: 1400px; }}

/* Rounded panels */
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"] details,
[data-testid="stForm"], [data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: 24px; }}
[data-testid="stExpander"] details {{ background: {PANEL}; border: 1px solid {BORDER}; overflow: hidden; }}
[data-testid="stExpander"] summary {{ padding: 0.9rem 1.2rem; }}
[data-testid="stForm"] {{ background: {CARD}; border: 1px solid {BORDER}; padding: 1.2rem 1.4rem; }}
[data-testid="stDataFrame"] {{ overflow: hidden; border: 1px solid {BORDER}; }}
[data-testid="stAlertContainer"] {{ border-radius: 20px; }}
.stApp input, .stApp textarea, [data-baseweb="select"] > div {{ border-radius: 14px !important; }}

/* Metrics as dark cards */
[data-testid="stMetric"] {{
  background: {CARD}; border: 1px solid {BORDER}; border-radius: 24px; padding: 1.1rem 1.3rem; height: 100%;
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.85rem; }}
[data-testid="stMetricLabel"] *, [data-testid="stMetricDelta"] * {{
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}}
[data-testid="stMetricDelta"] {{ height: auto !important; }}
[data-testid="stMetricValue"] {{ font-weight: 300; letter-spacing: -0.02em; }}

/* Pill buttons */
.stApp button[data-testid^="stBaseButton"] {{ border-radius: 999px; font-weight: 500; padding: 0.45rem 1.2rem; }}
.stApp button[data-testid="stBaseButton-primary"] {{ background: {LIME}; color: {INK}; border: 1px solid {LIME}; }}
.stApp button[data-testid="stBaseButton-primary"] p {{ color: {INK}; }}
.stApp button[data-testid="stBaseButton-primary"]:hover {{ filter: brightness(0.92); color: {INK}; }}
.stApp button[data-testid="stBaseButton-secondary"],
.stApp button[data-testid="stBaseButton-secondaryFormSubmit"] {{
  background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER};
}}
.stApp button[data-testid="stBaseButton-secondary"]:hover,
.stApp button[data-testid="stBaseButton-secondaryFormSubmit"]:hover {{ border-color: {LIME}; color: {TEXT}; }}
.stApp button:focus-visible {{ outline: 2px solid {LIME}; outline-offset: 2px; }}

/* Segmented controls (chart window) */
[data-testid="stButtonGroup"] [role="radiogroup"] button {{
  border-radius: 999px !important; background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER};
  margin-right: 0.35rem; min-width: 3.2rem;
}}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{
  background: {LIME} !important; color: {INK} !important; border-color: {LIME} !important;
}}
[data-testid="stButtonGroup"] button[aria-checked="true"] p {{ color: {INK}; font-weight: 600; }}

/* Tabs as a segmented pill toggle (Streamlit 1.68 draws each tab as div[data-testid="stTab"]) */
[data-testid="stTabs"] [role="tablist"] {{
  background: {PANEL}; border: 1px solid {BORDER}; border-radius: 999px; padding: 5px; gap: 4px;
  overflow-x: auto; scrollbar-width: none;
}}
[data-testid="stTab"] {{ border-radius: 999px; padding: 0.45rem 1rem; height: auto; white-space: nowrap; }}
[data-testid="stTab"] p {{ font-size: 0.92rem; color: {TEXT}; }}
[data-testid="stTab"] > div:not([data-testid]) {{ display: none; }}
[data-testid="stTab"]:hover {{ background: {CARD}; }}
[data-testid="stTab"][aria-selected="true"] {{ background: {LIME}; }}
[data-testid="stTab"][aria-selected="true"] p {{ color: {INK}; font-weight: 600; }}
[data-testid="stTab"]:focus-visible {{ outline: 2px solid {LIME}; outline-offset: 2px; }}

/* Sidebar as the black right-hand panel of the reference */
[data-testid="stSidebar"] {{ background: #000000; border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ flex-direction: row; flex-wrap: wrap; gap: 6px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
  background: {PANEL}; border: 1px solid {BORDER}; border-radius: 999px; padding: 0.3rem 0.8rem; margin: 0;
}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {LIME}; border-color: {LIME}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: {INK}; font-weight: 600; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {{ outline: 2px solid {LIME}; }}
[data-testid="stSidebar"] {{ width: 340px !important; min-width: 340px !important; }}
[data-testid="stSidebar"][aria-expanded="false"], [data-testid="stSidebar"][data-collapsed="true"] {{
  width: 0 !important; min-width: 0 !important;
}}

/* Hero: the keyed container gets the gradient */
.st-key-argos-hero {{
  background:
    radial-gradient(circle at 100% 0%, {HERO_GLOW} 0%, rgba(181, 82, 60, 0) 45%),
    linear-gradient(160deg, {HERO_VIOLET} 0%, {HERO_DEEP} 85%);
  border-radius: 32px; padding: 1.8rem 2rem 1.2rem; color: {WHITE};
}}
.st-key-argos-hero h1 {{ font-size: 1.35rem; font-weight: 400; color: {WHITE}; padding: 0; }}
.st-key-argos-hero p, .st-key-argos-hero [data-testid="stCaptionContainer"] p {{ color: {HERO_MUTED}; }}
.st-key-argos-hero strong {{ color: {WHITE}; }}
.argos-hero {{ display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 1rem; }}
.argos-hero-label {{ color: {HERO_MUTED}; font-size: 1rem; margin: 0 0 0.2rem; }}
.argos-hero-ticker {{
  display: inline-block; border: 1px solid {HERO_MUTED}; border-radius: 999px; padding: 0.05rem 0.6rem;
  font-size: 0.8rem; margin-left: 0.4rem; color: {WHITE};
}}
.argos-hero-number {{ display: flex; align-items: flex-start; gap: 0.8rem; }}
.argos-hero-value {{
  font-size: clamp(3.6rem, 11vw, 6.4rem); font-weight: 200; line-height: 1; letter-spacing: -0.04em; color: {WHITE};
}}
.argos-pill {{
  display: inline-block; background: {HERO_CHIP}; color: {WHITE}; border-radius: 999px;
  padding: 0.3rem 0.8rem; font-size: 0.85rem; white-space: nowrap;
}}
.argos-hero-number .argos-pill {{ margin-top: 0.9rem; }}
.argos-hero-sub {{ color: {HERO_MUTED}; margin: 0.6rem 0 0; font-size: 1rem; }}
.argos-chips {{ display: flex; flex-wrap: wrap; gap: 0.5rem; }}
.argos-chip-active {{ background: {LIME}; color: {INK}; font-weight: 600; }}

/* Stock cards (sidebar) */
.argos-cards {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin: 0.4rem 0; }}
.argos-card {{
  background: {CARD}; border: 1px solid {BORDER}; border-radius: 22px; padding: 0.75rem 0.8rem; min-width: 0;
}}
.argos-card-focus {{ border: 2px solid {LIME}; }}
.argos-card-top {{ display: flex; justify-content: space-between; align-items: center; gap: 4px; }}
.argos-card-icon {{
  width: 1.7rem; height: 1.7rem; border-radius: 50%; font-size: 0.8rem; background: {PANEL}; border: 1px solid {BORDER};
  display: flex; align-items: center; justify-content: center; font-weight: 600; color: {TEXT}; flex: none;
}}
.argos-card-ticker {{
  border: 1px solid {BORDER}; border-radius: 999px; padding: 0.05rem 0.4rem; font-size: 0.62rem; letter-spacing: 0.02em;
  color: {TEXT}; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}}
.argos-card-name {{ color: {TEXT}; font-size: 0.85rem; margin: 0.55rem 0 0.1rem; line-height: 1.2; min-height: 2.4em; }}
.argos-card-prob {{ color: {TEXT}; font-size: 1.35rem; font-weight: 300; }}
.argos-card-call {{ color: {MUTED}; font-size: 0.75rem; }}
.argos-card-up {{ color: {UP_GREEN}; font-size: 0.75rem; }}
.argos-card-down {{ color: {DOWN_RED}; font-size: 0.75rem; }}
.argos-card-flat {{ color: {MUTED}; font-size: 0.75rem; }}
[class*="st-key-argos-card-btn-"] button {{
  min-height: 0; padding: 0.15rem 0.25rem; margin-top: -0.35rem; border-radius: 999px; white-space: nowrap;
}}
[class*="st-key-argos-card-btn-"] button p {{ font-size: 0.68rem; letter-spacing: -0.01em; }}

@media (max-width: 640px) {{
  .st-key-argos-hero {{ padding: 1.3rem 1.1rem 0.8rem; border-radius: 28px; }}
  [data-testid="stMainBlockContainer"] {{ padding-left: 0.8rem; padding-right: 0.8rem; }}
}}
</style>"""


def apply_theme() -> None:
    """Inject the fixed stylesheet. ``st.html`` with only a <style> block adds no visible element."""
    st.html(THEME_CSS)
