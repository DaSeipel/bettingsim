"""Shared dashboard spacing, cards, freshness, and nested-navigation styles."""

import streamlit as st

from ui.config import SPORT_CONFIG


def inject_dashboard_styles() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
          font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          font-variant-numeric: tabular-nums;
        }}
        .block-container {{
          max-width: 1100px;
          padding-top: 4.75rem;
          padding-bottom: 1.5rem;
        }}
        button[data-baseweb="tab"],
        button[data-baseweb="tab"] p,
        button[data-baseweb="tab"] div {{
          color: #fafafa !important;
          font-size: .92rem !important;
          line-height: 1.2 !important;
          visibility: visible !important;
          height: auto !important;
          overflow: visible !important;
        }}
        header [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stToolbar"],
        .stAppDeployButton,
        #MainMenu {{
          display: none !important;
        }}
        h1 {{ margin-bottom: .15rem !important; }}
        h2, h3, h4, h5 {{ font-weight: 750 !important; }}
        [data-testid="stVerticalBlock"] {{ gap: .45rem; }}
        [data-testid="stMetric"] {{
          background: rgba(255,255,255,.035);
          border: 1px solid rgba(126,200,227,.35);
          border-radius: 8px;
          padding: .45rem .65rem .35rem;
        }}
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] * {{
          font-size: .72rem !important;
          white-space: normal !important;
          overflow: visible !important;
          text-overflow: unset !important;
        }}
        [data-testid="stMetricDelta"] {{
          white-space: normal !important;
          overflow: visible !important;
        }}
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"] {{
          font-variant-numeric: tabular-nums;
        }}
        [data-testid="stMetricValue"] {{ font-size: 1.25rem !important; }}
        .today-head {{
          display: flex; justify-content: space-between; align-items: center;
          gap: 1.25rem; margin: 0 0 .9rem;
        }}
        .today-title {{
          font-size: 1.35rem; font-weight: 750; line-height: 1.15; color: #fafafa;
          white-space: nowrap;
        }}
        .today-pills {{
          display: flex; flex-wrap: nowrap; justify-content: flex-end; align-items: center;
          gap: .35rem;
        }}
        .pill {{
          display: inline-flex; align-items: center; gap: .28rem;
          border: 1px solid rgba(126,200,227,.45); color: #d7eef6;
          border-radius: 999px; padding: .18rem .55rem; font-size: .75rem;
          font-variant-numeric: tabular-nums;
        }}
        .kpi-row {{
          display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
          gap: .5rem; margin: 0 0 .35rem; align-items: stretch;
        }}
        .kpi {{
          display: flex; flex-direction: column; min-height: 5.6rem; box-sizing: border-box;
          background: rgba(255,255,255,.035);
          border: 1px solid rgba(126,200,227,.35);
          border-radius: 8px; padding: .55rem .65rem .5rem;
        }}
        .kpi-label {{
          font-size: .68rem; font-weight: 650; letter-spacing: .045em;
          text-transform: uppercase; color: rgba(255,255,255,.48); line-height: 1.25;
        }}
        .kpi-value {{
          font-size: 1.38rem; font-weight: 750; line-height: 1.15;
          margin-top: .32rem; font-variant-numeric: tabular-nums;
        }}
        .kpi-sub {{
          margin-top: auto; padding-top: .35rem;
          font-size: .75rem; color: rgba(255,255,255,.55);
          font-variant-numeric: tabular-nums;
        }}
        .kpi-delta--up {{ color: #66bb6a; }}
        .kpi-delta--down {{ color: #ef5350; }}
        .pill--ok {{ color: #b7e1c1; border-color: rgba(102,187,106,.55); }}
        .pill--warn {{ color: #f0d48a; border-color: rgba(240,212,138,.7); }}
        .pill--bad {{ color: #ff8a80; border-color: rgba(239,83,80,.7); }}
        .pending-note {{
          border: 1px solid rgba(126,200,227,.35); border-radius: 8px;
          padding: .55rem .75rem; margin: .2rem 0 .4rem; font-size: .84rem;
        }}
        .pending-note ul {{ margin: .35rem 0 0; padding-left: 1.1rem; }}
        .card-table-wrap {{ overflow-x: auto; margin: .15rem 0 .4rem; }}
        .card-table {{
          width: 100%; border-collapse: collapse; font-size: .82rem;
        }}
        .card-table th {{
          text-align: left; color: rgba(255,255,255,.55); font-weight: 600;
          padding: .35rem .4rem; border-bottom: 1px solid rgba(255,255,255,.12);
        }}
        .card-table td {{
          padding: .42rem .4rem; border-bottom: 1px solid rgba(255,255,255,.06);
          vertical-align: middle;
        }}
        .num {{ font-variant-numeric: tabular-nums; }}
        .tags {{ color: rgba(255,255,255,.62); white-space: nowrap; }}
        .section-row {{
          display: flex; justify-content: space-between; align-items: baseline;
          gap: .8rem; flex-wrap: wrap;
        }}
        .section-stats {{
          color: rgba(255,255,255,.62); font-size: .84rem;
          font-variant-numeric: tabular-nums;
        }}
        .night-grid {{
          display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
          gap: .4rem; margin: .1rem 0 .35rem;
        }}
        .night-cell {{
          display: grid; grid-template-columns: 1fr auto; gap: .12rem .5rem;
          align-items: center; background: rgba(255,255,255,.04);
          border-radius: 8px; padding: .38rem .55rem; font-size: .8rem;
        }}
        .night-pick {{ font-weight: 650; }}
        .night-lines {{ color: rgba(255,255,255,.72); font-variant-numeric: tabular-nums; }}
        .night-clv {{ font-weight: 700; font-variant-numeric: tabular-nums; text-align: right; }}
        .badge {{
          display: inline-block; min-width: 1.15rem; text-align: center;
          border-radius: 4px; padding: .05rem .28rem; font-weight: 700;
          font-variant-numeric: tabular-nums;
          background: rgba(255,255,255,.12); color: rgba(255,255,255,.8);
        }}
        .badge--win {{ color: #0e1117; background: #66bb6a; }}
        .badge--loss {{ color: #fff; background: #ef5350; }}
        @media (max-width: 900px) {{
          .today-head {{ flex-direction: column; align-items: flex-start; }}
          .today-title {{ white-space: normal; }}
          .today-pills {{ justify-content: flex-start; flex-wrap: wrap; }}
          .kpi-row {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
        }}
        @media (max-width: 560px) {{
          .kpi-row {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        .today-date {{
          color: rgba(255,255,255,.58); font-size: .88rem; margin: .12rem 0 0;
        }}
        .freshness-strip {{
          display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.65rem;
          padding:.72rem .85rem;border-radius:8px;margin:.4rem 0 1rem;
          background:rgba(120,144,156,.13);border:1px solid rgba(144,164,174,.28);
          font-size:.82rem;
        }}
        .freshness-strip--warning {{
          background:rgba(255,152,0,.085);border-color:#ffb300;
          box-shadow:0 0 0 1px rgba(255,179,0,.12);color:#ffd166;
        }}
        .freshness-strip.freshness-strip--warning strong,
        .freshness-strip.freshness-strip--warning span {{
          color:#ffd166;
        }}
        .freshness-strip--critical {{
          background:rgba(244,67,54,.075);border-color:#ff5252;
          box-shadow:0 0 0 1px rgba(255,82,82,.12);color:#ff8a80;
        }}
        .freshness-strip.freshness-strip--critical strong,
        .freshness-strip.freshness-strip--critical span {{
          color:#ff8a80;
        }}
        .freshness-strip strong {{ display:block;color:#fafafa;margin-bottom:.12rem; }}
        .freshness-strip span {{ color:rgba(255,255,255,.7); }}
        .section-heading {{
          font-size:1.12rem;font-weight:750;margin:1.05rem 0 .45rem;color:#fafafa;
        }}
        .section-row .section-heading {{ margin: .85rem 0 .35rem; }}
        .empty-line {{ color:rgba(255,255,255,.52);text-align:center;padding:1.2rem 0; }}
        .pipeline-note-muted {{
          color:rgba(255,255,255,.52);font-size:.84rem;margin:.35rem 0 .65rem;
        }}
        .record-breakdown {{
          color:rgba(255,255,255,.68);font-size:.82rem;margin:-.15rem 0 .55rem;
        }}
        .sport-card {{
          border-radius:10px;padding:1rem 1.05rem;margin-bottom:.8rem;
          border-left:5px solid;background:rgba(255,255,255,.055);
          min-height:15rem;box-sizing:border-box;
        }}
        .sport-card--MLB {{ border-left-color:{SPORT_CONFIG["MLB"]["accent"]}; }}
        .sport-card--NCAAB {{ border-left-color:{SPORT_CONFIG["NCAAB"]["accent"]}; }}
        .sport-card__eyebrow {{
          font-size:.72rem;text-transform:uppercase;letter-spacing:.055em;
          color:rgba(255,255,255,.55);margin-bottom:.45rem;
        }}
        .sport-card__matchup {{ font-size:1rem;font-weight:700;line-height:1.28; }}
        .sport-card__pick {{ font-size:1.18rem;font-weight:800;margin:.72rem 0 .35rem; }}
        .sport-card__edge {{ color:#66bb6a;font-size:1.55rem;font-weight:850;margin:.55rem 0; }}
        .sport-card__meta {{ color:rgba(255,255,255,.64);font-size:.78rem;line-height:1.45; }}
        @media (max-width: 700px) {{
          .freshness-strip {{ grid-template-columns:1fr; }}
          .sport-card {{ min-height:0; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
