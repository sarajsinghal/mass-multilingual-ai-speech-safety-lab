"""Reusable UI components matching the PicnicHealth clinical research palette."""

from __future__ import annotations

from html import escape
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from mass_lab.config import PALETTE


def render_page_header(title: str, subtitle: str | None = None, is_demo: bool = False) -> None:
    """Render a clean clinical-style page header with optional demo indicator."""
    col_l, col_r = st.columns([5, 1.5], vertical_alignment="center")
    with col_l:
        st.title(title)
        if subtitle:
            st.caption(subtitle)
    with col_r:
        if is_demo:
            st.badge("Synthetic Demo", icon=":material/science:", color="violet")


def status_badge_html(label: str, tone: str = "purple") -> str:
    """Return an HTML pill badge for inline status display."""
    tone_map = {
        "success": ("#E8F7F3", "#1E7D67"),
        "warning": ("#FEF6E7", "#A86E14"),
        "error": ("#FCECEE", "#B23847"),
        "info": ("#EAF3FC", "#2D6DA8"),
        "purple": (PALETTE["light_lavender"], PALETTE["primary"]),
        "neutral": ("#F1F0F4", PALETTE["text_secondary"]),
    }
    bg, fg = tone_map.get(tone, tone_map["neutral"])
    return (
        f"<span style='display:inline-block;padding:2px 10px;border-radius:999px;"
        f"background:{bg};color:{fg};font-size:12px;font-weight:600;'>{escape(label)}</span>"
    )


def render_kpi_progress_card(
    title: str,
    value: str,
    subtitle: str,
    progress_ratio: float,
    bar_color: str = PALETTE["primary"],
) -> None:
    """Render a right-hand stacked KPI card with a progress bar (PicnicHealth style)."""
    pct = max(0, min(100, int(round(progress_ratio * 100))))
    with st.container(border=True):
        st.markdown(f"**{value}**")
        st.caption(f"{title} · {subtitle}")
        st.html(
            f"""
            <div style="width:100%;height:8px;background:{PALETTE['light_lavender']};border-radius:999px;overflow:hidden;">
                <div style="width:{pct}%;height:100%;background:{bar_color};border-radius:999px;"></div>
            </div>
            """
        )


def render_segmented_distribution_card(
    title: str,
    total_count: int,
    segments: list[dict[str, Any]],
) -> None:
    """Render a PicnicHealth-style segmented horizontal bar card with counts below."""
    with st.container(border=True):
        st.markdown(f"**{title} ({total_count})**")
        total = sum(max(0, int(s["count"])) for s in segments) or 1
        bars_html = ""
        legend_items = []
        for seg in segments:
            cnt = max(0, int(seg["count"]))
            pct = (cnt / total) * 100.0
            color = seg["color"]
            if cnt > 0:
                bars_html += f"<div style='width:{pct:.2f}%;height:18px;background:{color};' title='{escape(seg['label'])}: {cnt}'></div>"
            legend_items.append(
                f"<div style='display:flex;flex-direction:column;min-width:95px;'>"
                f"<span style='font-size:12px;color:{PALETTE['text_main']};'>"
                f"<span style='display:inline-block;width:10px;height:10px;border-radius:3px;background:{color};margin-right:6px;'></span>"
                f"{escape(seg['label'])}</span>"
                f"<span style='font-size:12px;color:{PALETTE['text_secondary']};padding-left:16px;'>{cnt}</span>"
                f"</div>"
            )
        st.html(
            f"""
            <div style="display:flex;width:100%;height:18px;border-radius:6px;overflow:hidden;background:{PALETTE['light_lavender']};margin:8px 0 12px 0;">
                {bars_html}
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:14px;">
                {''.join(legend_items)}
            </div>
            """
        )


def render_purple_area_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    target_val: float | None = None,
    y_title: str = "Evaluations",
    alt_text: str = "Evaluation progress over time",
) -> None:
    """Render an Altair purple area chart with optional dashed target line."""
    if df.empty:
        st.info("No time-series data available yet.")
        return

    base = alt.Chart(df).encode(
        x=alt.X(f"{x_col}:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y_col}:Q", title=y_title),
        tooltip=[x_col, y_col],
    )
    area = base.mark_area(
        line={"color": PALETTE["primary"], "strokeWidth": 2.5},
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="#C8B7F5", offset=0),
                alt.GradientStop(color="#F7F8FA", offset=1),
            ],
            x1=1,
            x2=1,
            y1=0,
            y2=1,
        ),
        interpolate="monotone",
    )
    chart = area
    if target_val is not None:
        rule_df = pd.DataFrame({"target": [target_val]})
        rule = alt.Chart(rule_df).mark_rule(
            color=PALETTE["info"], strokeDash=[5, 4], strokeWidth=2
        ).encode(y="target:Q")
        chart = area + rule

    st.altair_chart(chart.properties(height=230), width="stretch", alt=alt_text)


def render_purple_donut_chart(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    alt_text: str = "Status breakdown donut chart",
) -> None:
    """Render an Altair purple-toned donut chart."""
    if df.empty:
        st.info("No breakdown data available.")
        return

    domain = df[category_col].tolist()
    palette = [PALETTE["primary"], PALETTE["soft_lavender"], PALETTE["secondary"], PALETTE["success"], PALETTE["warning"]]
    chart = (
        alt.Chart(df)
        .mark_arc(innerRadius=54, outerRadius=86)
        .encode(
            theta=alt.Theta(field=value_col, type="quantitative"),
            color=alt.Color(
                field=category_col,
                type="nominal",
                scale=alt.Scale(domain=domain, range=palette[: len(domain)]),
                legend=alt.Legend(orient="right", title=None),
            ),
            tooltip=[category_col, value_col],
        )
        .properties(height=210)
    )
    st.altair_chart(chart, width="stretch", alt=alt_text)


def render_purple_stacked_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str,
    alt_text: str = "Workspace activity overview",
) -> None:
    """Render an Altair stacked bar chart matching the PicnicHealth Site Overview card."""
    if df.empty:
        st.info("No overview data available.")
        return

    categories = df[color_col].unique().tolist()
    palette = [PALETTE["primary"], PALETTE["soft_lavender"], PALETTE["secondary"], PALETTE["info"]]
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
        .encode(
            x=alt.X(f"{x_col}:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{y_col}:Q", title=None),
            color=alt.Color(
                f"{color_col}:N",
                scale=alt.Scale(domain=categories, range=palette[: len(categories)]),
                legend=alt.Legend(orient="top-right", title=None),
            ),
            tooltip=[x_col, color_col, y_col],
        )
        .properties(height=210)
    )
    st.altair_chart(chart, width="stretch", alt=alt_text)
