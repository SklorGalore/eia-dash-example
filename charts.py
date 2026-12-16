"""Plotly chart builders for the EIA-930 Historical Load Profile Viewer."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data import BA_METADATA, DOW_ORDER, MONTH_LABELS, SEASON_ORDER

# Colorblind-safe restrained palette
COLORS = {
    "cobalt": "#1D4ED8",
    "cobalt_soft": "rgba(29, 78, 216, 0.14)",
    "cobalt_mid": "#3B82F6",
    "slate": "#64748B",
    "slate_light": "#94A3B8",
    "slate_bg": "#E2E8F0",
    "teal": "#0D9488",
    "teal_soft": "rgba(13, 148, 136, 0.14)",
    "amber": "#D97706",
    "amber_soft": "rgba(217, 119, 6, 0.14)",
    "crimson": "#DC2626",
    "indigo": "#4F46E5",
    "ink": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
}

SEASON_COLORS = {
    "Winter": "#2563EB",
    "Spring": "#0D9488",
    "Summer": "#D97706",
    "Fall": "#7C3AED",
}

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"


def _base_layout(height: int = 330, margin: dict | None = None) -> dict:
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=12, color=COLORS["ink"]),
        margin=margin or dict(l=54, r=20, t=34, b=42),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(family=FONT_FAMILY, size=12, color="#FFFFFF"),
        ),
    )


def make_empty_figure(message: str = "No observations match the current filters.", height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        **_base_layout(height=height, margin=dict(l=20, r=20, t=20, b=20)),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[
            dict(
                text=message,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13, color=COLORS["muted"]),
            )
        ],
    )
    return fig


def _nice_axis_range(vmin: float, vmax: float, pad_ratio: float = 0.08) -> tuple[float, float, float]:
    """Compute clean rounded bounds and dtick for dual-axis charts."""
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return (0.0, 10.0, 2.0)
    if vmax <= vmin:
        vmax = vmin + 1.0
    span = vmax - vmin
    raw_step = span / 4.0
    mag = 10 ** math.floor(math.log10(max(raw_step, 1e-6)))
    norm = raw_step / mag
    if norm <= 1.2:
        step = 1.0 * mag
    elif norm <= 2.5:
        step = 2.0 * mag
    elif norm <= 5.5:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    lo = math.floor((vmin - span * pad_ratio) / step) * step
    hi = math.ceil((vmax + span * pad_ratio) / step) * step
    return lo, hi, step


def build_timeseries_chart(sub: pd.DataFrame, resolution: str = "daily") -> go.Figure:
    """Primary historical load time series: Actual Demand vs Day-Ahead Forecast & Peak callout."""
    if sub.empty:
        return make_empty_figure("No hourly demand records in the selected date/season window.", height=340)

    df = sub.sort_values("local_dt").copy()
    df["demand_gw"] = df["demand_mw"] / 1000.0
    df["forecast_gw"] = df["forecast_mw"] / 1000.0

    # Absolute hourly peak for callout marker
    peak_row = df.loc[df["demand_gw"].idxmax()]
    peak_gw = float(peak_row["demand_gw"])
    peak_date = peak_row["date"]
    peak_dt = peak_row["local_dt"]
    peak_he = int(peak_row["hour_ending"])

    fig = go.Figure()

    if resolution == "hourly":
        # Full hourly resolution (actual vs forecast)
        fig.add_trace(
            go.Scatter(
                x=df["local_dt"],
                y=df["forecast_gw"],
                name="Day-Ahead Forecast",
                mode="lines",
                line=dict(color=COLORS["slate_light"], width=1.2, dash="dot"),
                hovertemplate="Forecast: %{y:,.2f} GW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["local_dt"],
                y=df["demand_gw"],
                name="Actual Demand",
                mode="lines",
                line=dict(color=COLORS["cobalt"], width=1.6),
                hovertemplate="Actual: %{y:,.2f} GW<extra></extra>",
            )
        )
        peak_x = peak_dt
    elif resolution == "weekly":
        wk = (
            df.set_index("date")
            .resample("W-SUN")
            .agg(
                mean_gw=("demand_gw", "mean"),
                peak_gw=("demand_gw", "max"),
                min_gw=("demand_gw", "min"),
                fc_gw=("forecast_gw", "mean"),
                n=("demand_gw", "count"),
            )
            .reset_index()
        )
        wk = wk[wk["n"] >= 24]
        if wk.empty:
            return make_empty_figure("Select a wider date range for weekly aggregation.", height=340)

        fig.add_trace(
            go.Scatter(
                x=wk["date"],
                y=wk["peak_gw"],
                name="Weekly Peak",
                mode="lines",
                line=dict(color=COLORS["amber"], width=1.4),
                hovertemplate="Weekly Peak: %{y:,.2f} GW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=wk["date"],
                y=wk["min_gw"],
                name="Weekly Min",
                mode="lines",
                line=dict(color="rgba(29, 78, 216, 0.25)", width=1),
                fill="tonexty",
                fillcolor="rgba(29, 78, 216, 0.08)",
                hovertemplate="Weekly Min: %{y:,.2f} GW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=wk["date"],
                y=wk["fc_gw"],
                name="Forecast Mean",
                mode="lines",
                line=dict(color=COLORS["slate"], width=1.5, dash="dash"),
                hovertemplate="Forecast Mean: %{y:,.2f} GW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=wk["date"],
                y=wk["mean_gw"],
                name="Actual Mean",
                mode="lines",
                line=dict(color=COLORS["cobalt"], width=2.4),
                hovertemplate="Actual Mean: %{y:,.2f} GW<extra></extra>",
            )
        )
        peak_wk = wk.loc[wk["peak_gw"].idxmax()]
        peak_x = peak_wk["date"]
        peak_gw = float(peak_wk["peak_gw"])
    else:
        # Default: Daily Mean + Daily Peak/Min Band + Daily Forecast Mean
        daily = (
            df.groupby("date", as_index=False)
            .agg(
                mean_gw=("demand_gw", "mean"),
                peak_gw=("demand_gw", "max"),
                min_gw=("demand_gw", "min"),
                fc_gw=("forecast_gw", "mean"),
            )
            .sort_values("date")
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["peak_gw"],
                name="Daily Peak",
                mode="lines",
                line=dict(color="rgba(217, 119, 6, 0.65)", width=1.2),
                hovertemplate="Daily Peak: %{y:,.2f} GW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["min_gw"],
                name="Daily Min",
                mode="lines",
                line=dict(color="rgba(100, 116, 139, 0.35)", width=1.0),
                fill="tonexty",
                fillcolor="rgba(29, 78, 216, 0.09)",
                hovertemplate="Daily Min: %{y:,.2f} GW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["fc_gw"],
                name="Day-Ahead Forecast (Mean)",
                mode="lines",
                line=dict(color=COLORS["slate"], width=1.3, dash="dot"),
                hovertemplate="Forecast Mean: %{y:,.2f} GW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["mean_gw"],
                name="Actual Demand (Mean)",
                mode="lines",
                line=dict(color=COLORS["cobalt"], width=2.1),
                hovertemplate="Actual Mean: %{y:,.2f} GW<extra></extra>",
            )
        )
        peak_x = peak_date

    # Highlight peak point
    fig.add_trace(
        go.Scatter(
            x=[peak_x],
            y=[peak_gw],
            name="Period Peak",
            mode="markers",
            marker=dict(size=9, color=COLORS["crimson"], line=dict(color="#FFFFFF", width=2)),
            hovertemplate=(
                f"Period Peak: {peak_gw:,.2f} GW<br>"
                f"{peak_date.strftime('%b %d, %Y')} · HE {peak_he}<extra></extra>"
            ),
        )
    )

    # Smart annotation alignment so peak label never clips off right/left edge
    x_min = df["local_dt"].min() if resolution == "hourly" else df["date"].min()
    x_max = df["local_dt"].max() if resolution == "hourly" else df["date"].max()
    total_span = max((x_max - x_min).total_seconds(), 1.0)
    peak_pos = (pd.Timestamp(peak_x) - pd.Timestamp(x_min)).total_seconds() / total_span
    ax_shift = -55 if peak_pos > 0.78 else (55 if peak_pos < 0.18 else 0)

    fig.add_annotation(
        x=peak_x,
        y=peak_gw,
        text=f"Peak {peak_gw:,.1f} GW ({peak_date.strftime('%b %d, %Y')})",
        showarrow=True,
        arrowhead=2,
        arrowsize=0.8,
        arrowwidth=1.2,
        arrowcolor=COLORS["crimson"],
        ax=ax_shift,
        ay=-26,
        font=dict(size=11, color=COLORS["crimson"], weight="bold"),
        bgcolor="rgba(255,255,255,0.92)",
        bordercolor="rgba(220,38,38,0.3)",
        borderwidth=1,
        borderpad=3,
    )

    y_max = float(df["demand_gw"].max()) * 1.12
    y_min = max(0.0, float(df["demand_gw"].min()) * 0.88)

    fig.update_layout(
        **_base_layout(height=340, margin=dict(l=56, r=20, t=42, b=38)),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            showgrid=False,
            linecolor=COLORS["grid"],
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
        yaxis=dict(
            title=dict(text="Load (GW)", font=dict(size=11, color=COLORS["muted"])),
            range=[y_min, y_max],
            gridcolor=COLORS["grid"],
            zeroline=False,
            tickformat=",.0f",
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
    )
    return fig


def build_daily_shapes_chart(sub: pd.DataFrame, mode: str = "weekday") -> go.Figure:
    """Typical 24-hour diurnal load shapes: Weekday vs Weekend (with P10-P90 band) or By Season."""
    if sub.empty:
        return make_empty_figure("No observations for diurnal shape calculation.", height=300)

    df = sub.copy()
    df["demand_gw"] = df["demand_mw"] / 1000.0
    fig = go.Figure()

    if mode == "season":
        present = [s for s in SEASON_ORDER if s in set(df["season"])]
        for season in present:
            grp = (
                df[df["season"] == season]
                .groupby("hour_ending", as_index=False)["demand_gw"]
                .mean()
                .sort_values("hour_ending")
            )
            fig.add_trace(
                go.Scatter(
                    x=grp["hour_ending"],
                    y=grp["demand_gw"],
                    name=season,
                    mode="lines+markers",
                    marker=dict(size=4),
                    line=dict(color=SEASON_COLORS[season], width=2.4),
                    hovertemplate=f"{season}: %{{y:,.2f}} GW<extra></extra>",
                )
            )
    else:
        # Weekday vs Weekend with P10-P90 envelope on Weekday
        wkday = (
            df[~df["is_weekend"]]
            .groupby("hour_ending", as_index=False)["demand_gw"]
            .agg(mean="mean", p10=lambda s: s.quantile(0.10), p90=lambda s: s.quantile(0.90))
            .sort_values("hour_ending")
        )
        wkend = (
            df[df["is_weekend"]]
            .groupby("hour_ending", as_index=False)["demand_gw"]
            .mean()
            .sort_values("hour_ending")
        )
        if not wkday.empty:
            fig.add_trace(
                go.Scatter(
                    x=wkday["hour_ending"],
                    y=wkday["p90"],
                    name="Weekday P10–P90",
                    mode="lines",
                    line=dict(width=0),
                    hovertemplate="Weekday P90: %{y:,.2f} GW<extra></extra>",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=wkday["hour_ending"],
                    y=wkday["p10"],
                    name="Weekday P10–P90",
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor=COLORS["cobalt_soft"],
                    hovertemplate="Weekday P10: %{y:,.2f} GW<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=wkday["hour_ending"],
                    y=wkday["mean"],
                    name="Weekday Mean",
                    mode="lines+markers",
                    marker=dict(size=4),
                    line=dict(color=COLORS["cobalt"], width=2.5),
                    hovertemplate="Weekday Mean: %{y:,.2f} GW<extra></extra>",
                )
            )
        if not wkend.empty:
            fig.add_trace(
                go.Scatter(
                    x=wkend["hour_ending"],
                    y=wkend["demand_gw"],
                    name="Weekend Mean",
                    mode="lines+markers",
                    marker=dict(size=4),
                    line=dict(color=COLORS["teal"], width=2.2, dash="dash"),
                    hovertemplate="Weekend Mean: %{y:,.2f} GW<extra></extra>",
                )
            )

    fig.update_layout(
        **_base_layout(height=300, margin=dict(l=54, r=16, t=38, b=42)),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title=dict(text="Hour Ending (Local Time)", font=dict(size=11, color=COLORS["muted"])),
            tickvals=[1, 4, 8, 12, 16, 20, 24],
            ticktext=["HE 1", "HE 4", "HE 8", "HE 12", "HE 16", "HE 20", "HE 24"],
            range=[1, 24],
            showgrid=True,
            gridcolor="rgba(226,232,240,0.5)",
            linecolor=COLORS["grid"],
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
        yaxis=dict(
            title=dict(text="Load (GW)", font=dict(size=11, color=COLORS["muted"])),
            gridcolor=COLORS["grid"],
            zeroline=False,
            tickformat=",.0f",
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
    )
    return fig


def build_ldc_chart(sub: pd.DataFrame) -> go.Figure:
    """Load Duration Curve (% of hours exceeded vs GW) with peaking & baseload benchmarks."""
    if sub.empty:
        return make_empty_figure("No observations for Load Duration Curve.", height=300)

    vals = np.sort(sub["demand_mw"].to_numpy() / 1000.0)[::-1]
    n = len(vals)
    # Downsample smoothly to ~400 points while preserving exact endpoints and tail resolution
    if n > 450:
        head = np.arange(0, min(60, n))
        mid = np.linspace(60, n - 1, 360, dtype=int)
        idx = np.unique(np.concatenate([head, mid, [n - 1]]))
    else:
        idx = np.arange(n)

    pct_exceeded = (idx / max(n - 1, 1)) * 100.0
    curve_gw = vals[idx]

    p05_gw = float(np.percentile(vals, 95))  # Top 5% peaking threshold
    p50_gw = float(np.percentile(vals, 50))  # Median
    p95_gw = float(np.percentile(vals, 5))   # Baseload (exceeded 95% of hours)
    mean_gw = float(vals.mean())

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pct_exceeded,
            y=curve_gw,
            name="Load Duration Curve",
            mode="lines",
            line=dict(color=COLORS["cobalt"], width=2.6),
            fill="tozeroy",
            fillcolor="rgba(29, 78, 216, 0.09)",
            hovertemplate="Exceeded %{x:.1f}% of hrs: <b>%{y:,.2f} GW</b><extra></extra>",
        )
    )

    # Mean demand reference line
    fig.add_hline(
        y=mean_gw,
        line_dash="dash",
        line_color=COLORS["teal"],
        line_width=1.4,
    )
    fig.add_annotation(
        xref="paper",
        yref="y",
        x=0.99,
        y=mean_gw,
        xanchor="right",
        yanchor="bottom",
        text=f"Mean {mean_gw:,.1f} GW",
        showarrow=False,
        font=dict(size=10.5, color=COLORS["teal"], weight="bold"),
        bgcolor="rgba(255,255,255,0.85)",
    )

    # Vertical benchmark lines with concise labels cleanly placed ABOVE plot area (mobile-safe)
    benchmarks = [
        (5.0, f"Top 5%: {p05_gw:,.1f} GW", COLORS["amber"]),
        (50.0, f"P50: {p50_gw:,.1f} GW", COLORS["slate"]),
        (95.0, f"Base: {p95_gw:,.1f} GW", COLORS["indigo"]),
    ]
    for x_val, label, color in benchmarks:
        fig.add_vline(x=x_val, line_dash="dot", line_color=color, line_width=1.2)
        anchor = "left" if x_val <= 10 else ("right" if x_val >= 90 else "center")
        fig.add_annotation(
            xref="x",
            yref="paper",
            x=x_val,
            y=1.07,
            xanchor=anchor,
            yanchor="bottom",
            text=label,
            showarrow=False,
            font=dict(size=10, color=color, weight="bold"),
        )

    y_min = max(0.0, float(vals.min()) * 0.85)
    y_max = float(vals.max()) * 1.08

    fig.update_layout(
        **_base_layout(height=300, margin=dict(l=54, r=18, t=38, b=42)),
        showlegend=False,
        hovermode="x",
        xaxis=dict(
            title=dict(text="Share of Hours Load Exceeded (%)", font=dict(size=11, color=COLORS["muted"])),
            range=[0, 100],
            dtick=20,
            ticksuffix="%",
            showgrid=True,
            gridcolor="rgba(226,232,240,0.5)",
            linecolor=COLORS["grid"],
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
        yaxis=dict(
            title=dict(text="Load (GW)", font=dict(size=11, color=COLORS["muted"])),
            range=[y_min, y_max],
            gridcolor=COLORS["grid"],
            zeroline=False,
            tickformat=",.0f",
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
    )
    return fig


def build_heatmap_chart(sub: pd.DataFrame, metric: str = "mean") -> go.Figure:
    """Hour-of-Day x Month heatmap (Mean GW, Peak GW, or YoY % Change)."""
    if sub.empty:
        return make_empty_figure("No observations available for heatmap.", height=350)

    df = sub.copy()
    df["demand_gw"] = df["demand_mw"] / 1000.0

    if metric == "yoy":
        # Compare 2026 vs 2025 by calendar month (Jan..Dec) x Hour Ending (1..24)
        p25 = df[df["year"] == 2025].pivot_table(
            index="hour_ending", columns="month", values="demand_gw", aggfunc="mean"
        )
        p26 = df[df["year"] == 2026].pivot_table(
            index="hour_ending", columns="month", values="demand_gw", aggfunc="mean"
        )
        common_months = sorted(set(p25.columns).intersection(set(p26.columns)))
        if not common_months:
            return make_empty_figure(
                "Select a date range spanning both 2025 and 2026 to view YoY % Change.", height=350
            )
        piv = ((p26[common_months] / p25[common_months]) - 1.0) * 100.0
        piv = piv.reindex(index=range(1, 25))
        x_labels = [MONTH_LABELS[m - 1] for m in common_months]
        z_abs_max = max(5.0, float(np.nanpercentile(np.abs(piv.to_numpy()), 98)))
        z_abs_max = math.ceil(z_abs_max / 2.0) * 2.0
        colorscale = [
            [0.0, "#1D4ED8"],
            [0.5, "#F8FAFC"],
            [1.0, "#D97706"],
        ]
        colorbar_title = "YoY Δ (%)"
        hover = "Month: %{x}<br>Hour Ending: %{y}<br>YoY Change: <b>%{z:+.1f}%</b><extra></extra>"
        zmin, zmax = -z_abs_max, z_abs_max
    else:
        df["ym"] = df["date"].dt.to_period("M")
        agg_fn = "max" if metric == "peak" else "mean"
        piv = df.pivot_table(index="hour_ending", columns="ym", values="demand_gw", aggfunc=agg_fn)
        piv = piv.reindex(index=range(1, 25))
        x_labels = [p.to_timestamp().strftime("%b '%y") for p in piv.columns]
        colorscale = [
            [0.0, "#EFF6FF"],
            [0.25, "#93C5FD"],
            [0.55, "#2563EB"],
            [0.80, "#1E3A8A"],
            [1.0, "#D97706"],
        ]
        colorbar_title = "Peak GW" if metric == "peak" else "Mean GW"
        metric_lbl = "Peak Load" if metric == "peak" else "Mean Load"
        hover = f"Month: %{{x}}<br>Hour Ending: %{{y}}<br>{metric_lbl}: <b>%{{z:,.2f}} GW</b><extra></extra>"
        zmin, zmax = None, None

    fig = go.Figure(
        data=go.Heatmap(
            z=piv.to_numpy(),
            x=x_labels,
            y=[f"HE {h}" for h in piv.index],
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            hovertemplate=hover,
            colorbar=dict(
                title=dict(text=colorbar_title, font=dict(size=11, color=COLORS["muted"])),
                thickness=14,
                len=0.92,
                tickfont=dict(size=10.5, color=COLORS["muted"]),
            ),
            xgap=1.5,
            ygap=1.0,
        )
    )

    fig.update_layout(
        **_base_layout(height=350, margin=dict(l=54, r=24, t=16, b=46)),
        xaxis=dict(
            tickangle=-35 if len(x_labels) > 12 else 0,
            tickfont=dict(size=10.5, color=COLORS["muted"]),
            showgrid=False,
            automargin=True,
        ),
        yaxis=dict(
            autorange="reversed",
            tickvals=["HE 1", "HE 4", "HE 8", "HE 12", "HE 16", "HE 20", "HE 24"],
            tickfont=dict(size=10.5, color=COLORS["muted"]),
            showgrid=False,
            automargin=True,
        ),
    )
    return fig


def build_dow_profile_chart(sub: pd.DataFrame) -> go.Figure:
    """Day-of-week average and peak load bar + marker comparison."""
    if sub.empty:
        return make_empty_figure("No observations for day-of-week breakdown.", height=300)

    df = sub.copy()
    df["demand_gw"] = df["demand_mw"] / 1000.0
    agg = (
        df.groupby("dow", as_index=False)["demand_gw"]
        .agg(mean_gw="mean", p95_gw=lambda s: s.quantile(0.95), peak_gw="max")
        .sort_values("dow")
    )
    agg["label"] = agg["dow"].map(lambda d: DOW_ORDER[int(d)])
    bar_colors = [COLORS["teal"] if d >= 5 else COLORS["cobalt"] for d in agg["dow"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=agg["label"],
            y=agg["mean_gw"],
            name="Mean Load",
            marker_color=bar_colors,
            width=0.56,
            text=[f"{v:,.1f}" for v in agg["mean_gw"]],
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(size=10.5, color="#FFFFFF", weight="bold"),
            hovertemplate="%{x} Mean: <b>%{y:,.2f} GW</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=agg["label"],
            y=agg["p95_gw"],
            name="95th Percentile",
            mode="lines+markers",
            line=dict(color=COLORS["amber"], width=2),
            marker=dict(size=7, color=COLORS["amber"], line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate="%{x} P95: <b>%{y:,.2f} GW</b><extra></extra>",
        )
    )

    y_max = float(agg["p95_gw"].max()) * 1.14
    fig.update_layout(
        **_base_layout(height=300, margin=dict(l=54, r=16, t=38, b=38)),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            showgrid=False,
            linecolor=COLORS["grid"],
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
        yaxis=dict(
            title=dict(text="Load (GW)", font=dict(size=11, color=COLORS["muted"])),
            range=[0, y_max],
            gridcolor=COLORS["grid"],
            zeroline=False,
            tickformat=",.0f",
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
    )
    return fig


def build_yoy_monthly_chart(sub: pd.DataFrame, stat: str = "mean") -> go.Figure:
    """Year-over-Year Monthly Demand Comparison (2025 vs 2026) + YoY % line on clean dual axis."""
    if sub.empty:
        return make_empty_figure("No observations available for YoY monthly comparison.", height=340)

    df = sub.copy()
    df["demand_gw"] = df["demand_mw"] / 1000.0
    df["dom"] = df["date"].dt.day
    agg_fn = "max" if stat == "peak" else "mean"

    # For months present in both 2025 & 2026, match day-of-month so partial months (e.g. Dec) compare apples-to-apples
    s25_vals: dict[int, float] = {}
    s26_vals: dict[int, float] = {}
    for m in range(1, 13):
        m_df = df[df["month"] == m]
        if m_df.empty:
            continue
        m25 = m_df[m_df["year"] == 2025]
        m26 = m_df[m_df["year"] == 2026]
        if not m25.empty and not m26.empty:
            common_dom = set(m25["dom"]).intersection(set(m26["dom"]))
            if common_dom:
                m25 = m25[m25["dom"].isin(common_dom)]
                m26 = m26[m26["dom"].isin(common_dom)]
        if not m25.empty:
            s25_vals[m] = float(m25["demand_gw"].agg(agg_fn))
        if not m26.empty:
            s26_vals[m] = float(m26["demand_gw"].agg(agg_fn))

    if not s25_vals and not s26_vals:
        return make_empty_figure("No 2025 or 2026 data in the selected filter.", height=340)

    s25 = pd.Series(s25_vals).reindex(range(1, 13))
    s26 = pd.Series(s26_vals).reindex(range(1, 13))
    yoy_pct = ((s26 / s25) - 1.0) * 100.0

    # Keep only months present in at least one year
    active_months = [m for m in range(1, 13) if pd.notna(s25.loc[m]) or pd.notna(s26.loc[m])]
    x_labels = [MONTH_LABELS[m - 1] for m in active_months]
    v25 = [s25.loc[m] for m in active_months]
    v26 = [s26.loc[m] for m in active_months]
    vyoy = [yoy_pct.loc[m] for m in active_months]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    lbl = "Peak" if stat == "peak" else "Mean"

    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=v25,
            name=f"2025 {lbl}",
            marker_color=COLORS["slate_light"],
            hovertemplate=f"2025 {lbl}: %{{y:,.2f}} GW<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=v26,
            name=f"2026 {lbl}",
            marker_color=COLORS["cobalt"],
            hovertemplate=f"2026 {lbl}: %{{y:,.2f}} GW<extra></extra>",
        ),
        secondary_y=False,
    )

    valid_yoy = [v for v in vyoy if pd.notna(v)]
    if valid_yoy:
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=vyoy,
                name="YoY Change (%)",
                mode="lines+markers",
                line=dict(color=COLORS["amber"], width=2.4),
                marker=dict(size=7, color=COLORS["amber"], line=dict(color="#FFFFFF", width=1.5)),
                hovertemplate="YoY Δ: <b>%{y:+.1f}%</b><extra></extra>",
            ),
            secondary_y=True,
        )

    # Clean rounded dual-axis bounds & dticks (prevents messy decimal ticks)
    bar_vals = [v for v in (v25 + v26) if pd.notna(v)]
    _, y1_hi, y1_step = _nice_axis_range(0.0, max(bar_vals) if bar_vals else 10.0, pad_ratio=0.12)

    if valid_yoy:
        lo2, hi2, step2 = _nice_axis_range(min(min(valid_yoy), -2.0), max(max(valid_yoy), 2.0), pad_ratio=0.22)
    else:
        lo2, hi2, step2 = -10.0, 10.0, 5.0

    fig.update_layout(
        **_base_layout(height=340, margin=dict(l=54, r=56, t=40, b=38)),
        barmode="group",
        bargap=0.24,
        bargroupgap=0.08,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            showgrid=False,
            linecolor=COLORS["grid"],
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
    )
    fig.update_yaxes(
        title=dict(text=f"{lbl} Load (GW)", font=dict(size=11, color=COLORS["muted"])),
        range=[0, y1_hi],
        dtick=y1_step,
        tickformat=",.0f",
        gridcolor=COLORS["grid"],
        zeroline=False,
        tickfont=dict(size=11, color=COLORS["muted"]),
        secondary_y=False,
    )
    fig.update_yaxes(
        title=dict(text="YoY Change (%)", font=dict(size=11, color=COLORS["amber"])),
        range=[lo2, hi2],
        dtick=step2,
        tickformat="+.0f",
        ticksuffix="%",
        showgrid=False,
        zeroline=True,
        zerolinecolor="rgba(217, 119, 6, 0.35)",
        zerolinewidth=1,
        tickfont=dict(size=11, color=COLORS["amber"]),
        secondary_y=True,
    )
    return fig


def build_iso_benchmark_chart(bench_df: pd.DataFrame, selected_ba: str) -> go.Figure:
    """Horizontal sorted bar chart of 2026 vs 2025 YoY average demand growth across all major ISOs."""
    if bench_df.empty or bench_df["avg_yoy_pct"].isna().all():
        return make_empty_figure("Cross-ISO YoY comparison unavailable for this filter.", height=310)

    df = bench_df.dropna(subset=["avg_yoy_pct"]).sort_values("avg_yoy_pct", ascending=True).copy()
    colors = [
        COLORS["cobalt"] if ba == selected_ba else (COLORS["teal"] if val >= 0 else COLORS["slate_light"])
        for ba, val in zip(df["ba"], df["avg_yoy_pct"])
    ]
    labels = [f"{r['label']} ★" if r["ba"] == selected_ba else r["label"] for _, r in df.iterrows()]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=df["avg_yoy_pct"],
            orientation="h",
            name="Avg Load YoY %",
            marker_color=colors,
            width=0.62,
            text=[f"{v:+.1f}%" for v in df["avg_yoy_pct"]],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11, color=COLORS["ink"], weight="bold"),
            customdata=np.stack([df["peak_yoy_pct"], df["load_factor"], df["avg_gw"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Avg Load YoY: %{x:+.2f}%<br>"
                "Peak Load YoY: %{customdata[0]:+.2f}%<br>"
                "Load Factor: %{customdata[1]:.1f}%<br>"
                "Avg Demand: %{customdata[2]:,.1f} GW<extra></extra>"
            ),
        )
    )

    x_min = min(-2.5, float(df["avg_yoy_pct"].min()) - 1.8)
    x_max = max(4.0, float(df["avg_yoy_pct"].max()) + 2.2)

    fig.add_vline(x=0, line_color=COLORS["slate"], line_width=1.2)
    fig.update_layout(
        **_base_layout(height=310, margin=dict(l=64, r=42, t=22, b=38)),
        showlegend=False,
        xaxis=dict(
            title=dict(text="2026 vs. 2025 Mean Load Growth (YTD Matched %)", font=dict(size=11, color=COLORS["muted"])),
            range=[x_min, x_max],
            ticksuffix="%",
            tickformat="+.0f",
            gridcolor=COLORS["grid"],
            zeroline=False,
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=11.5, color=COLORS["ink"]),
            automargin=True,
        ),
    )
    return fig


def build_top_peaks_chart(top_df: pd.DataFrame) -> go.Figure:
    """Horizontal sorted bar chart of Top 10 Extreme Peak Load Days."""
    if top_df.empty:
        return make_empty_figure("No peak days available for current filters.", height=310)

    df = top_df.iloc[::-1].copy()  # Highest bar at top
    bar_colors = [COLORS["amber"] if y == 2026 else COLORS["slate_light"] for y in df["year"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["date_label"],
            x=df["peak_gw"],
            orientation="h",
            marker_color=bar_colors,
            width=0.64,
            showlegend=False,
            text=[f"{gw:,.1f} GW (HE {he})" for gw, he in zip(df["peak_gw"], df["hour_ending"])],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10.5, color=COLORS["ink"]),
            customdata=np.stack([df["season"], df["year"], df["hour_ending"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                "Peak Demand: <b>%{x:,.2f} GW</b><br>"
                "Peak Hour: HE %{customdata[2]}<extra></extra>"
            ),
        )
    )

    # Dummy legend traces for year color encoding
    fig.add_trace(
        go.Bar(x=[None], y=[None], name="2026 Peak Day", marker_color=COLORS["amber"], showlegend=True)
    )
    fig.add_trace(
        go.Bar(x=[None], y=[None], name="2025 Peak Day", marker_color=COLORS["slate_light"], showlegend=True)
    )

    x_hi = float(df["peak_gw"].max()) * 1.32
    fig.update_layout(
        **_base_layout(height=310, margin=dict(l=92, r=24, t=34, b=38)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title=dict(text="Daily Peak Demand (GW)", font=dict(size=11, color=COLORS["muted"])),
            range=[0, x_hi],
            tickformat=",.0f",
            gridcolor=COLORS["grid"],
            zeroline=False,
            tickfont=dict(size=11, color=COLORS["muted"]),
            automargin=True,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=11, color=COLORS["ink"]),
            automargin=True,
        ),
    )
    return fig
