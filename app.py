"""EIA-930 Historical Grid Load Profile Viewer — Plotly Dash Application."""

from __future__ import annotations

from urllib.parse import parse_qs

import dash
import numpy as np
import pandas as pd
from dash import Input, Output, State, callback_context, dcc, html

from charts import (
    build_daily_shapes_chart,
    build_dow_profile_chart,
    build_heatmap_chart,
    build_iso_benchmark_chart,
    build_ldc_chart,
    build_timeseries_chart,
    build_top_peaks_chart,
    build_yoy_monthly_chart,
)
from data import (
    BA_METADATA,
    BA_ORDER,
    SEASON_ORDER,
    compute_cross_iso_benchmark,
    compute_kpis,
    compute_top_peak_days,
    filter_data,
    get_date_bounds,
    load_dataset,
)

GRAPH_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

# Preload cached dataset at startup for snappy callbacks
DATASET = load_dataset()
MIN_DATE, MAX_DATE = get_date_bounds(DATASET)
MIN_DATE_STR = MIN_DATE.strftime("%Y-%m-%d")
MAX_DATE_STR = MAX_DATE.strftime("%Y-%m-%d")

DATE_PRESETS: dict[str, tuple[str, str, str]] = {
    "preset-all": ("All (25–26)", MIN_DATE_STR, MAX_DATE_STR),
    "preset-2026": ("2026 YTD", "2026-01-01", MAX_DATE_STR),
    "preset-2025": ("2025 Full", "2025-01-01", "2025-12-31"),
    "preset-sum26": ("Summer '26", "2026-06-01", "2026-08-31"),
    "preset-win25": ("Winter '25–26", "2025-12-01", "2026-02-28"),
}

BA_OPTIONS = [
    {"label": f"{BA_METADATA[ba]['short']} — {BA_METADATA[ba]['name']}", "value": ba}
    for ba in BA_ORDER
]
SEASON_OPTIONS = [{"label": s, "value": s} for s in SEASON_ORDER]

app = dash.Dash(
    __name__,
    title="EIA-930 Historical Grid Load Profile Viewer",
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1.0"}],
)
server = app.server


def _kpi_card(label: str, value: str, meta_children: list | str, card_id: str | None = None) -> html.Div:
    return html.Div(
        id=card_id or f"kpi-{label.lower().replace(' ', '-')}",
        className="kpi-card",
        children=[
            html.Div(label, className="kpi-label"),
            html.Div(value, className="kpi-value"),
            html.Div(meta_children, className="kpi-meta"),
        ],
    )


def _format_insight_text(kpis: dict, ba: str) -> list:
    meta = BA_METADATA.get(ba, {"name": ba, "short": ba})
    if kpis.get("empty"):
        return [
            html.Span("No Data:", className="insight-label"),
            f"No hourly EIA-930 demand records matched the current filter combination for {meta['name']}. Try resetting filters.",
        ]

    parts = [
        f"{meta['name']} peaked at {kpis['peak_gw']:,.1f} GW on "
        f"{kpis['peak_dt'].strftime('%b %d, %Y')} (HE {kpis['peak_he']}), averaging "
        f"{kpis['avg_gw']:,.1f} GW ({kpis['load_factor']:.1f}% load factor)."
    ]
    yoy = kpis.get("yoy", {})
    if yoy.get("has_yoy") and np.isfinite(yoy.get("avg_yoy_pct", np.nan)):
        avg_d = yoy["avg_yoy_pct"]
        peak_d = yoy["peak_yoy_pct"]
        direction = "grew" if avg_d >= 0 else "declined"
        parts.append(
            f" On a matched YTD calendar basis, 2026 mean load {direction} {avg_d:+.1f}% YoY "
            f"while peak demand shifted {peak_d:+.1f}% YoY."
        )
    if np.isfinite(kpis.get("mape", np.nan)):
        parts.append(f" Day-ahead demand forecast MAPE averaged {kpis['mape']:.2f}%.")

    return [html.Span("Executive Takeaway:", className="insight-label"), "".join(parts)]


def _build_kpi_strip(kpis: dict) -> list[html.Div]:
    if kpis.get("empty"):
        return [
            _kpi_card("Peak Demand", "—", "No matching observations"),
            _kpi_card("Average Demand", "—", "—"),
            _kpi_card("Load Factor", "—", "Avg / Peak ratio"),
            _kpi_card("Total Energy", "—", "—"),
            _kpi_card("Forecast MAPE", "—", "Day-ahead accuracy"),
        ]

    yoy = kpis.get("yoy", {})
    peak_meta = [html.Span(f"{kpis['peak_dt'].strftime('%b %d, %Y')} · HE {kpis['peak_he']}")]
    if yoy.get("has_yoy") and np.isfinite(yoy.get("peak_yoy_pct", np.nan)):
        p_d = yoy["peak_yoy_pct"]
        cls = "delta-pos" if p_d >= 0 else "delta-neg"
        peak_meta.append(html.Span(f"({p_d:+.1f}% YoY)", className=cls))

    avg_meta = [html.Span(f"Min {kpis['min_gw']:,.1f} GW")]
    if yoy.get("has_yoy") and np.isfinite(yoy.get("avg_yoy_pct", np.nan)):
        a_d = yoy["avg_yoy_pct"]
        cls = "delta-pos" if a_d >= 0 else "delta-neg"
        avg_meta.append(html.Span(f"· {a_d:+.1f}% YoY", className=cls))

    lf_val = f"{kpis['load_factor']:.1f}%"
    lf_meta = f"Peak-to-Min {kpis['peak_to_min']:.2f}×"

    energy_val = f"{kpis['total_twh']:,.1f} TWh"
    energy_meta = f"{kpis['daily_avg_gwh']:,.1f} GWh/day · {kpis['n_days']:,} days"

    if np.isfinite(kpis.get("mape", np.nan)):
        mape_val = f"{kpis['mape']:.2f}%"
        bias = kpis["bias_mw"]
        bias_dir = "under-fcst" if bias >= 0 else "over-fcst"
        mape_meta = f"Bias {bias:+,.0f} MW ({bias_dir})"
    else:
        mape_val = "—"
        mape_meta = "No forecast data"

    return [
        _kpi_card("Peak Demand", f"{kpis['peak_gw']:,.1f} GW", peak_meta),
        _kpi_card("Average Demand", f"{kpis['avg_gw']:,.1f} GW", avg_meta),
        _kpi_card("Load Factor", lf_val, lf_meta),
        _kpi_card("Total Energy", energy_val, energy_meta),
        _kpi_card("Forecast MAPE", mape_val, mape_meta),
    ]


app.layout = html.Div(
    className="dashboard-shell",
    children=[
        dcc.Location(id="url", refresh=False),
        dcc.Store(id="active-tab", data="overview"),
        dcc.Store(id="active-preset", data="preset-all"),
        # Header & Dynamic Takeaway
        html.Header(
            className="header-card",
            **{"data-export-card": "header"},
            children=[
                html.Div(
                    className="header-top",
                    children=[
                        html.Div(
                            className="header-title-group",
                            children=[
                                html.Div("U.S. Electric Grid Operations · Form EIA-930", className="header-eyebrow"),
                                html.H1("Historical Load Profile Viewer", className="header-title"),
                                html.P(id="header-subtitle", className="header-subtitle"),
                            ],
                        ),
                        html.Div(
                            className="data-badge",
                            children=[
                                html.Span(className="data-badge-dot"),
                                html.Span("EIA-930 Hourly Balance · 2025–2026"),
                            ],
                        ),
                    ],
                ),
                html.Div(id="insight-banner", className="insight-banner"),
            ],
        ),
        # Filter Bar (hidden in export/slide/print mode)
        html.Section(
            className="filter-bar no-export",
            children=[
                html.Div(
                    className="filter-group",
                    children=[
                        html.Label("Balancing Authority / ISO", className="filter-label", htmlFor="ba-dropdown"),
                        dcc.Dropdown(
                            id="ba-dropdown",
                            options=BA_OPTIONS,
                            value="US48",
                            clearable=False,
                            searchable=True,
                        ),
                    ],
                ),
                html.Div(
                    className="filter-group",
                    children=[
                        html.Label("Date Range & Quick Windows", className="filter-label"),
                        html.Div(
                            className="preset-row",
                            children=[
                                html.Button(
                                    label,
                                    id=pid,
                                    n_clicks=0,
                                    className="preset-btn active" if pid == "preset-all" else "preset-btn",
                                )
                                for pid, (label, _, _) in DATE_PRESETS.items()
                            ],
                        ),
                    ],
                ),
                html.Div(
                    className="filter-group",
                    children=[
                        html.Label("Custom Dates", className="filter-label"),
                        dcc.DatePickerRange(
                            id="date-range",
                            min_date_allowed=MIN_DATE_STR,
                            max_date_allowed=MAX_DATE_STR,
                            start_date=MIN_DATE_STR,
                            end_date=MAX_DATE_STR,
                            display_format="MMM D, YY",
                        ),
                    ],
                ),
                html.Div(
                    className="filter-group",
                    children=[
                        html.Label("Season Filter", className="filter-label", htmlFor="season-dropdown"),
                        dcc.Dropdown(
                            id="season-dropdown",
                            options=SEASON_OPTIONS,
                            value=[],
                            multi=True,
                            placeholder="All Seasons",
                        ),
                    ],
                ),
                html.Button("Reset Filters", id="reset-btn", n_clicks=0, className="reset-btn"),
            ],
        ),
        # Executive KPI Strip
        html.Section(
            id="kpi-strip",
            className="kpi-strip",
            **{"data-export-card": "kpi-strip"},
        ),
        # Tab Navigation
        html.Nav(
            className="tab-bar no-export",
            children=[
                html.Button("Overview & Load Curves", id="tab-overview", n_clicks=0, className="tab-btn active"),
                html.Button("Diurnal Heatmap & Seasonality", id="tab-seasonality", n_clicks=0, className="tab-btn"),
                html.Button("YoY Growth & Extreme Peaks", id="tab-yoy", n_clicks=0, className="tab-btn"),
            ],
        ),
        # Dynamic Tab Content Container (never hidden via display:none)
        html.Main(id="tab-content", className="tab-panel"),
        # Footer
        html.Footer(
            className="footer-bar",
            children=[
                html.Span(
                    "Source: U.S. Energy Information Administration (Form EIA-930 Hourly Electric Grid Monitor, Six-Month Balance Files)."
                ),
                html.Span(
                    "Metric: Adjusted Demand & Day-Ahead Forecast (GW). US48 reflects aggregate Lower-48 demand in U.S. Eastern Time."
                ),
            ],
        ),
    ],
)


# 1. Sync URL query parameters (e.g. ?tab=seasonality&ba=PJM) + tab button clicks
@app.callback(
    Output("active-tab", "data"),
    Output("tab-overview", "className"),
    Output("tab-seasonality", "className"),
    Output("tab-yoy", "className"),
    Input("tab-overview", "n_clicks"),
    Input("tab-seasonality", "n_clicks"),
    Input("tab-yoy", "n_clicks"),
    Input("url", "search"),
    State("active-tab", "data"),
)
def switch_tab(_c1, _c2, _c3, search, current_tab):
    triggered = callback_context.triggered_id
    tab = current_tab or "overview"

    if triggered == "tab-overview":
        tab = "overview"
    elif triggered == "tab-seasonality":
        tab = "seasonality"
    elif triggered == "tab-yoy":
        tab = "yoy"
    elif triggered == "url" and search:
        qs = parse_qs(search.lstrip("?"))
        q_tab = qs.get("tab", [None])[0]
        if q_tab in {"overview", "seasonality", "yoy"}:
            tab = q_tab

    return (
        tab,
        "tab-btn active" if tab == "overview" else "tab-btn",
        "tab-btn active" if tab == "seasonality" else "tab-btn",
        "tab-btn active" if tab == "yoy" else "tab-btn",
    )


# 2. Filter controls: presets, URL ?ba=, and Reset button
@app.callback(
    Output("ba-dropdown", "value"),
    Output("date-range", "start_date"),
    Output("date-range", "end_date"),
    Output("season-dropdown", "value"),
    Output("active-preset", "data"),
    Output("preset-all", "className"),
    Output("preset-2026", "className"),
    Output("preset-2025", "className"),
    Output("preset-sum26", "className"),
    Output("preset-win25", "className"),
    Input("reset-btn", "n_clicks"),
    Input("preset-all", "n_clicks"),
    Input("preset-2026", "n_clicks"),
    Input("preset-2025", "n_clicks"),
    Input("preset-sum26", "n_clicks"),
    Input("preset-win25", "n_clicks"),
    Input("date-range", "start_date"),
    Input("date-range", "end_date"),
    Input("url", "search"),
    State("ba-dropdown", "value"),
    State("season-dropdown", "value"),
)
def sync_filters(
    _reset,
    _p_all,
    _p_26,
    _p_25,
    _p_sum,
    _p_win,
    start_date,
    end_date,
    search,
    ba_val,
    seasons_val,
):
    triggered = callback_context.triggered_id
    active_preset = None
    out_ba = ba_val or "US48"
    out_start = start_date or MIN_DATE_STR
    out_end = end_date or MAX_DATE_STR
    out_seasons = seasons_val if seasons_val is not None else []

    if triggered == "reset-btn":
        out_ba = "US48"
        out_start = MIN_DATE_STR
        out_end = MAX_DATE_STR
        out_seasons = []
        active_preset = "preset-all"
    elif triggered in DATE_PRESETS:
        _, out_start, out_end = DATE_PRESETS[triggered]
        active_preset = triggered
    elif triggered == "url" and search:
        qs = parse_qs(search.lstrip("?"))
        q_ba = qs.get("ba", [None])[0]
        if q_ba in BA_METADATA:
            out_ba = q_ba
        active_preset = "preset-all"
    else:
        # Match current dates to a preset if exact match
        for pid, (_, p_start, p_end) in DATE_PRESETS.items():
            if out_start == p_start and out_end == p_end:
                active_preset = pid
                break

    btn_classes = [
        "preset-btn active" if active_preset == pid else "preset-btn"
        for pid in DATE_PRESETS
    ]
    return (out_ba, out_start, out_end, out_seasons, active_preset, *btn_classes)


# 3. Header subtitle, Executive Takeaway Banner, and KPI Strip
@app.callback(
    Output("header-subtitle", "children"),
    Output("insight-banner", "children"),
    Output("kpi-strip", "children"),
    Input("ba-dropdown", "value"),
    Input("date-range", "start_date"),
    Input("date-range", "end_date"),
    Input("season-dropdown", "value"),
)
def update_summary_header(ba, start_date, end_date, seasons):
    sub = filter_data(ba, start_date, end_date, seasons)
    kpis = compute_kpis(sub, ba, seasons=seasons)
    meta = BA_METADATA.get(ba, {"name": ba, "short": ba, "region": ""})

    if kpis.get("empty"):
        subtitle = f"{meta['name']} ({meta['region']}) · No matching records"
    else:
        season_txt = f" · Seasons: {', '.join(seasons)}" if seasons else ""
        subtitle = (
            f"{meta['name']} ({meta['region']}) · "
            f"{kpis['start_date'].strftime('%b %d, %Y')} – {kpis['end_date'].strftime('%b %d, %Y')} · "
            f"{kpis['n_hours']:,} hourly observations{season_txt}"
        )

    return subtitle, _format_insight_text(kpis, ba), _build_kpi_strip(kpis)


# 4. Dynamic Tab Renderer (ensures every Plotly chart mounts at full width)
@app.callback(
    Output("tab-content", "children"),
    Input("active-tab", "data"),
    Input("ba-dropdown", "value"),
    Input("date-range", "start_date"),
    Input("date-range", "end_date"),
    Input("season-dropdown", "value"),
)
def render_tab_panel(active_tab, ba, start_date, end_date, seasons):
    sub = filter_data(ba, start_date, end_date, seasons)
    ba_short = BA_METADATA.get(ba, {"short": ba})["short"]

    if active_tab == "seasonality":
        fig_heat = build_heatmap_chart(sub, metric="mean")
        fig_season = build_daily_shapes_chart(sub, mode="season")
        fig_dow = build_dow_profile_chart(sub)

        return [
            html.Div(
                className="card",
                **{"data-export-card": "heatmap"},
                children=[
                    html.Div(
                        className="card-header",
                        children=[
                            html.Div(
                                className="card-title-group",
                                children=[
                                    html.H2(f"{ba_short} Hour-of-Day × Month Load Heatmap", className="card-title"),
                                    html.P(
                                        "Diurnal demand intensity across local Hours Ending (HE 1–HE 24) and months",
                                        className="card-subtitle",
                                    ),
                                ],
                            ),
                            dcc.RadioItems(
                                id="heatmap-metric-radio",
                                className="segmented-radio no-export",
                                options=[
                                    {"label": "Mean GW", "value": "mean"},
                                    {"label": "Peak GW", "value": "peak"},
                                    {"label": "YoY Δ %", "value": "yoy"},
                                ],
                                value="mean",
                            ),
                        ],
                    ),
                    html.Div(
                        className="chart-wrap",
                        children=dcc.Loading(
                            type="dot",
                            color="#1D4ED8",
                            children=dcc.Graph(id="graph-heatmap", figure=fig_heat, config=GRAPH_CONFIG),
                        ),
                    ),
                ],
            ),
            html.Div(
                className="grid-2col",
                children=[
                    html.Div(
                        className="card",
                        **{"data-export-card": "seasonal-shapes"},
                        children=[
                            html.Div(
                                className="card-header",
                                children=[
                                    html.Div(
                                        className="card-title-group",
                                        children=[
                                            html.H2("Seasonal 24-Hour Load Shapes", className="card-title"),
                                            html.P(
                                                "Average diurnal demand curves by meteorological season (DJF / MAM / JJA / SON)",
                                                className="card-subtitle",
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                className="chart-wrap",
                                children=dcc.Loading(
                                    type="dot",
                                    color="#1D4ED8",
                                    children=dcc.Graph(id="graph-seasonal-shapes", figure=fig_season, config=GRAPH_CONFIG),
                                ),
                            ),
                        ],
                    ),
                    html.Div(
                        className="card",
                        **{"data-export-card": "dow-profile"},
                        children=[
                            html.Div(
                                className="card-header",
                                children=[
                                    html.Div(
                                        className="card-title-group",
                                        children=[
                                            html.H2("Day-of-Week Load Distribution", className="card-title"),
                                            html.P(
                                                "Weekday commercial lift vs. weekend trough (Mean GW bars & P95 line)",
                                                className="card-subtitle",
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                className="chart-wrap",
                                children=dcc.Loading(
                                    type="dot",
                                    color="#1D4ED8",
                                    children=dcc.Graph(id="graph-dow", figure=fig_dow, config=GRAPH_CONFIG),
                                ),
                            ),
                        ],
                    ),
                ],
            ),
        ]

    if active_tab == "yoy":
        fig_yoy = build_yoy_monthly_chart(sub, stat="mean")
        bench_df = compute_cross_iso_benchmark(seasons=seasons)
        fig_iso = build_iso_benchmark_chart(bench_df, selected_ba=ba)
        top_df = compute_top_peak_days(sub, n=10)
        fig_peaks = build_top_peaks_chart(top_df)

        return [
            html.Div(
                className="card",
                **{"data-export-card": "yoy-monthly"},
                children=[
                    html.Div(
                        className="card-header",
                        children=[
                            html.Div(
                                className="card-title-group",
                                children=[
                                    html.H2(f"{ba_short} Year-over-Year Monthly Load Comparison (2025 vs. 2026)", className="card-title"),
                                    html.P(
                                        "Matched-day monthly demand bars (GW) paired with YoY % shift on secondary axis",
                                        className="card-subtitle",
                                    ),
                                ],
                            ),
                            dcc.RadioItems(
                                id="yoy-stat-radio",
                                className="segmented-radio no-export",
                                options=[
                                    {"label": "Monthly Mean", "value": "mean"},
                                    {"label": "Monthly Peak", "value": "peak"},
                                ],
                                value="mean",
                            ),
                        ],
                    ),
                    html.Div(
                        className="chart-wrap",
                        children=dcc.Loading(
                            type="dot",
                            color="#1D4ED8",
                            children=dcc.Graph(id="graph-yoy-monthly", figure=fig_yoy, config=GRAPH_CONFIG),
                        ),
                    ),
                ],
            ),
            html.Div(
                className="grid-2col",
                children=[
                    html.Div(
                        className="card",
                        **{"data-export-card": "iso-benchmark"},
                        children=[
                            html.Div(
                                className="card-header",
                                children=[
                                    html.Div(
                                        className="card-title-group",
                                        children=[
                                            html.H2("Cross-ISO YoY Load Growth Benchmark", className="card-title"),
                                            html.P(
                                                "Matched YTD 2026 vs. 2025 average demand growth across major U.S. grids (★ selected)",
                                                className="card-subtitle",
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                className="chart-wrap",
                                children=dcc.Loading(
                                    type="dot",
                                    color="#1D4ED8",
                                    children=dcc.Graph(id="graph-iso-benchmark", figure=fig_iso, config=GRAPH_CONFIG),
                                ),
                            ),
                        ],
                    ),
                    html.Div(
                        className="card",
                        **{"data-export-card": "top-peaks"},
                        children=[
                            html.Div(
                                className="card-header",
                                children=[
                                    html.Div(
                                        className="card-title-group",
                                        children=[
                                            html.H2(f"{ba_short} Top 10 Extreme Peak Load Days", className="card-title"),
                                            html.P(
                                                "Highest hourly demand days in selected window, colored by year (2026 vs. 2025)",
                                                className="card-subtitle",
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                className="chart-wrap",
                                children=dcc.Loading(
                                    type="dot",
                                    color="#1D4ED8",
                                    children=dcc.Graph(id="graph-top-peaks", figure=fig_peaks, config=GRAPH_CONFIG),
                                ),
                            ),
                        ],
                    ),
                ],
            ),
        ]

    # Default Tab 1: Overview & Load Curves
    # Auto-select hourly resolution if user narrowed to <= 45 days, else daily
    default_res = "hourly" if (not sub.empty and sub["date"].nunique() <= 45) else "daily"
    fig_ts = build_timeseries_chart(sub, resolution=default_res)
    fig_shapes = build_daily_shapes_chart(sub, mode="weekday")
    fig_ldc = build_ldc_chart(sub)

    return [
        html.Div(
            className="card",
            **{"data-export-card": "timeseries"},
            children=[
                html.Div(
                    className="card-header",
                    children=[
                        html.Div(
                            className="card-title-group",
                            children=[
                                html.H2(f"{ba_short} Historical Load Profile: Actual Demand vs. Forecast", className="card-title"),
                                html.P(
                                    "Daily mean & min–max peaking envelope vs. day-ahead forecast (switch to Hourly for granular ramps)",
                                    className="card-subtitle",
                                ),
                            ],
                        ),
                        dcc.RadioItems(
                            id="ts-resolution-radio",
                            className="segmented-radio no-export",
                            options=[
                                {"label": "Daily", "value": "daily"},
                                {"label": "Weekly", "value": "weekly"},
                                {"label": "Hourly", "value": "hourly"},
                            ],
                            value=default_res,
                        ),
                    ],
                ),
                html.Div(
                    className="chart-wrap",
                    children=dcc.Loading(
                        type="dot",
                        color="#1D4ED8",
                        children=dcc.Graph(id="graph-timeseries", figure=fig_ts, config=GRAPH_CONFIG),
                    ),
                ),
            ],
        ),
        html.Div(
            className="grid-2col",
            children=[
                html.Div(
                    className="card",
                    **{"data-export-card": "daily-shapes"},
                    children=[
                        html.Div(
                            className="card-header",
                            children=[
                                html.Div(
                                    className="card-title-group",
                                    children=[
                                        html.H2("Typical 24-Hour Load Shapes", className="card-title"),
                                        html.P(
                                            "Diurnal profile (Weekday P10–P90 or seasonal)",
                                            className="card-subtitle",
                                        ),
                                    ],
                                ),
                                dcc.RadioItems(
                                    id="shape-mode-radio",
                                    className="segmented-radio no-export",
                                    options=[
                                        {"label": "Wkday/Wkend", "value": "weekday"},
                                        {"label": "Seasonal", "value": "season"},
                                    ],
                                    value="weekday",
                                ),
                            ],
                        ),
                        html.Div(
                            className="chart-wrap",
                            children=dcc.Loading(
                                type="dot",
                                color="#1D4ED8",
                                children=dcc.Graph(id="graph-daily-shapes", figure=fig_shapes, config=GRAPH_CONFIG),
                            ),
                        ),
                    ],
                ),
                html.Div(
                    className="card",
                    **{"data-export-card": "ldc"},
                    children=[
                        html.Div(
                            className="card-header",
                            children=[
                                html.Div(
                                    className="card-title-group",
                                    children=[
                                        html.H2("Load Duration Curve (LDC)", className="card-title"),
                                        html.P(
                                            "Ranked hourly demand showing Top-5% peaking tail, median, and 95% baseload floor",
                                            className="card-subtitle",
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            className="chart-wrap",
                            children=dcc.Loading(
                                type="dot",
                                color="#1D4ED8",
                                children=dcc.Graph(id="graph-ldc", figure=fig_ldc, config=GRAPH_CONFIG),
                            ),
                        ),
                    ],
                ),
            ],
        ),
    ]


# 5. Lightweight in-card toggle callbacks
@app.callback(
    Output("graph-timeseries", "figure"),
    Input("ts-resolution-radio", "value"),
    State("ba-dropdown", "value"),
    State("date-range", "start_date"),
    State("date-range", "end_date"),
    State("season-dropdown", "value"),
    prevent_initial_call=True,
)
def update_timeseries_resolution(resolution, ba, start_date, end_date, seasons):
    sub = filter_data(ba, start_date, end_date, seasons)
    return build_timeseries_chart(sub, resolution=resolution)


@app.callback(
    Output("graph-daily-shapes", "figure"),
    Input("shape-mode-radio", "value"),
    State("ba-dropdown", "value"),
    State("date-range", "start_date"),
    State("date-range", "end_date"),
    State("season-dropdown", "value"),
    prevent_initial_call=True,
)
def update_daily_shapes_mode(mode, ba, start_date, end_date, seasons):
    sub = filter_data(ba, start_date, end_date, seasons)
    return build_daily_shapes_chart(sub, mode=mode)


@app.callback(
    Output("graph-heatmap", "figure"),
    Input("heatmap-metric-radio", "value"),
    State("ba-dropdown", "value"),
    State("date-range", "start_date"),
    State("date-range", "end_date"),
    State("season-dropdown", "value"),
    prevent_initial_call=True,
)
def update_heatmap_metric(metric, ba, start_date, end_date, seasons):
    sub = filter_data(ba, start_date, end_date, seasons)
    return build_heatmap_chart(sub, metric=metric)


@app.callback(
    Output("graph-yoy-monthly", "figure"),
    Input("yoy-stat-radio", "value"),
    State("ba-dropdown", "value"),
    State("date-range", "start_date"),
    State("date-range", "end_date"),
    State("season-dropdown", "value"),
    prevent_initial_call=True,
)
def update_yoy_stat(stat, ba, start_date, end_date, seasons):
    sub = filter_data(ba, start_date, end_date, seasons)
    return build_yoy_monthly_chart(sub, stat=stat)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False, use_reloader=False)
