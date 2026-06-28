"""
CryoLunar AI — GIS Dashboard
==============================
Interactive multi-layer geospatial dashboard built with Folium + Plotly Dash.

Layers
------
1. Ice Probability Map (heatmap overlay)
2. Ice Zone Classification (coloured polygons)
3. Landing Site Rankings (star markers with popups)
4. Rover Traverse Routes (polylines)
5. Slope Map (optional toggle)
6. Shadow Mask / PSR regions (optional toggle)

Run
---
    python src/gis_dashboard.py          # Opens Dash app on http://localhost:8050
    OR call DashboardBuilder.export_html()  # Standalone Folium HTML map
"""

import os
import json
import logging
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

from src.utils import setup_logger, ensure_dirs

log = setup_logger("gis_dashboard")

try:
    import folium
    from folium import plugins as fplugins
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False
    log.warning("folium not installed — HTML map export disabled.")

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    log.warning("plotly not installed — interactive charts disabled.")

try:
    import dash
    from dash import dcc, html, Input, Output
    HAS_DASH = True
except ImportError:
    HAS_DASH = False
    log.warning("dash not installed — Dash app disabled.")


ZONE_COLOURS = {
    0: "#1a1a3e",
    1: "#3366cc",
    2: "#f5a623",
    3: "#27ae60",
}

ZONE_NAMES = {
    0: "No Ice",
    1: "Zone C — Low (<20%)",
    2: "Zone B — Medium (20-45%)",
    3: "Zone A — High (>45%)",
}

SITE_MARKER_COLOURS = ["#27ae60", "#2ecc71", "#f39c12", "#e67e22", "#e74c3c"]


class FoliumMapBuilder:
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        dash_cfg = config.get("dashboard", {})
        self.center = dash_cfg.get("map_center", [-89.5, 0.0])
        self.zoom = dash_cfg.get("map_zoom", 5)

    def build(self, prob_map, zone_map, landing_sites, traverse_plans,
              slope=None, shadow_mask=None, uncertainty=None,
              spatial_metadata=None, ice_stats=None):
        if not HAS_FOLIUM:
            raise ImportError("folium is required. pip install folium")

        m = folium.Map(location=self.center, zoom_start=self.zoom,
                       tiles=None, prefer_canvas=True)
        folium.TileLayer(tiles="CartoDB dark_matter", name="Dark Base",
                         attr="CartoDB").add_to(m)

        ice_layer = folium.FeatureGroup(name="Ice Probability Map", show=True)
        self._add_probability_heatmap(ice_layer, prob_map, spatial_metadata)
        ice_layer.add_to(m)

        zone_layer = folium.FeatureGroup(name="Ice Zone Classification", show=True)
        self._add_zone_polygons(zone_layer, zone_map, spatial_metadata)
        zone_layer.add_to(m)

        site_layer = folium.FeatureGroup(name="Landing Sites", show=True)
        self._add_landing_site_markers(site_layer, landing_sites)
        site_layer.add_to(m)

        traverse_layer = folium.FeatureGroup(name="Rover Traverses", show=True)
        self._add_traverse_routes(traverse_layer, traverse_plans)
        traverse_layer.add_to(m)

        if slope is not None:
            slope_layer = folium.FeatureGroup(name="Slope Map", show=False)
            self._add_image_overlay(slope_layer, self._slope_to_rgba(slope),
                                    spatial_metadata, "Slope Map", 0.55)
            slope_layer.add_to(m)

        if shadow_mask is not None:
            shadow_layer = folium.FeatureGroup(name="PSR Shadow Mask", show=False)
            self._add_shadow_overlay(shadow_layer, shadow_mask, spatial_metadata)
            shadow_layer.add_to(m)

        if uncertainty is not None:
            unc_layer = folium.FeatureGroup(name="Uncertainty Map", show=False)
            self._add_image_overlay(unc_layer, self._uncertainty_to_rgba(uncertainty),
                                    spatial_metadata, "Uncertainty", 0.60)
            unc_layer.add_to(m)

        folium.LayerControl(position="topright", collapsed=False).add_to(m)
        fplugins.Fullscreen(position="topleft").add_to(m)
        self._add_legend(m, ice_stats)
        self._add_title(m)
        log.info("Folium map built — %d sites, %d traverses",
                 len(landing_sites), len(traverse_plans))
        return m

    def _add_probability_heatmap(self, layer, prob_map, spatial_metadata):
        bounds = self._get_bounds(prob_map.shape, spatial_metadata)
        rgba = self._prob_to_rgba(prob_map)
        self._add_image_overlay(layer, rgba, spatial_metadata,
                                "Ice Probability", 0.65, bounds=bounds)

    def _add_image_overlay(self, layer, rgba, spatial_metadata, name,
                            opacity, bounds=None):
        if bounds is None:
            bounds = self._get_bounds(rgba.shape[:2], spatial_metadata)
        try:
            import base64
            from PIL import Image
            import io
            img = Image.fromarray(rgba, mode="RGBA")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            img_b64 = base64.b64encode(buf.getvalue()).decode()
            folium.raster_layers.ImageOverlay(
                image=f"data:image/png;base64,{img_b64}",
                bounds=bounds, opacity=opacity, name=name,
            ).add_to(layer)
        except Exception as e:
            log.warning("Image overlay failed (%s): %s", name, e)

    def _add_zone_polygons(self, layer, zone_map, spatial_metadata):
        bounds = self._get_bounds(zone_map.shape, spatial_metadata)
        lat_min, lon_min = bounds[0]
        lat_max, lon_max = bounds[1]
        H, W = zone_map.shape
        step = max(1, min(H, W) // 20)
        for r in range(0, H - step, step):
            for c in range(0, W - step, step):
                z = int(zone_map[r, c])
                if z == 0:
                    continue
                lat1 = lat_min + (r / H) * (lat_max - lat_min)
                lat2 = lat_min + ((r + step) / H) * (lat_max - lat_min)
                lon1 = lon_min + (c / W) * (lon_max - lon_min)
                lon2 = lon_min + ((c + step) / W) * (lon_max - lon_min)
                folium.Rectangle(
                    bounds=[[lat1, lon1], [lat2, lon2]],
                    color=ZONE_COLOURS[z], fill=True,
                    fill_color=ZONE_COLOURS[z], fill_opacity=0.35,
                    weight=0, tooltip=ZONE_NAMES[z],
                ).add_to(layer)

    def _add_landing_site_markers(self, layer, sites):
        for i, site in enumerate(sites):
            colour = SITE_MARKER_COLOURS[min(i, len(SITE_MARKER_COLOURS) - 1)]
            popup_html = f"""
            <div style='font-family:monospace;background:#1a1a2e;color:white;
                        padding:10px;border-radius:6px;min-width:200px'>
              <b style='color:{colour}'>#{site.rank} {site.site_id}</b><br>
              <hr style='border-color:#444'>
              Ice Prob: <b>{site.ice_probability*100:.1f}%</b> ({site.ice_zone})<br>
              Slope: <b>{site.slope_deg:.1f} deg</b><br>
              ({site.lat:.4f}, {site.lon:.4f})<br>
              {site.terrain_class}<br>
              Flat radius: {site.flatness_radius_m:.0f} m<br>
              Score: <b>{site.composite_score:.4f}</b><br>
              <hr style='border-color:#444'>
              <small>{site.notes}</small>
            </div>"""
            folium.Marker(
                location=[site.lat, site.lon],
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"#{site.rank} | Ice: {site.ice_probability*100:.0f}%",
                icon=folium.DivIcon(html=f"""
                    <div style='font-size:18px;color:{colour};
                                text-shadow:0 0 3px #000;font-weight:bold'>
                      star{site.rank}
                    </div>"""),
            ).add_to(layer)

    def _add_traverse_routes(self, layer, plans):
        colours = ["#00ffff", "#00ff88", "#ffaa00", "#ff66cc", "#ffff00"]
        for i, plan in enumerate(plans):
            if not plan.feasible or not plan.waypoints:
                continue
            coords = [[w.lat, w.lon] for w in plan.waypoints]
            colour = colours[i % len(colours)]
            popup_html = f"""
            <div style='font-family:monospace;background:#1a1a2e;
                        color:white;padding:8px;border-radius:6px'>
              <b style='color:{colour}'>{plan.start_site} to {plan.end_site}</b><br>
              Distance: {plan.total_distance_m:.0f} m<br>
              Time: {plan.total_time_hours:.1f} h<br>
              Waypoints: {len(plan.waypoints)}<br>
              Max slope: {plan.max_slope_encountered:.1f} deg<br>
              Mean ice: {plan.mean_ice_probability*100:.0f}%
            </div>"""
            folium.PolyLine(
                locations=coords, color=colour, weight=3, opacity=0.85,
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"{plan.start_site}->{plan.end_site} "
                        f"({plan.total_distance_m:.0f}m)",
            ).add_to(layer)
            for w in plan.waypoints[1:-1:3]:
                folium.CircleMarker(
                    location=[w.lat, w.lon], radius=3,
                    color=colour, fill=True, fill_opacity=0.8,
                    tooltip=f"WP{w.index}|slope={w.slope_deg:.1f}deg",
                ).add_to(layer)

    def _add_shadow_overlay(self, layer, shadow, spatial_metadata):
        bounds = self._get_bounds(shadow.shape, spatial_metadata)
        H, W = shadow.shape
        step = max(1, min(H, W) // 30)
        lat_min, lon_min = bounds[0]
        lat_max, lon_max = bounds[1]
        for r in range(0, H - step, step):
            for c in range(0, W - step, step):
                if shadow[r, c] > 0.5:
                    lat1 = lat_min + (r / H) * (lat_max - lat_min)
                    lat2 = lat_min + ((r + step) / H) * (lat_max - lat_min)
                    lon1 = lon_min + (c / W) * (lon_max - lon_min)
                    lon2 = lon_min + ((c + step) / W) * (lon_max - lon_min)
                    folium.Rectangle(
                        bounds=[[lat1, lon1], [lat2, lon2]],
                        color="#001133", fill=True, fill_color="#001133",
                        fill_opacity=0.5, weight=0,
                        tooltip="PSR - Permanently Shadowed Region",
                    ).add_to(layer)

    def _add_legend(self, m, ice_stats):
        zone_rows = "".join([
            f'<div style="display:flex;align-items:center;margin:3px 0">'
            f'<div style="width:16px;height:16px;background:{c};'
            f'border-radius:3px;margin-right:8px"></div>{ZONE_NAMES[z]}</div>'
            for z, c in ZONE_COLOURS.items() if z > 0
        ])
        stats_html = ""
        if ice_stats:
            for zn, stat in ice_stats.items():
                stats_html += (f"<div style='font-size:11px;color:#aaa'>"
                               f"{zn}: {stat.get('coverage_pct', 0):.1f}%</div>")
        legend_html = f"""
        <div style='position:fixed;bottom:30px;left:20px;z-index:9999;
                    background:#1a1a2e;color:white;padding:12px 16px;
                    border-radius:8px;border:1px solid #444;
                    font-family:monospace;font-size:12px;
                    box-shadow:0 4px 12px rgba(0,0,0,0.5)'>
          <b style='color:#00d4ff'>CryoLunar AI</b><br>
          <small style='color:#888'>Chandrayaan-2 DFSAR + OHRC</small>
          <hr style='border-color:#444;margin:6px 0'>
          <b>Ice Zones</b>{zone_rows}
          <hr style='border-color:#444;margin:6px 0'>
          <b>Coverage</b>{stats_html}
        </div>"""
        m.get_root().html.add_child(folium.Element(legend_html))

    def _add_title(self, m):
        title_html = """
        <div style='position:fixed;top:10px;left:50%;transform:translateX(-50%);
                    z-index:9999;background:rgba(10,10,30,0.88);color:white;
                    padding:8px 20px;border-radius:6px;border:1px solid #00d4ff;
                    font-family:monospace;text-align:center'>
          <b style='color:#00d4ff;font-size:15px'>CryoLunar AI</b>
          <span style='color:#aaa;font-size:12px'>
            -- Lunar South Polar Ice Detection & Landing Site Planning
          </span>
        </div>"""
        m.get_root().html.add_child(folium.Element(title_html))

    def _get_bounds(self, shape, spatial_metadata):
        if spatial_metadata and "bounds" in spatial_metadata:
            b = spatial_metadata["bounds"]
            return [[b.bottom, b.left], [b.top, b.right]]
        return [[-89.9, -180.0], [-85.0, 180.0]]

    def _prob_to_rgba(self, prob_map):
        H, W = prob_map.shape
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        rgba[:, :, 0] = np.clip(prob_map * 255, 0, 255).astype(np.uint8)
        rgba[:, :, 1] = np.clip((1 - prob_map) * 180, 0, 255).astype(np.uint8)
        rgba[:, :, 2] = 20
        rgba[:, :, 3] = np.clip(prob_map * 200 + 30, 0, 255).astype(np.uint8)
        return rgba

    def _slope_to_rgba(self, slope):
        H, W = slope.shape
        norm = np.clip(slope / 20.0, 0, 1)
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        rgba[:, :, 0] = (norm * 255).astype(np.uint8)
        rgba[:, :, 1] = ((1 - norm) * 200).astype(np.uint8)
        rgba[:, :, 2] = 30
        rgba[:, :, 3] = (norm * 180).astype(np.uint8)
        return rgba

    def _uncertainty_to_rgba(self, unc):
        H, W = unc.shape
        norm = np.clip(unc / (unc.max() + 1e-8), 0, 1)
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        rgba[:, :, 0] = (norm * 150).astype(np.uint8)
        rgba[:, :, 1] = 30
        rgba[:, :, 2] = (norm * 255).astype(np.uint8)
        rgba[:, :, 3] = (norm * 200).astype(np.uint8)
        return rgba


class PlotlyAnalytics:
    @staticmethod
    def landing_site_radar(sites):
        if not HAS_PLOTLY:
            raise ImportError("plotly required")
        categories = ["Ice Probability", "Slope Safety",
                      "Hazard Clearance", "Communication", "Shadow"]
        fig = go.Figure()
        colours = ["#00d4ff", "#27ae60", "#f39c12", "#e74c3c", "#9b59b6"]
        for i, site in enumerate(sites[:5]):
            values = [site.ice_probability, site.slope_score,
                      site.hazard_score, site.communication_score,
                      site.shadow_fraction]
            vals = values + [values[0]]
            cats = categories + [categories[0]]
            c = colours[i % len(colours)]
            fig.add_trace(go.Scatterpolar(
                r=vals, theta=cats, fill="toself",
                line=dict(color=c, width=2),
                name=f"#{site.rank} {site.site_id}", opacity=0.85,
            ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1],
                                gridcolor="#333", tickfont=dict(color="#aaa")),
                angularaxis=dict(gridcolor="#333",
                                 tickfont=dict(color="#ccc", size=11)),
                bgcolor="#0d0d1f",
            ),
            paper_bgcolor="#0a0a1a", font=dict(color="white"),
            title=dict(text="Landing Site Comparison (Radar)",
                       font=dict(color="white", size=14)),
            legend=dict(bgcolor="#1a1a2e", bordercolor="#444", borderwidth=1),
            height=450,
        )
        return fig

    @staticmethod
    def ice_zone_pie(ice_stats):
        if not HAS_PLOTLY:
            raise ImportError("plotly required")
        pie_colours = {
            "No Ice": "#1a1a3e",
            "Zone C — Low (<20%)": "#3366cc",
            "Zone B — Medium (20-45%)": "#f5a623",
            "Zone A — High (>45%)": "#27ae60",
        }
        labels = list(ice_stats.keys())
        values = [s.get("coverage_pct", 0) for s in ice_stats.values()]
        colours_ = [pie_colours.get(l, "#888") for l in labels]
        fig = go.Figure(go.Pie(
            labels=labels, values=values,
            marker=dict(colors=colours_, line=dict(color="#000", width=1)),
            textfont=dict(color="white"),
        ))
        fig.update_layout(
            title=dict(text="Ice Zone Coverage", font=dict(color="white")),
            paper_bgcolor="#0a0a1a", font=dict(color="white"),
            legend=dict(bgcolor="#1a1a2e", bordercolor="#444"), height=380,
        )
        return fig

    @staticmethod
    def landing_site_bar(sites):
        if not HAS_PLOTLY:
            raise ImportError("plotly required")
        ids = [s.site_id for s in sites]
        scores = [s.composite_score for s in sites]
        ice_probs = [s.ice_probability for s in sites]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=ids, y=scores,
            marker=dict(color=["rgba(0,200,100,0.85)"] * len(ids),
                        line=dict(color="#00d4ff", width=1)),
            text=[f"{s:.3f}" for s in scores], textposition="outside",
            textfont=dict(color="white"), name="Composite Score",
        ))
        fig.add_trace(go.Scatter(
            x=ids, y=ice_probs, mode="lines+markers",
            line=dict(color="#f39c12", width=2, dash="dot"),
            marker=dict(size=8, color="#f39c12"),
            name="Ice Probability", yaxis="y2",
        ))
        fig.update_layout(
            title=dict(text="Landing Site Rankings", font=dict(color="white")),
            paper_bgcolor="#0a0a1a", plot_bgcolor="#0d0d1f",
            font=dict(color="white"),
            yaxis=dict(title="Composite Score", gridcolor="#222"),
            yaxis2=dict(title="Ice Probability", overlaying="y",
                        side="right", range=[0, 1],
                        tickfont=dict(color="#f39c12")),
            legend=dict(bgcolor="#1a1a2e", bordercolor="#444"),
            height=380, bargap=0.3,
        )
        return fig

    @staticmethod
    def traverse_profile(plan):
        if not HAS_PLOTLY or not plan.waypoints:
            return go.Figure()
        dists = [w.cumulative_distance_m / 1000 for w in plan.waypoints]
        slopes = [w.slope_deg for w in plan.waypoints]
        ice_ps = [w.ice_probability for w in plan.waypoints]
        hazards = [w.hazard_level for w in plan.waypoints]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Slope Profile",
                                            "Ice Probability & Hazard"),
                            vertical_spacing=0.08)
        fig.add_trace(go.Scatter(x=dists, y=slopes, fill="tozeroy",
                                  fillcolor="rgba(255,100,30,0.3)",
                                  line=dict(color="#ff6422", width=2),
                                  name="Slope (deg)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=dists, y=ice_ps,
                                  line=dict(color="#00d4ff", width=2),
                                  name="Ice Probability"), row=2, col=1)
        fig.add_trace(go.Scatter(x=dists, y=hazards, fill="tozeroy",
                                  fillcolor="rgba(255,50,50,0.2)",
                                  line=dict(color="#e74c3c", width=1.5,
                                            dash="dot"),
                                  name="Hazard"), row=2, col=1)
        fig.update_layout(
            title=dict(text=f"Traverse: {plan.start_site} to {plan.end_site}",
                       font=dict(color="white")),
            paper_bgcolor="#0a0a1a", plot_bgcolor="#0d0d1f",
            font=dict(color="white"), height=420,
            legend=dict(bgcolor="#1a1a2e", bordercolor="#444"),
        )
        return fig


class DashboardBuilder:
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self.folium_builder = FoliumMapBuilder(config) if HAS_FOLIUM else None
        ensure_dirs(config.get("project", {}).get("output_dir", "data/outputs"))
        log.info("DashboardBuilder initialised.")

    def export_html_map(self, prob_map, zone_map, landing_sites, traverse_plans,
                         slope=None, shadow_mask=None, uncertainty=None,
                         ice_stats=None,
                         output_path="data/outputs/cryolunar_map.html",
                         spatial_metadata=None):
        if not HAS_FOLIUM:
            log.error("folium not installed — cannot export HTML map.")
            return None
        m = self.folium_builder.build(
            prob_map, zone_map, landing_sites, traverse_plans,
            slope=slope, shadow_mask=shadow_mask, uncertainty=uncertainty,
            ice_stats=ice_stats, spatial_metadata=spatial_metadata,
        )
        m.save(output_path)
        log.info("HTML map saved: %s", output_path)
        return output_path

    def export_plotly_figures(self, landing_sites, ice_stats,
                               traverse_plans, output_dir="data/outputs"):
        if not HAS_PLOTLY:
            log.warning("plotly not available.")
            return
        analytics = PlotlyAnalytics()
        ensure_dirs(output_dir)
        figs = {
            "radar": analytics.landing_site_radar(landing_sites),
            "pie": analytics.ice_zone_pie(ice_stats),
            "bar": analytics.landing_site_bar(landing_sites),
        }
        if traverse_plans and traverse_plans[0].feasible:
            figs["traverse"] = analytics.traverse_profile(traverse_plans[0])
        for name, fig in figs.items():
            path = os.path.join(output_dir, f"fig_{name}.html")
            fig.write_html(path)
            log.info("Plotly figure saved: %s", path)

    def launch_dash(self, pipeline_results: Dict):
        if not HAS_DASH:
            log.error("dash not installed.")
            return
        sites = pipeline_results.get("landing_sites", [])
        ice_stats = pipeline_results.get("ice_statistics", {})
        plans = pipeline_results.get("traverse_plans", [])
        analytics = PlotlyAnalytics()

        app = dash.Dash(__name__, title="CryoLunar AI")

        def kpi(label, value, colour):
            return html.Div([
                html.Div(value, style={"fontSize": "28px", "color": colour,
                                       "fontWeight": "bold",
                                       "fontFamily": "monospace"}),
                html.Div(label, style={"fontSize": "12px", "color": "#888",
                                        "fontFamily": "monospace"}),
            ], style={"background": "#1a1a2e", "borderRadius": "8px",
                       "padding": "12px 20px",
                       "borderLeft": f"3px solid {colour}", "flex": "1"})

        fig_radar = analytics.landing_site_radar(sites) if sites else go.Figure()
        fig_pie = analytics.ice_zone_pie(ice_stats) if ice_stats else go.Figure()
        fig_bar = analytics.landing_site_bar(sites) if sites else go.Figure()
        fig_prof = (analytics.traverse_profile(plans[0])
                    if plans and plans[0].feasible else go.Figure())

        high_pct = (ice_stats.get("Zone A — High (>45%)", {})
                    .get("coverage_pct", 0))

        app.layout = html.Div([
            html.Div([
                html.H1("CryoLunar AI",
                        style={"color": "#00d4ff", "margin": "0",
                               "fontFamily": "monospace"}),
                html.P("Lunar South Polar Ice Detection | "
                       "Chandrayaan-2 DFSAR + OHRC",
                       style={"color": "#888", "margin": "4px 0 0 0",
                              "fontFamily": "monospace", "fontSize": "13px"}),
            ], style={"background": "#0a0a1a", "padding": "16px 24px",
                      "borderBottom": "1px solid #00d4ff"}),

            html.Div([
                kpi("Landing Sites Found", str(len(sites)), "#27ae60"),
                kpi("Traverse Plans", str(len(plans)), "#00d4ff"),
                kpi("High Ice Coverage", f"{high_pct:.1f}%", "#f5a623"),
                kpi("Best Ice Score",
                    f"{sites[0].ice_probability*100:.0f}%" if sites else "N/A",
                    "#e74c3c"),
            ], style={"display": "flex", "gap": "16px",
                      "padding": "16px 24px", "background": "#0d0d1f"}),

            html.Div([
                html.Div([
                    dcc.Graph(figure=fig_pie,
                              config={"displayModeBar": False}),
                    dcc.Graph(figure=fig_radar,
                              config={"displayModeBar": False}),
                ], style={"width": "38%", "display": "flex",
                           "flexDirection": "column", "gap": "8px"}),
                html.Div([
                    dcc.Graph(figure=fig_bar,
                              config={"displayModeBar": False}),
                    dcc.Graph(figure=fig_prof,
                              config={"displayModeBar": False}),
                ], style={"width": "60%", "display": "flex",
                           "flexDirection": "column", "gap": "8px"}),
            ], style={"display": "flex", "gap": "16px",
                      "padding": "16px 24px", "background": "#0d0d1f",
                      "flexWrap": "wrap"}),
        ], style={"background": "#0a0a1a", "minHeight": "100vh"})

        dash_cfg = self.cfg.get("dashboard", {})
        log.info("Starting Dash on http://%s:%d",
                 dash_cfg.get("host", "0.0.0.0"),
                 dash_cfg.get("port", 8050))
        app.run(host=dash_cfg.get("host", "0.0.0.0"),
                port=dash_cfg.get("port", 8050),
                debug=dash_cfg.get("debug", False))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import load_config
    cfg = load_config("config.yaml")
    print("GIS Dashboard module loaded OK.")
    print(f"  Folium  : {HAS_FOLIUM}")
    print(f"  Plotly  : {HAS_PLOTLY}")
    print(f"  Dash    : {HAS_DASH}")
