"""
CryoLunar AI — PDF Mission Report Generator
=============================================
Produces a professional mission report PDF using FPDF2.

Sections
--------
1. Cover page — title, team, mission context
2. Executive Summary — key findings in bullet form
3. Data & Methodology — sensor specs, pipeline description
4. Ice Probability Maps — embedded matplotlib figures
5. Landing Site Rankings — formatted table
6. Rover Traverse — waypoint summary + statistics
7. Uncertainty Analysis — MC Dropout confidence metrics
8. Recommendations — actionable outputs for ISRO mission planners
"""

import os
import io
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

from src.utils import setup_logger, ensure_dirs

log = setup_logger("report_generator")

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False
    log.warning("fpdf2 not installed — PDF report disabled; HTML fallback will be used.")


# ── COLOURS & STYLES ─────────────────────────────────────────────────────────

ISRO_DARK  = (10, 10, 26)       # #0a0a1a
ISRO_BLUE  = (15, 52, 96)       # #0f3460
ACCENT_RED = (231, 76, 60)      # #e74c3c
ACCENT_YEL = (243, 156, 18)     # #f39c12
WHITE      = (255, 255, 255)
LIGHT_GREY = (200, 200, 210)
MID_GREY   = (130, 130, 150)
TEXT_DARK  = (30, 30, 50)


class ReportGenerator:
    """
    Generates a PDF mission report from CryoLunar AI pipeline outputs.

    Parameters
    ----------
    config : dict from config.yaml
    """
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self.rp_cfg = config.get("report", {})
        log.info("ReportGenerator initialised.")

    def generate(
        self,
        ice_result: Dict,
        landing_sites: List[Dict],
        traverse: Dict,
        maps_dir: str,
        output_path: str,
        run_id: str = "",
    ):
        """
        Generate and save the PDF report.

        Parameters
        ----------
        ice_result    : dict from IceMapper
        landing_sites : list from LandingSiteRanker
        traverse      : dict from RoverPathPlanner
        maps_dir      : directory containing saved map PNGs
        output_path   : where to save the PDF
        run_id        : pipeline run identifier
        """
        ensure_dirs(os.path.dirname(output_path))

        if HAS_FPDF:
            self._generate_pdf(ice_result, landing_sites, traverse,
                               maps_dir, output_path, run_id)
        else:
            # Fallback to HTML report
            html_path = output_path.replace(".pdf", ".html")
            self._generate_html(ice_result, landing_sites, traverse,
                                html_path, run_id)
            log.info("PDF unavailable — HTML report saved → %s", html_path)

    # ── PDF GENERATION ────────────────────────────────────────────────────────

    def _generate_pdf(self, ice_result, landing_sites, traverse,
                       maps_dir, output_path, run_id):
        pdf = CryoLunarPDF(
            title=self.rp_cfg.get("title", "CryoLunar AI — Mission Report"),
            team=self.rp_cfg.get("team", "CryoLunar AI | Bennett University"),
        )

        # ── 1. Cover page ─────────────────────────────────────────────────────
        pdf.add_cover_page(run_id)

        # ── 2. Executive Summary ──────────────────────────────────────────────
        pdf.add_page()
        pdf.section_header("1. Executive Summary")
        high_pct = float(100 * (ice_result["ice_class"] == 3).mean())
        med_pct = float(100 * (ice_result["ice_class"] == 2).mean())
        n_sites = len(landing_sites)
        top_score = landing_sites[0]["score"] if landing_sites else 0
        wp_count = len(traverse.get("waypoints", []))
        dist_km = traverse.get("total_distance_km", 0)

        summary_text = (
            f"CryoLunar AI analysed Chandrayaan-2 DFSAR dual-frequency SAR and OHRC "
            f"optical imagery to detect and characterise subsurface water ice in the "
            f"lunar south polar region. The dual-branch CNN with cross-modal attention "
            f"fusion identified {high_pct:.1f}% of the analysed scene as high-confidence "
            f"ice (P > 0.75) and a further {med_pct:.1f}% as medium-confidence (P = 0.45–0.75)."
        )
        pdf.body_text(summary_text)
        pdf.ln(4)

        findings = [
            f"{n_sites} ranked candidate landing zones identified and scored.",
            f"Top landing site score: {top_score:.3f} (combined ice + safety metric).",
            f"Optimal rover traverse: {dist_km:.2f} km | {wp_count} waypoints.",
            "Monte Carlo Dropout uncertainty quantification applied (50 forward passes).",
            "Pipeline is directly exportable as GeoTIFF, JSON, and PDF for ISRO mission planners.",
        ]
        pdf.bullet_list(findings)

        # ── 3. Data & Methodology ─────────────────────────────────────────────
        pdf.add_page()
        pdf.section_header("2. Data Sources & Methodology")

        pdf.subsection("2.1 Sensor Data")
        sensors = [
            ["Sensor", "Type", "Resolution", "Source"],
            ["DFSAR L-band (1.25 GHz)", "SAR Backscatter σ°", "75 m", "ISRO PRADAN"],
            ["DFSAR S-band (2.5 GHz)", "SAR Backscatter σ°", "75 m", "ISRO PRADAN"],
            ["CPR Map", "Circular Polarisation Ratio", "75 m", "ISRO PRADAN"],
            ["OHRC", "Optical Panchromatic", "0.32 m", "ISRO PRADAN"],
            ["LOLA DEM", "Terrain Elevation", "30 m", "NASA PDS"],
        ]
        pdf.table(sensors, col_widths=[60, 55, 30, 42])

        pdf.ln(6)
        pdf.subsection("2.2 AI/ML Pipeline")
        pipeline_steps = [
            "Radiometric calibration of DFSAR products to sigma-nought (σ°).",
            "Lee adaptive speckle filtering (7×7 window, 4 looks).",
            "SAR–optical co-registration via cross-correlation.",
            "Feature extraction: CPR anomaly maps, dual-frequency ratio, GLCM texture, "
            "surface roughness, shadow fraction, and thermal proxy.",
            "Dual-branch CNN: SAR branch and optical branch with CBAM attention modules.",
            "Cross-modal attention fusion layer (Multi-Head Attention, 4 heads).",
            "Focal Loss training (γ=2.0) to handle ice/no-ice class imbalance.",
            "MC Dropout uncertainty quantification (50 stochastic forward passes).",
        ]
        pdf.bullet_list(pipeline_steps)

        # ── 4. Ice Map Results ────────────────────────────────────────────────
        pdf.add_page()
        pdf.section_header("3. Ice Detection Results")

        # Stats table
        ice_stats = [
            ["Zone", "Threshold", "Coverage (%)"],
            ["High Confidence (Zone A)", "P > 0.75",
             f"{high_pct:.2f}%"],
            ["Medium Confidence (Zone B)", "0.45 < P ≤ 0.75",
             f"{med_pct:.2f}%"],
            ["Low Confidence (Zone C)", "0.20 < P ≤ 0.45",
             f"{float(100 * (ice_result['ice_class'] == 1).mean()):.2f}%"],
            ["No Ice Detected", "P ≤ 0.20",
             f"{float(100 * (ice_result['ice_class'] == 0).mean()):.2f}%"],
        ]
        pdf.table(ice_stats, col_widths=[80, 60, 47])

        # Embed ice map PNG if it exists
        summary_png = os.path.join(maps_dir, "ice_summary.png")
        if os.path.exists(summary_png):
            pdf.ln(6)
            pdf.image(summary_png, x=15, w=180)
            pdf.small_caption("Figure 1: Ice detection summary — probability map, "
                               "uncertainty, classification, and distribution.")
        else:
            pdf.ln(4)
            pdf.body_text("[Ice map figure not available — run full pipeline to generate]")

        # Colour PNG
        class_png = os.path.join(maps_dir, "ice_classification_colour.png")
        if os.path.exists(class_png):
            pdf.ln(6)
            pdf.image(class_png, x=15, w=180)
            pdf.small_caption("Figure 2: Ice classification map — "
                               "Red=High, Orange=Medium, Blue=Low, Dark=No Ice.")

        # ── 5. Landing Site Rankings ──────────────────────────────────────────
        pdf.add_page()
        pdf.section_header("4. Landing Site Rankings")
        pdf.body_text(
            "Candidate landing zones are scored using a weighted multi-criteria "
            "function combining ice probability (45%), slope safety (30%), "
            "hazard clearance (15%), and communication window (10%)."
        )
        pdf.ln(4)

        site_table = [
            ["Rank", "Score", "Ice Prob", "Slope (°)",
             "Slope Score", "Position"]
        ]
        for i, s in enumerate(landing_sites[:10]):
            site_table.append([
                f"#{i+1}",
                f"{s.get('score', 0):.3f}",
                f"{s.get('ice_prob', 0):.3f}",
                f"{s.get('slope_deg', 0):.1f}",
                f"{s.get('slope_score', 0):.3f}",
                f"({s.get('row', 0)}, {s.get('col', 0)})",
            ])
        pdf.table(site_table, col_widths=[18, 25, 25, 25, 30, 64])

        # ── 6. Rover Traverse ─────────────────────────────────────────────────
        pdf.add_page()
        pdf.section_header("5. Rover Traverse Plan")

        trav_stats = [
            ["Parameter", "Value"],
            ["Algorithm", traverse.get("algorithm", "A*").upper()],
            ["Total Waypoints", str(wp_count)],
            ["Total Distance", f"{dist_km:.3f} km"],
            ["Estimated Duration",
             f"{traverse.get('estimated_time_hrs', 0):.2f} hours"],
            ["Max Slope on Path",
             f"{traverse.get('max_slope_on_path_deg', 0):.1f}°"],
            ["Mean Ice Probability on Path",
             f"{traverse.get('mean_ice_prob_on_path', 0):.3f}"],
        ]
        pdf.table(trav_stats, col_widths=[100, 87])

        pdf.ln(6)
        pdf.body_text(
            "The A* algorithm uses a composite cost function weighting "
            "distance, terrain slope, hazard density, and communication "
            "window availability. The path maximises traversal through "
            "high-probability ice zones while keeping slope below 15°."
        )

        # ── 7. Uncertainty Analysis ───────────────────────────────────────────
        pdf.add_page()
        pdf.section_header("6. Uncertainty Analysis")

        mean_unc = float(ice_result["uncertainty"].mean())
        std_unc = float(ice_result["uncertainty"].std())
        high_unc_pct = float(100 * (ice_result["uncertainty"] > mean_unc + std_unc).mean())

        unc_stats = [
            ["Metric", "Value"],
            ["Mean Predictive Entropy", f"{mean_unc:.4f} nats"],
            ["Std. Dev. of Entropy", f"{std_unc:.4f} nats"],
            ["High-Uncertainty Pixels (>μ+σ)", f"{high_unc_pct:.2f}%"],
            ["MC Dropout Passes", "50"],
            ["Dropout Rate", "0.3"],
        ]
        pdf.table(unc_stats, col_widths=[120, 67])

        pdf.ln(6)
        pdf.body_text(
            "Monte Carlo Dropout provides a principled measure of epistemic "
            "uncertainty — pixels where the model is least confident. High-uncertainty "
            "regions should be flagged for additional ground-truth validation before "
            "finalising landing site selection."
        )

        # ── 8. Recommendations ───────────────────────────────────────────────
        pdf.add_page()
        pdf.section_header("7. Recommendations for ISRO Mission Planners")

        recs = [
            "Priority landing zone: Rank #1 site (highest combined score). "
            "Characterise with additional orbital passes before commit.",
            "Cross-validate high-CPR anomalies with Mini-RF / LRO data "
            "to confirm subsurface ice interpretation.",
            "Deploy rover traverse along the A*-optimised path, staging "
            "at intermediate waypoints for instrument deployment.",
            "Avoid high-uncertainty zones (entropy > μ+σ) for primary "
            "landing; treat as secondary science targets.",
            "The CryoLunar AI pipeline can be re-run on updated DFSAR "
            "acquisitions; outputs are GeoTIFF-compatible with ISRO GIS tools.",
            "Recommended for integration into the Chandrayaan-4 / LUPEX "
            "pre-mission planning toolchain.",
        ]
        pdf.bullet_list(recs)

        # ── Footer / References ───────────────────────────────────────────────
        pdf.ln(8)
        pdf.section_header("References")
        refs = [
            "Spudis et al. (2010). Evidence for water ice on the Moon. GRL.",
            "Raney et al. (2011). The lunar Mini-RF radars. Proc. IEEE.",
            "Woo et al. (2018). CBAM: Convolutional Block Attention Module. ECCV.",
            "Gal & Ghahramani (2016). Dropout as a Bayesian approximation. ICML.",
            "ISRO PRADAN Portal: https://pradan.issdc.gov.in",
            "NASA LOLA PDS: https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1",
        ]
        for ref in refs:
            pdf.body_text(f"• {ref}")
            pdf.ln(1)

        pdf.output(output_path)
        log.info("PDF report saved → %s", output_path)

    # ── HTML FALLBACK ─────────────────────────────────────────────────────────

    def _generate_html(self, ice_result, landing_sites, traverse,
                        output_path, run_id):
        """Minimal HTML report when fpdf2 is unavailable."""
        high_pct = float(100 * (ice_result["ice_class"] == 3).mean())
        med_pct = float(100 * (ice_result["ice_class"] == 2).mean())
        dist_km = traverse.get("total_distance_km", 0)
        wp_count = len(traverse.get("waypoints", []))

        rows = ""
        for i, s in enumerate(landing_sites[:10]):
            rows += f"<tr><td>#{i+1}</td><td>{s.get('score',0):.3f}</td>" \
                    f"<td>{s.get('ice_prob',0):.3f}</td>" \
                    f"<td>{s.get('slope_deg',0):.1f}°</td></tr>"

        html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<title>CryoLunar AI Report</title>
<style>body{{font-family:sans-serif;background:#0a0a1a;color:#e0e0e0;padding:40px}}
h1{{color:#3498db}}h2{{color:#f39c12;margin-top:30px}}
table{{border-collapse:collapse;width:100%;margin:10px 0}}
th{{background:#16213e;padding:8px;color:#3498db}}
td{{padding:8px;border-bottom:1px solid #2a2a4a}}
</style></head><body>
<h1>🌙 CryoLunar AI — Mission Report</h1>
<p>Run ID: {run_id} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<h2>Ice Detection Summary</h2>
<p>High confidence ice: <b>{high_pct:.1f}%</b> | Medium: <b>{med_pct:.1f}%</b></p>
<p>Rover traverse: <b>{dist_km:.2f} km</b> | {wp_count} waypoints</p>
<h2>Landing Site Rankings</h2>
<table><tr><th>Rank</th><th>Score</th><th>Ice Prob</th><th>Slope</th></tr>
{rows if rows else '<tr><td colspan="4">No sites</td></tr>'}
</table>
</body></html>"""
        with open(output_path, "w") as f:
            f.write(html)


# ── FPDF SUBCLASS ─────────────────────────────────────────────────────────────

class CryoLunarPDF(FPDF if HAS_FPDF else object):
    """Custom FPDF subclass with CryoLunar AI styling."""

    def __init__(self, title="CryoLunar AI", team=""):
        if not HAS_FPDF:
            raise ImportError("fpdf2 required for PDF generation.")
        super().__init__()
        self.title_text = title
        self.team_text = team
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(15, 15, 15)

    def header(self):
        self.set_fill_color(*ISRO_BLUE)
        self.rect(0, 0, 210, 12, "F")
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(*LIGHT_GREY)
        self.set_xy(0, 2)
        self.cell(0, 8, "CryoLunar AI  |  Bharatiya Antariksh Hackathon 2026",
                  align="C")
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MID_GREY)
        self.cell(0, 10,
                  f"Page {self.page_no()}  |  CryoLunar AI  |  Bennett University",
                  align="C")

    def add_cover_page(self, run_id=""):
        self.add_page()
        # Background
        self.set_fill_color(*ISRO_DARK)
        self.rect(0, 0, 210, 297, "F")
        # Blue header band
        self.set_fill_color(*ISRO_BLUE)
        self.rect(0, 50, 210, 60, "F")
        # Red accent stripe
        self.set_fill_color(*ACCENT_RED)
        self.rect(0, 108, 210, 3, "F")

        # Title
        self.set_font("Helvetica", "B", 22)
        self.set_text_color(*WHITE)
        self.set_xy(0, 60)
        self.cell(210, 12, "CryoLunar AI", align="C")
        self.set_font("Helvetica", "", 13)
        self.set_xy(0, 76)
        self.cell(210, 8,
                  "Subsurface Ice Detection & Mission Planning System", align="C")
        self.set_font("Helvetica", "I", 10)
        self.set_text_color(*LIGHT_GREY)
        self.set_xy(0, 87)
        self.cell(210, 8, "Lunar South Polar Region — Chandrayaan-2 DFSAR + OHRC",
                  align="C")

        # Details block
        self.set_font("Helvetica", "", 11)
        self.set_text_color(*LIGHT_GREY)
        details = [
            ("Hackathon", "Bharatiya Antariksh Hackathon 2026"),
            ("Team", "CryoLunar AI — Bennett University"),
            ("Members", "Maligi Yashika · VS Santhosh · Shagun Gaur"),
            ("Problem", "PS — Chandrayaan-2 Radar Ice Detection"),
            ("Run ID", run_id or "N/A"),
            ("Generated", datetime.now().strftime("%d %B %Y, %H:%M UTC")),
        ]
        y = 130
        for label, value in details:
            self.set_xy(30, y)
            self.set_font("Helvetica", "B", 10)
            self.set_text_color(*ACCENT_YEL)
            self.cell(50, 8, label + ":")
            self.set_font("Helvetica", "", 10)
            self.set_text_color(*WHITE)
            self.cell(130, 8, value)
            y += 12

    def section_header(self, text: str):
        self.set_fill_color(*ISRO_BLUE)
        self.set_text_color(*WHITE)
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 10, text, fill=True, ln=True)
        self.set_fill_color(*ACCENT_RED)
        self.rect(15, self.get_y(), 180, 1, "F")
        self.ln(4)
        self.set_text_color(*TEXT_DARK)

    def subsection(self, text: str):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(*ISRO_BLUE)
        self.cell(0, 8, text, ln=True)
        self.set_text_color(*TEXT_DARK)

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*TEXT_DARK)
        self.multi_cell(0, 5, text)

    def bullet_list(self, items: List[str]):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*TEXT_DARK)
        for item in items:
            self.set_x(20)
            self.cell(6, 6, "•")
            self.set_x(26)
            self.multi_cell(0, 6, item)

    def small_caption(self, text: str):
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*MID_GREY)
        self.cell(0, 6, text, align="C", ln=True)
        self.set_text_color(*TEXT_DARK)

    def table(self, rows: List[List[str]],
              col_widths: Optional[List[float]] = None):
        """Render a data table."""
        n_cols = len(rows[0]) if rows else 0
        if col_widths is None:
            col_widths = [180 / n_cols] * n_cols

        for r_idx, row in enumerate(rows):
            is_header = (r_idx == 0)
            if is_header:
                self.set_fill_color(*ISRO_BLUE)
                self.set_text_color(*WHITE)
                self.set_font("Helvetica", "B", 9)
            else:
                fill = r_idx % 2 == 0
                self.set_fill_color(235, 235, 245) if fill else self.set_fill_color(*WHITE)
                self.set_text_color(*TEXT_DARK)
                self.set_font("Helvetica", "", 9)

            for cell, w in zip(row, col_widths):
                self.cell(w, 7, str(cell), border=1, fill=True)
            self.ln()
        self.set_text_color(*TEXT_DARK)
