"""
CryoLunar AI — Data Checker
=============================
Run this BEFORE pipeline.py --real-data to verify all DFSAR and DEM
files are present, readable, and have sensible values.

Usage
-----
    python check_data.py
    python check_data.py --config config.yaml
"""

import os, sys, argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.utils import load_config, setup_logger

log = setup_logger("check_data")

# Correct folder names matching real disk structure
EXPECTED_BANDS = {
    "my4r_east":  ["evn", "odd", "hlx", "vol"],
    "my4r_west":  ["evn", "odd", "hlx", "vol"],
    "mpcp_east":  ["cpr", "srd", "trt"],
    "mpcp_west":  ["cpr", "srd", "trt"],
}

BAND_DESCRIPTIONS = {
    "evn": "Even-bounce (Y4R)  — surface/dihedral scatter",
    "odd": "Odd-bounce  (Y4R)  — direct surface backscatter",
    "hlx": "Helix       (Y4R)  — volume cross-scatter",
    "vol": "Volume      (Y4R)  — PRIMARY ice indicator",
    "cpr": "CPR        (MPCP) — PRIMARY ice signal (coherent scatter)",
    "srd": "SRD        (MPCP) — secondary ice indicator",
    "trt": "TRT        (MPCP) — scattering mechanism classification",
}

# Expected fill values per band type
Y4R_FILL  = 0.0        # Y4R background outside swath = exactly 0
LOLA_FILL = -3.4e38    # LOLA nodata sentinel

# Expected NaN/fill % for a circular polar swath (65% is normal)
MAX_FILL_PCT_DFSAR = 80.0


def check_geotiff(path: str, band_type: str = "generic") -> dict:
    """Check a single GeoTIFF. Returns info dict."""
    result = {
        "path": path, "band_type": band_type,
        "exists": os.path.exists(path),
        "readable": False, "shape": None,
        "fill_pct": None, "value_range": None,
        "crs": None, "resolution_m": None,
        "warnings": [], "errors": [],
    }
    if not result["exists"]:
        result["errors"].append(f"File not found: {path}")
        return result

    try:
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(path) as src:
            result["readable"]     = True
            result["shape"]        = (src.height, src.width)
            result["crs"]          = str(src.crs)
            result["resolution_m"] = round(float(src.res[0]), 2) if src.res else None

            H, W = src.height, src.width

            # Sample multiple regions (not just centre — swath may miss centre)
            samples = []
            for ry, rx in [(0.25, 0.5), (0.5, 0.25), (0.5, 0.75), (0.75, 0.5)]:
                ro = max(0, int(H*ry) - 256)
                co = max(0, int(W*rx) - 256)
                hr = min(512, H - ro)
                wr = min(512, W - co)
                if hr > 0 and wr > 0:
                    tile = src.read(1, window=Window(co, ro, wr, hr)).astype(np.float64)
                    samples.append(tile)

            data = np.concatenate([s.flatten() for s in samples]) if samples else np.array([])

            # Apply fill masking
            nodata = src.nodata
            if nodata is not None:
                data = np.where(data == nodata, np.nan, data)
            data = np.where(np.abs(data) > 1e6, np.nan, data)

            # Y4R: fill = 0.0 (mask zeros if they dominate)
            if band_type == "y4r":
                zero_frac = (data == 0.0).mean() if len(data) > 0 else 0
                if zero_frac > 0.3:
                    data = np.where(data == 0.0, np.nan, data)

            fill_pct = 100 * np.isnan(data).mean() if len(data) > 0 else 100
            result["fill_pct"] = round(fill_pct, 1)

            valid = data[~np.isnan(data)] if len(data) > 0 else np.array([])
            if len(valid) > 0:
                result["value_range"] = (round(float(valid.min()), 4),
                                          round(float(valid.max()), 4))

            # Warnings — adjusted for circular polar swath geometry
            if fill_pct > MAX_FILL_PCT_DFSAR and band_type in ("y4r", "mpcp"):
                result["warnings"].append(
                    f"Very high fill ({fill_pct:.1f}%) — "
                    f"expected ~65% for polar swath, >80% unusual")
            elif fill_pct > 90 and band_type == "lola":
                result["warnings"].append(
                    f"High DEM fill ({fill_pct:.1f}%) — "
                    f"normal if ROI is at edge of DEM coverage")
            if len(valid) > 0 and valid.min() == valid.max():
                result["errors"].append("All valid pixels identical — file may be corrupt")
            if result["shape"][0] < 10 or result["shape"][1] < 10:
                result["errors"].append(f"Tiny shape {result['shape']} — likely corrupt")

    except Exception as e:
        result["errors"].append(f"Read error: {e}")

    return result


def run_checks(cfg: dict, verbose: bool = True) -> bool:
    """Run all data checks. Returns True if ready for --real-data run."""
    try:
        import rasterio
    except ImportError:
        print("\n[ERROR] rasterio is not installed.")
        print("  pip install rasterio")
        print("  conda install -c conda-forge rasterio  (Windows recommended)")
        return False

    dcfg     = cfg.get("data", {})
    dfsar    = dcfg.get("dfsar", {})
    lola_cfg = dcfg.get("lola_dem", {})

    all_results   = []
    dfsar_found   = 0
    dfsar_total   = 0
    critical_found = {"vol": False, "cpr": False}

    print("\n" + "="*72)
    print("  CryoLunar AI — Data Checker")
    print("="*72)

    # ── DFSAR files ──────────────────────────────────────────────────────────
    print("\n[DFSAR Files — Chandrayaan-2 ISRO PRADAN Portal]\n")
    print("  Note: ~65% fill is NORMAL for circular polar swath geometry\n")

    for group, band_names in EXPECTED_BANDS.items():
        group_cfg  = dfsar.get(group, {})
        band_type  = "y4r" if "y4r" in group or "my4r" in group else "mpcp"
        print(f"  {group}/")

        for band in band_names:
            path = group_cfg.get(band, "")
            dfsar_total += 1

            if not path:
                print(f"    [------] {band:4s}  — not configured in config.yaml")
                continue

            res = check_geotiff(path, band_type)
            all_results.append(res)

            if res["exists"] and res["readable"] and not res["errors"]:
                dfsar_found += 1
                if band in critical_found:
                    critical_found[band] = True

                shape_str = (f"{res['shape'][0]:,}×{res['shape'][1]:,}"
                             if res["shape"] else "?")
                fill_str  = (f"{res['fill_pct']:.1f}% fill"
                             if res["fill_pct"] is not None else "")
                rng_str   = (f"[{res['value_range'][0]:.4f}, {res['value_range'][1]:.4f}]"
                             if res["value_range"] else "no valid data")
                status    = "  OK  " if not res["warnings"] else " WARN "

                print(f"    [{status}] {band:4s}  {shape_str:>16}  "
                      f"{fill_str:>12}  {rng_str}")
                if verbose and res["warnings"]:
                    for w in res["warnings"]:
                        print(f"             ⚠  {w}")
            elif res["exists"] and not res["readable"]:
                print(f"    [ERROR ] {band:4s}  exists but unreadable")
                for e in res["errors"]:
                    print(f"             ✗  {e}")
            else:
                print(f"    [ MISS ] {band:4s}  {BAND_DESCRIPTIONS.get(band,'')}")
                print(f"             Path: {os.path.relpath(path) if path else '(not set)'}")

    print(f"\n  DFSAR: {dfsar_found}/{dfsar_total} files readable")

    # ── LOLA DEM ─────────────────────────────────────────────────────────────
    print("\n[LOLA DEM — USGS Astrogeology]\n")
    dem_path = lola_cfg.get("path", "")
    dem_ok   = False
    if dem_path:
        res    = check_geotiff(dem_path, "lola")
        dem_ok = res["exists"] and res["readable"] and not res["errors"]
        all_results.append(res)
        if dem_ok:
            shape_str = (f"{res['shape'][0]:,}×{res['shape'][1]:,}"
                         if res["shape"] else "?")
            crs_str   = (res["crs"][:45] if res["crs"] else "?")
            fill_str  = (f"{res['fill_pct']:.1f}% fill"
                         if res["fill_pct"] is not None else "")
            rng_str   = (f"elev [{res['value_range'][0]:.1f}, {res['value_range'][1]:.1f}] m"
                         if res["value_range"] else "no valid data")
            print(f"  [  OK  ] LOLA DEM  {shape_str:>16}  {fill_str:>12}  {rng_str}")
            print(f"           CRS: {crs_str}")
            if res["warnings"]:
                for w in res["warnings"]:
                    print(f"           ⚠  {w}")
        else:
            print(f"  [ MISS ] LOLA DEM")
            print(f"           Path: {dem_path}")
            print("           Download: https://astrogeology.usgs.gov/search/map/"
                  "Moon/LRO/NAC/LROC_NAC_DEM_SPole_4mp")
    else:
        print("  [------] LOLA DEM path not set in config.yaml")

    # ── OHRC ─────────────────────────────────────────────────────────────────
    print("\n[OHRC — South Pole]\n")
    print("  [  OK  ] Not available for south pole — expected.")
    print("           Pipeline derives synthetic optical from LOLA DEM.\n")

    # ── SUMMARY ──────────────────────────────────────────────────────────────
    all_errors   = [r for r in all_results if r.get("errors")]
    all_warnings = [r for r in all_results if r.get("warnings")]
    ready        = critical_found["vol"] and critical_found["cpr"] and dem_ok

    print("="*72)
    print("  SUMMARY")
    print("="*72)
    print(f"  DFSAR files readable : {dfsar_found}/{dfsar_total}")
    print(f"  Y4R-vol present      : {'YES ✓' if critical_found['vol'] else 'NO  ✗ (PRIMARY ice band)'}")
    print(f"  MPCP-cpr present     : {'YES ✓' if critical_found['cpr'] else 'NO  ✗ (PRIMARY ice band)'}")
    print(f"  LOLA DEM present     : {'YES ✓' if dem_ok else 'NO  ✗'}")
    print(f"  Errors               : {len(all_errors)}")
    print(f"  Warnings             : {len(all_warnings)}")
    print()

    if ready:
        print("  ✅  READY — all critical files present.")
        print()
        print("  Recommended run order:")
        print("    python pipeline.py --real-data --stages 1,2,3,4")
        print("    python pipeline.py --real-data --stages 5,6,7,8,9 --skip-train")
        print()
        print("  Or full pipeline in one command:")
        print("    python pipeline.py --real-data --epochs 100")
    else:
        print("  ⚠️   NOT FULLY READY")
        if not critical_found["vol"]:
            print("  ✗  vol missing — check data/raw/dfsar/my4r_east/")
        if not critical_found["cpr"]:
            print("  ✗  cpr missing — check data/raw/dfsar/mpcp_east/")
        if not dem_ok:
            print("  ✗  LOLA DEM missing — download from USGS")
        print()
        print("  Pipeline will use SYNTHETIC FALLBACK for missing bands.")
        print("  You can still run: python pipeline.py --real-data --epochs 100")
        print("  (partial real data + synthetic fill-in)")

    print()
    print("  To run with 100% synthetic data (no real files needed):")
    print("  python pipeline.py --synthetic --scene-height 256 --scene-width 256 --epochs 50")
    print("="*72)
    return ready


def main():
    p = argparse.ArgumentParser(description="CryoLunar AI — Data file checker")
    p.add_argument("--config",  default="config.yaml")
    p.add_argument("--verbose", action="store_true", default=True)
    args = p.parse_args()
    cfg  = load_config(args.config)
    ready = run_checks(cfg, verbose=args.verbose)
    sys.exit(0 if ready else 1)


if __name__ == "__main__":
    main()
