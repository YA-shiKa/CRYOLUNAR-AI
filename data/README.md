# CryoLunar AI — Data Directory

Place real Chandrayaan-2 DFSAR and LOLA DEM files here.

## Required Files (21.5 GB total)

### DFSAR — Download from ISRO PRADAN Portal
https://pradan.issdc.gov.in

```
data/raw/dfsar/
│
├── y4r_sp_east/          (~2.5 GB — USE THIS FIRST: smaller, full coverage)
│   ├── ch2_sar_ndxl_20250630my4rspeast_d_evn_xx_fp_xx_xxx.tif  (even-bounce)
│   ├── ch2_sar_ndxl_20250630my4rspeast_d_odd_xx_fp_xx_xxx.tif  (odd-bounce)
│   ├── ch2_sar_ndxl_20250630my4rspeast_d_hlx_xx_fp_xx_xxx.tif  (helix)
│   └── ch2_sar_ndxl_20250630my4rspeast_d_vol_xx_fp_xx_xxx.tif  (volume — PRIMARY ice)
│
├── mpcp_sp_east/         (~1.9 GB — USE THIS FIRST: smaller, full coverage)
│   ├── ch2_sar_ndxl_20250630mpcpspeast_d_cpr_xx_fp_xx_xxx.tif  (CPR — PRIMARY ice)
│   ├── ch2_sar_ndxl_20250630mpcpspeast_d_srd_xx_fp_xx_xxx.tif  (SRD)
│   └── ch2_sar_ndxl_20250630mpcpspeast_d_trt_xx_fp_xx_xxx.tif  (TRT)
│
├── y4r_sp_west/          (~9.6 GB — optional, wider coverage)
│   └── [same 4 files: evn, odd, hlx, vol]
│
└── mpcp_sp_west/         (~7.2 GB — optional, wider coverage)
    └── [same 3 files: cpr, srd, trt]
```

### LOLA DEM — Download from USGS Astrogeology
https://astrogeology.usgs.gov/search/map/Moon/LRO/NAC/LROC_NAC_DEM_SPole_4mp

```
data/raw/dem/
└── MOON_LRO_NAC_DEM_89S210E_4mp.tif    (~296 MB)
```

### OHRC — NOT available for south pole
```
data/raw/ohrc/
└── (empty — pipeline auto-generates synthetic optical from LOLA DEM)
```

## Scientific Channel Descriptions

| File suffix | Channel | Ice relevance |
|---|---|---|
| `evn` | Even-bounce (Y4R) | Surface/dihedral features |
| `odd` | Odd-bounce (Y4R) | Direct surface backscatter |
| `hlx` | Helix scattering (Y4R) | Cross-polarisation volume |
| `vol` | Volume scattering (Y4R) | **PRIMARY ice indicator** — subsurface penetration |
| `cpr` | Circular Polarisation Ratio (MPCP) | **PRIMARY ice signal** — coherent scattering |
| `srd` | Single-bounce Eigenvalue Relative Difference | Secondary ice indicator |
| `trt` | T-Ratio (MPCP) | Scattering mechanism classification |

Reference: Putrevu et al. 2023, DOI: 10.1029/2023JE007745

## Running with real data

```bash
python pipeline.py --real-data --epochs 100
```

## Running with synthetic data (no files needed)

```bash
python pipeline.py --synthetic --scene-height 256 --scene-width 256 --epochs 50
```
