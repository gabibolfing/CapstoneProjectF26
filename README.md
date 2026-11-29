# CapstoneProjectF26

Surface photometry, 1D bulge+disk profile decomposition, and $(g - r)$ color analysis for our Fall 2026 galaxy sample using DESI Legacy Survey (`grz`) cutouts, DS9 region masks, and Python fitting scripts.

## Overview
- **Photometry & Decomposition:** Measures integrated $g$- and $r$-band aperture fluxes, $(g - r)$ colors, and 1D radial surface brightness profiles decomposed into Sérsic bulge and exponential disk components ($D/T$ and $B/T = 1 - D/T$), with pure/single-Sérsic handling (`D/T = 0`) where appropriate.
- **Masking & Edge Cases:** Uses DS9 regions for galaxy apertures, background sky regions, and `-circle` / `-ellipse` masks for contaminating stars, knots, and companions; excludes targets compromised by core saturation/clipping.
- **Catalogs & Outputs:**
  - `outputs/photometry_joseph.csv` — Standardized photometry and decomposition catalog for Joseph's data (`59` rows across `19` unique targets).
  - `outputs/photometry_combined.csv` — Combined catalog merging `photometry_joseph.csv` with extracted plot values for Gabi's data (`NGC 2441`, `NGC 2742`, `NGC 3780`, `NGC 4185`, `NGC 5154`, `NGC 5341`).
  - Diagnostic plots for individual galaxy decompositions and combined $D/T$ (and $B/T$) vs. $(g - r)$ comparisons.
