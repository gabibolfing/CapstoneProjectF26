# =========================================================================
# BATCH SURFACE PHOTOMETRY & DECOMPOSITION PIPELINE (PART 4)
# =========================================================================
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval

try:
    from photutils.aperture import (
        EllipticalAnnulus,
        EllipticalAperture,
        aperture_photometry,
    )
except ImportError:
    raise ImportError("photutils is required: install via `pip install photutils`")

from scipy.optimize import curve_fit
from scipy.special import gamma


# -------------------------------------------------------------------------
# 1. PHOTOMETRIC & MODEL FUNCTIONS
# -------------------------------------------------------------------------
def flux_to_mu(I_val, pix_scale):
    """Convert surface brightness [nmgy / pix^2] to AB mag / arcsec^2."""
    return 22.5 - 2.5 * np.log10(np.maximum(I_val, 1e-6) / (pix_scale**2))


def sersic_bulge(r, Ie, Re, n):
    """1D Sersic profile [nmgy / pix^2] for bulge component."""
    bn = 1.9992 * n - 0.3271
    return Ie * np.exp(-bn * ((r / Re) ** (1.0 / n) - 1.0))


def exp_disk(r, I0, Rd):
    """1D Exponential profile [nmgy / pix^2] for disk component."""
    return I0 * np.exp(-r / Rd)


def bulge_plus_disk_mu(r, Ie, Re, n, I0, Rd, pix_scale):
    """Combined bulge + disk model in AB surface brightness [mag / arcsec^2]."""
    total_flux = sersic_bulge(r, Ie, Re, n) + exp_disk(r, I0, Rd)
    return flux_to_mu(total_flux, pix_scale)


def compute_dt_from_params(Ie, Re, n, I0, Rd, q_axis, pix_scale):
    """Analytically integrate 2D Sersic bulge & exponential disk fluxes [nmgy]."""
    bn = 1.9992 * n - 0.3271
    Fb = (
        2.0
        * np.pi
        * n
        * q_axis
        * Ie
        * ((Re / pix_scale) ** 2)
        * (np.exp(bn) / (bn ** (2.0 * n)))
        * gamma(2.0 * n)
    )
    Fd = 2.0 * np.pi * q_axis * I0 * ((Rd / pix_scale) ** 2)
    tot = Fb + Fd
    dt = np.where(tot > 0, Fd / tot, np.nan)
    return Fb, Fd, dt


# -------------------------------------------------------------------------
# 2. TARGET FILE PARSER & DS9 REGION PARSER
# -------------------------------------------------------------------------
def load_targets_file(filepath):
    """Parse a '---'-delimited text file of galaxy metadata and DS9 region blocks."""
    raw_text = Path(filepath).read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^---\s*$", raw_text)
    targets = []

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        if "regions:" not in block:
            raise ValueError(f"Block missing 'regions:' section:\n{block[:120]}")

        header_part, reg_part = block.split("regions:", 1)
        meta = {}
        for line in header_part.strip().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip()

        if "name" not in meta or "ra" not in meta or "dec" not in meta:
            raise ValueError(
                f"Target block must include name, ra, and dec. Got: {meta}"
            )

        targets.append(
            {
                "name": meta["name"],
                "ra": float(meta["ra"]),
                "dec": float(meta["dec"]),
                "size": int(meta.get("size", 256)),
                "layer": meta.get("layer", "ls-dr10"),
                "pixscale": float(meta.get("pixscale", 0.262)),
                "plate": meta.get("plate", "").strip(),
                "ifu": meta.get("ifu", "").strip(),
                "ifu_url": meta.get("ifu_url", "").strip(),
                "regions_text": reg_part.strip(),
            }
        )

    return targets


def parse_ds9_regions(reg_str, img_shape):
    """Parse DS9 'image' region text into star_mask, sky_mask, and gal_ellipse."""
    yy, xx = np.indices(img_shape)
    star_mask = np.zeros(img_shape, dtype=bool)
    sky_mask = np.zeros(img_shape, dtype=bool)
    gal_ellipse = None

    for line in reg_str.strip().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "global", "image", "physical")):
            continue

        is_exclude = line.startswith("-")
        clean = line.lstrip("-")

        if clean.lower().startswith("circle"):
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", clean)]
            if len(nums) >= 3:
                xc, yc, rc = nums[0] - 1.0, nums[1] - 1.0, nums[2]
                mask_circle = ((xx - xc) ** 2 + (yy - yc) ** 2) <= (rc**2)
                if is_exclude:
                    star_mask |= mask_circle
                else:
                    sky_mask |= mask_circle

        elif clean.lower().startswith("ellipse"):
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", clean)]
            if len(nums) >= 5:
                xc, yc, angle = nums[0] - 1.0, nums[1] - 1.0, nums[-1]
                radii = nums[2:-1]
                r1 = np.array(radii[0::2], dtype=float)
                r2 = np.array(radii[1::2], dtype=float)

                if is_exclude:
                    # Mask out pixels inside an excluded ellipse (using its outermost radii)
                    a_ex, b_ex = max(float(r1[-1]), 1e-6), max(float(r2[-1]), 1e-6)
                    theta_ex = np.deg2rad(angle)
                    dx = (xx - xc) * np.cos(theta_ex) + (yy - yc) * np.sin(theta_ex)
                    dy = -(xx - xc) * np.sin(theta_ex) + (yy - yc) * np.cos(theta_ex)
                    mask_ell = ((dx / a_ex) ** 2 + (dy / b_ex) ** 2) <= 1.0
                    star_mask |= mask_ell
                else:
                    gal_ellipse = {
                        "x0": xc,
                        "y0": yc,
                        "r1": r1,
                        "r2": r2,
                        "angle_deg": angle,
                    }

    if gal_ellipse is None:
        raise ValueError("No valid 'ellipse(...)' found in DS9 regions.")

    return star_mask, sky_mask, gal_ellipse


# -------------------------------------------------------------------------
# 3. MANGA IFU AVAILABILITY CHECK (DR17 DAP MAPS)
# -------------------------------------------------------------------------
def url_exists(url, timeout=10):
    """Return True if an HTTP resource responds with status 200 (HEAD with GET fallback)."""
    for method in ("HEAD", "GET"):
        try:
            req = Request(
                url, method=method, headers={"User-Agent": "ASTR596-Pipeline/1.0"}
            )
            with urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except HTTPError as e:
            if e.code in (404, 410):
                return False
            if method == "HEAD":
                continue
            return False
        except (URLError, TimeoutError, OSError):
            return False
    return False


def check_manga_ifu(
    plate, ifu, ra, dec, ifu_url="", verify_remote=False, radius_arcsec=3.0
):
    """
    Resolve MaNGA IFU info from explicit plate/ifu or ifu_url first,
    with optional remote check or SQL fallback when metadata is omitted.
    """
    plate = str(plate).strip()
    ifu = str(ifu).strip()
    ifu_url = str(ifu_url).strip()

    if plate and ifu:
        plateifu = f"{plate}-{ifu}"
        maps_url = (
            f"https://data.sdss.org/sas/dr17/manga/spectro/analysis/v3_1_1/3.1.0/"
            f"HYB10-MILESHC-MASTARSSP/{plate}/{ifu}/manga-{plateifu}-MAPS-HYB10-MILESHC-MASTARSSP.fits.gz"
        )
        exists = url_exists(maps_url) if verify_remote else True
        return exists, plateifu, maps_url

    if ifu_url:
        return True, "", ifu_url

    # Optional fallback lookup only when neither plate/ifu nor ifu_url was given
    if verify_remote:
        try:
            import json
            from urllib.parse import urlencode

            rad_deg = radius_arcsec / 3600.0
            sql = (
                f"SELECT TOP 1 plate, ifudsgn "
                f"FROM dr17manga "
                f"WHERE ra BETWEEN {ra - rad_deg} AND {ra + rad_deg} "
                f"AND dec BETWEEN {dec - rad_deg} AND {dec + rad_deg}"
            )
            query_url = (
                "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch?"
                + urlencode({"cmd": sql, "format": "json"})
            )
            with urlopen(query_url, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                rows = (
                    payload[0].get("Rows", [])
                    if isinstance(payload, list) and payload
                    else []
                )
                if rows:
                    p_found = str(rows[0]["plate"]).strip()
                    i_found = str(rows[0]["ifudsgn"]).strip()
                    p_ifu = f"{p_found}-{i_found}"
                    m_url = (
                        f"https://data.sdss.org/sas/dr17/manga/spectro/analysis/v3_1_1/3.1.0/"
                        f"HYB10-MILESHC-MASTARSSP/{p_found}/{i_found}/manga-{p_ifu}-MAPS-HYB10-MILESHC-MASTARSSP.fits.gz"
                    )
                    return url_exists(m_url), p_ifu, m_url
        except Exception:
            pass

    return False, "", ""


# -------------------------------------------------------------------------
# 4. SINGLE-GALAXY PHOTOMETRY & FIGURE SAVER
# -------------------------------------------------------------------------
def process_single_galaxy(target, observer, fits_cache_dir, fig_out_dir):
    """Run full broadband ingestion, DS9 photometry, bulge+disk fit, IFU check, and plot."""
    name = target["name"]
    ra, dec = target["ra"], target["dec"]
    size = target["size"]
    layer = target["layer"]
    fallback_scale = target["pixscale"]

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    cache_path = Path(fits_cache_dir) / f"{safe_name}_{layer}_{size}_grz.fits"
    fig_path = Path(fig_out_dir) / f"{safe_name}_photometry.png"

    cutout_url = (
        f"https://www.legacysurvey.org/viewer/fits-cutout"
        f"?ra={ra}&dec={dec}&size={size}&layer={layer}&pixscale={fallback_scale}&bands=grz"
    )

    if cache_path.exists():
        hdul = fits.open(cache_path)
    else:
        hdul = fits.open(cutout_url)
        hdul.writeto(cache_path, overwrite=True)

    header = hdul[0].header
    data_cube = np.asarray(hdul[0].data, dtype=float)
    hdul.close()

    g_band, r_band, z_band = data_cube[0], data_cube[1], data_cube[2]
    pix_scale = abs(header["CD1_1"]) * 3600.0 if "CD1_1" in header else fallback_scale

    # Parse DS9 regions & standardize axes
    star_mask, sky_mask, gal = parse_ds9_regions(target["regions_text"], r_band.shape)
    if gal["r2"][-1] > gal["r1"][-1]:
        a_list, b_list = gal["r2"], gal["r1"]
        pa_rad = np.deg2rad(gal["angle_deg"] + 90.0)
    else:
        a_list, b_list = gal["r1"], gal["r2"]
        pa_rad = np.deg2rad(gal["angle_deg"])

    q_axis = float(np.clip(b_list[-1] / max(a_list[-1], 1e-6), 0.05, 1.0))

    # Sky background subtraction (use DS9 sky circles if present, else outer border ring)
    sky_pixels = sky_mask & (~star_mask)
    if np.count_nonzero(sky_pixels) < 20:
        yy, xx = np.indices(r_band.shape)
        border = (
            (xx < 15)
            | (xx >= r_band.shape[1] - 15)
            | (yy < 15)
            | (yy >= r_band.shape[0] - 15)
        )
        sky_pixels = border & (~star_mask)

    sky_g, sky_r, sky_z = [
        float(np.nanmedian(b[sky_pixels])) for b in (g_band, r_band, z_band)
    ]
    sig_g, sig_r, sig_z = [
        float(1.4826 * np.nanmedian(np.abs(b[sky_pixels] - s)))
        for b, s in zip((g_band, r_band, z_band), (sky_g, sky_r, sky_z))
    ]
    sig_g = max(sig_g, 1e-6)
    sig_r = max(sig_r, 1e-6)
    sig_z = max(sig_z, 1e-6)

    g_sub = g_band - sky_g
    r_sub = r_band - sky_r
    z_sub = z_band - sky_z

    # Cubed-flux nucleus centroiding within +/-15 px of DS9 center
    yy, xx = np.indices(r_sub.shape)
    core_box = (
        (np.abs(xx - gal["x0"]) <= 15) & (np.abs(yy - gal["y0"]) <= 15) & (~star_mask)
    )
    weights = np.maximum(r_sub * core_box, 0.0) ** 3
    if np.sum(weights) > 0:
        x0 = float(np.sum(xx * weights) / np.sum(weights))
        y0 = float(np.sum(yy * weights) / np.sum(weights))
    else:
        x0, y0 = float(gal["x0"]), float(gal["y0"])

    # Integrated g, r, z fluxes & (g - r) color inside outer galaxy aperture
    total_aper = EllipticalAperture((x0, y0), a=a_list[-1], b=b_list[-1], theta=pa_rad)
    phot_g = aperture_photometry(
        g_sub, total_aper, error=np.full_like(g_sub, sig_g), mask=star_mask
    )
    phot_r = aperture_photometry(
        r_sub, total_aper, error=np.full_like(r_sub, sig_r), mask=star_mask
    )
    phot_z = aperture_photometry(
        z_sub, total_aper, error=np.full_like(z_sub, sig_z), mask=star_mask
    )

    Fg, sig_Fg = float(phot_g["aperture_sum"][0]), float(phot_g["aperture_sum_err"][0])
    Fr, sig_Fr = float(phot_r["aperture_sum"][0]), float(phot_r["aperture_sum_err"][0])
    Fz, sig_Fz = float(phot_z["aperture_sum"][0]), float(phot_z["aperture_sum_err"][0])

    if Fg > 0 and Fr > 0:
        g_minus_r = float(-2.5 * np.log10(Fg / Fr))
        sig_g_minus_r = float(
            (2.5 / np.log(10.0)) * np.sqrt((sig_Fg / Fg) ** 2 + (sig_Fr / Fr) ** 2)
        )
    else:
        g_minus_r, sig_g_minus_r = np.nan, np.nan

    # 1D radial surface brightness profile in r-band across 30 concentric annuli
    a_edges = np.linspace(0.5, a_list[-1], 30)
    r_mid_arcsec = 0.5 * (a_edges[:-1] + a_edges[1:]) * pix_scale
    I_r, sig_I_r = [], []

    for a_in, a_out in zip(a_edges[:-1], a_edges[1:]):
        ann = EllipticalAnnulus(
            (x0, y0), a_in=a_in, a_out=a_out, b_out=a_out * q_axis, theta=pa_rad
        )
        res = aperture_photometry(
            r_sub, ann, error=np.full_like(r_sub, sig_r), mask=star_mask
        )
        unmasked_area = float(
            aperture_photometry((~star_mask).astype(float), ann)["aperture_sum"][0]
        )
        denom = max(unmasked_area, 1.0)
        I_r.append(float(res["aperture_sum"][0]) / denom)
        sig_I_r.append(float(res["aperture_sum_err"][0]) / denom)

    I_r = np.array(I_r)
    sig_I_r = np.array(sig_I_r)

    # Fit 1D Sersic Bulge + Exponential Disk in surface brightness space [mag / arcsec^2]
    valid = (I_r > 2.0 * sig_I_r) & np.isfinite(I_r)
    r_fit = r_mid_arcsec[valid]
    mu_obs = flux_to_mu(I_r[valid], pix_scale)
    mu_err = np.sqrt(
        ((2.5 / np.log(10.0)) * (sig_I_r[valid] / I_r[valid])) ** 2 + 0.03**2
    )

    outer = r_fit > (0.35 * r_fit[-1])
    if np.count_nonzero(outer) >= 2:
        slope, intercept = np.polyfit(r_fit[outer], np.log(I_r[valid][outer]), 1)
        Rd_init = float(np.clip(-1.0 / slope if slope < -1e-4 else 8.0, 2.5, 25.0))
        I0_init = float(np.clip(np.exp(intercept), 1e-3, max(np.max(I_r), 1e-2)))
    else:
        Rd_init, I0_init = 6.0, max(np.max(I_r) * 0.1, 1e-3)

    p0 = [max(I_r[valid][0] - I0_init, 0.01) * 0.3, 1.5, 1.5, I0_init, Rd_init]
    bounds = (
        [1e-4, 0.4, 0.5, 1e-4, 2.0],
        [50.0, max(15.0, 0.75 * r_fit[-1]), 8.0, 50.0, 40.0],
    )
    p0 = np.clip(p0, np.array(bounds[0]) + 1e-5, np.array(bounds[1]) - 1e-5)

    popt, pcov = curve_fit(
        lambda r, Ie, Re, n, I0, Rd: bulge_plus_disk_mu(
            r, Ie, Re, n, I0, Rd, pix_scale
        ),
        r_fit,
        mu_obs,
        sigma=mu_err,
        absolute_sigma=True,
        p0=p0,
        bounds=bounds,
        maxfev=25000,
    )

    # --- 1-Component Pure Sersic Check (prevents phantom disks on ellipticals) ---
    def single_sersic_mu(r, Ie, Re, n):
        return flux_to_mu(sersic_bulge(r, Ie, Re, n), pix_scale)

    p0_1 = [float(np.median(I_r[valid])), float(0.4 * r_fit[-1]), 3.5]
    bounds_1 = ([1e-4, 0.4, 0.5], [50.0, max(60.0, 1.5 * r_fit[-1]), 8.0])
    p0_1 = np.clip(p0_1, np.array(bounds_1[0]) + 1e-5, np.array(bounds_1[1]) - 1e-5)

    popt_1, pcov_1 = curve_fit(
        single_sersic_mu,
        r_fit,
        mu_obs,
        sigma=mu_err,
        absolute_sigma=True,
        p0=p0_1,
        bounds=bounds_1,
        maxfev=25000,
    )

    chi2_2 = float(
        np.sum(((mu_obs - bulge_plus_disk_mu(r_fit, *popt, pix_scale)) / mu_err) ** 2)
    )
    chi2_1 = float(np.sum(((mu_obs - single_sersic_mu(r_fit, *popt_1)) / mu_err) ** 2))
    n_pts = len(r_fit)
    bic_2 = chi2_2 + 5.0 * np.log(n_pts)
    bic_1 = chi2_1 + 3.0 * np.log(n_pts)
    delta_bic = bic_1 - bic_2

    print(delta_bic, popt_1, popt)

    # Also record the raw 2-component D/T in case you want to inspect both in the CSV
    _, _, raw_dt_2comp = compute_dt_from_params(*popt, q_axis, pix_scale)

    if (popt_1[2] >= 2.5) and (delta_bic < 100.0):
        Ie_fit, Re_fit, n_fit = popt_1
        I0_fit, Rd_fit = 0.0, np.nan
        bn_1 = 1.9992 * n_fit - 0.3271
        F_bulge = float(
            2.0
            * np.pi
            * n_fit
            * q_axis
            * Ie_fit
            * ((Re_fit / pix_scale) ** 2)
            * (np.exp(bn_1) / (bn_1 ** (2.0 * n_fit)))
            * gamma(2.0 * n_fit)
        )
        F_disk = 0.0
        D_to_T = 0.0
        sig_D_to_T = 0.0
        fit_model = "single_sersic"
    else:
        Ie_fit, Re_fit, n_fit, I0_fit, Rd_fit = popt
        F_bulge, F_disk, D_to_T = compute_dt_from_params(*popt, q_axis, pix_scale)
        perr = np.sqrt(np.maximum(np.diag(pcov), 1e-10))
        rng = np.random.default_rng(42)
        samples = rng.normal(loc=popt, scale=perr, size=(1000, 5))
        samples = np.clip(samples, bounds[0], bounds[1])
        _, _, dt_samples = compute_dt_from_params(
            samples[:, 0],
            samples[:, 1],
            samples[:, 2],
            samples[:, 3],
            samples[:, 4],
            q_axis,
            pix_scale,
        )
        sig_D_to_T = float(np.nanstd(dt_samples))
        fit_model = "bulge_plus_disk"

    # Save diagnostic 2-panel figure for the paper
    fig, (ax_img, ax_prof) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    norm = ImageNormalize(
        r_sub, interval=PercentileInterval(99.5), stretch=AsinhStretch(a=0.05)
    )
    ax_img.imshow(r_sub, origin="lower", cmap="inferno", norm=norm)
    total_aper.plot(ax=ax_img, color="lime", lw=2.0, label="Outer Galaxy Aperture")
    ax_img.plot(x0, y0, "c+", ms=10, mew=2, label="Nucleus Center")
    if np.any(star_mask):
        ax_img.contour(
            star_mask.astype(float), levels=[0.5], colors="cyan", linewidths=1.6
        )
    ax_img.set_xlim(0, r_sub.shape[1] - 1)
    ax_img.set_ylim(0, r_sub.shape[0] - 1)
    ax_img.set_xlabel("X [pixels]")
    ax_img.set_ylabel("Y [pixels]")
    ax_img.set_title(f"{name} — Aperture & Masks", fontweight="bold")
    ax_img.legend(loc="upper right", fontsize=8.5)

    r_fine = np.linspace(r_fit[0], r_fit[-1], 200)
    ax_prof.errorbar(
        r_fit,
        mu_obs,
        yerr=mu_err,
        fmt="ko",
        ms=4.2,
        capsize=2,
        label=r"Observed ($r$-band)",
    )
    if fit_model == "single_sersic":
        ax_prof.plot(
            r_fine,
            flux_to_mu(sersic_bulge(r_fine, Ie_fit, Re_fit, n_fit), pix_scale),
            color="darkorange",
            lw=2.1,
            label=rf"Single Sérsic ($n={n_fit:.2f}$, $R_e={Re_fit:.1f}^{{\prime\prime}}$, $D/T=0.00$)",
        )
    else:
        ax_prof.plot(
            r_fine,
            flux_to_mu(sersic_bulge(r_fine, Ie_fit, Re_fit, n_fit), pix_scale),
            "r--",
            lw=1.7,
            label=rf"Sérsic Bulge ($n={n_fit:.2f}$, $R_e={Re_fit:.1f}^{{\prime\prime}}$)",
        )
        ax_prof.plot(
            r_fine,
            flux_to_mu(exp_disk(r_fine, I0_fit, Rd_fit), pix_scale),
            "b:",
            lw=2.0,
            label=rf"Exponential Disk ($R_d={Rd_fit:.1f}^{{\prime\prime}}$)",
        )
        ax_prof.plot(
            r_fine,
            bulge_plus_disk_mu(r_fine, *popt, pix_scale),
            color="darkorange",
            lw=2.1,
            label=rf"Total ($D/T = {D_to_T:.2f} \pm {sig_D_to_T:.2f}$)",
        )
    ax_prof.invert_yaxis()
    ax_prof.set_ylim(np.nanmax(mu_obs) + 0.9, np.nanmin(mu_obs) - 0.7)
    ax_prof.set_xlabel(r"Semi-Major Axis Radius $R$ [arcsec]")
    ax_prof.set_ylabel(r"Surface Brightness $\mu_r$ [$\mathrm{mag\ arcsec^{-2}}$]")
    ax_prof.set_title(
        rf"{name} — 1D Decomposition ($(g-r) = {g_minus_r:.2f} \pm {sig_g_minus_r:.3f}$)",
        fontweight="bold",
    )
    ax_prof.legend(frameon=True, fontsize=8.5)
    ax_prof.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Check MaNGA IFU availability
    ifu_exists, plateifu, maps_url = check_manga_ifu(
        target["plate"], target["ifu"], ra, dec, ifu_url=target.get("ifu_url", "")
    )

    return {
        "galaxy_name": name,
        "observer": observer,
        "ra_deg": ra,
        "dec_deg": dec,
        "pixscale_arcsec": round(pix_scale, 4),
        "x0_pix": round(x0, 2),
        "y0_pix": round(y0, 2),
        "a_max_pix": round(float(a_list[-1]), 2),
        "b_max_pix": round(float(b_list[-1]), 2),
        "axis_ratio_q": round(q_axis, 4),
        "pa_deg_photutils": round(float(np.rad2deg(pa_rad) % 360.0), 2),
        "sky_g_nmgy": sky_g,
        "sky_r_nmgy": sky_r,
        "sky_z_nmgy": sky_z,
        "flux_g_nmgy": Fg,
        "flux_g_err_nmgy": sig_Fg,
        "flux_r_nmgy": Fr,
        "flux_r_err_nmgy": sig_Fr,
        "flux_z_nmgy": Fz,
        "flux_z_err_nmgy": sig_Fz,
        "g_minus_r_mag": round(g_minus_r, 4) if np.isfinite(g_minus_r) else np.nan,
        "g_minus_r_err_mag": (
            round(sig_g_minus_r, 4) if np.isfinite(sig_g_minus_r) else np.nan
        ),
        "fit_model": fit_model,
        "bulge_Ie_nmgy_pix2": Ie_fit,
        "bulge_Re_arcsec": round(float(Re_fit), 3),
        "bulge_sersic_n": round(float(n_fit), 3),
        "bulge_flux_nmgy": round(float(F_bulge), 3),
        "disk_I0_nmgy_pix2": I0_fit,
        "disk_Rd_arcsec": round(float(Rd_fit), 3),
        "disk_flux_nmgy": round(float(F_disk), 3),
        "d_to_t": round(float(D_to_T), 4),
        "d_to_t_err": round(sig_D_to_T, 4),
        "ifu_available": bool(ifu_exists),
        "ifu_plateifu": plateifu,
        "ifu_maps_url": maps_url,
        "fits_cache_file": str(cache_path),
        "figure_file": str(fig_path),
    }


# -------------------------------------------------------------------------
# 5. BATCH RUNNER & CSV EXPORT
# -------------------------------------------------------------------------
def run_pipeline(targets_txt_path, observer="Joseph", out_dir="outputs"):
    """Process all galaxies in targets_txt_path and write standardized CSV."""
    out_path = Path(out_dir)
    fits_dir = out_path / "fits_cache"
    figs_dir = out_path / "figures"
    fits_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    targets = load_targets_file(targets_txt_path)
    records = []

    for idx, t in enumerate(targets, start=1):
        print(f"[{idx}/{len(targets)}] Processing {t['name']}...")
        try:
            row = process_single_galaxy(t, observer, fits_dir, figs_dir)
            row["status"] = "ok"
            row["error_msg"] = ""
        except Exception as exc:
            print(f"  -> Failed on {t['name']}: {exc}")
            row = {
                "galaxy_name": t["name"],
                "observer": observer,
                "ra_deg": t["ra"],
                "dec_deg": t["dec"],
                "ifu_available": False,
                "status": "error",
                "error_msg": str(exc),
            }
        records.append(row)

    df = pd.DataFrame(records)
    csv_path = out_path / f"photometry_{observer.lower()}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {len(df)} rows to {csv_path}")
    return df


if __name__ == "__main__":
    df_joseph = run_pipeline("targets_ds9.txt", observer="Joseph", out_dir="outputs")
