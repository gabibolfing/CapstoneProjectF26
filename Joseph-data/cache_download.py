import re
from pathlib import Path

from astropy.io import fits
from data_analysis import load_targets_file


def predownload_cutouts(
    targets_txt_path="targets_ds9.txt", cache_dir="outputs/fits_cache"
):
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    targets = load_targets_file(targets_txt_path)
    print(f"Checking {len(targets)} targets in {targets_txt_path} -> {cache_path}/")

    for i, t in enumerate(targets, start=1):
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", t["name"]).strip("_")
        out_file = cache_path / f"{safe_name}_{t['layer']}_{t['size']}_grz.fits"

        if out_file.exists():
            print(f"[{i}/{len(targets)}] Cached: {out_file.name}")
            continue

        url = (
            f"https://www.legacysurvey.org/viewer/fits-cutout"
            f"?ra={t['ra']}&dec={t['dec']}&size={t['size']}"
            f"&layer={t['layer']}&pixscale={t['pixscale']}&bands=grz"
        )
        try:
            with fits.open(url) as hdul:
                hdul.writeto(out_file, overwrite=True)
            print(f"[{i}/{len(targets)}] Downloaded: {out_file.name}")
        except Exception as e:
            print(f"[{i}/{len(targets)}] FAILED {t['name']}: {e}")


# Run once before opening DS9:
predownload_cutouts("targets_ds9.txt", cache_dir="outputs/fits_cache")
