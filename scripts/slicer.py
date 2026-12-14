#!/usr/bin/env python3
"""
FAA Chart Newslicer - CLI tool for processing sectional charts
Pipeline: download -> warp/cut -> mosaic VRT -> GeoTIFF (one per date).
"""

import math
import os
import sys
import re
import csv
import hashlib
import json
import argparse
import zipfile
import shutil
try:
    import requests
except ImportError:
    requests = None
import time
import platform
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from collections import defaultdict
import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from osgeo import gdal, ogr, osr
    gdal.UseExceptions()
except ImportError:
    print("ERROR: GDAL is required but not installed.")
    print("Install with: pip install gdal --break-system-packages")
    sys.exit(1)

import multiprocessing
cpu_count = multiprocessing.cpu_count()
IS_APPLE_SILICON = (sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"})

# Warp outputs whose EPSG:3857 width reaches ~full-world are pathological (bad georef).
WORLD_WIDTH_M = 35_000_000.0

# Intermediate warp outputs (cutline warps for the mosaic, full-sheet chart warps,
# GCP warps) are transient and only re-read by GDAL / geotiff2pmtiles, so they are
# written UNCOMPRESSED: the mosaic GeoTIFF is the one compressed output. Put
# --temp-dir on a local scratch disk - a lanczos sectional warp is ~0.75 GB raw
# (~3x its DEFLATE size), which is cheap locally and slow over the SMB share.
# Uncompressed temps also retire the 2026-07 DEFLATE corrupt-on-write failures.
INTERMEDIATE_CREATION_OPTS = ['TILED=YES', 'BIGTIFF=YES']


# ---------------------------------------------------------------------------
# Row data comes from the v2 dole schema (see dole_v2.py): per row, explicit
# GCPs (gcp1..gcp4 px/py/lat/lon), a cutline (shapefile ref or inline WKT),
# and LCC projection parameters (lcc_lat1/lat2/lat0/lon0).
# ---------------------------------------------------------------------------

import dole_v2
from install_geotiff2pmtiles import DEFAULT_BINARY, ensure_geotiff2pmtiles


def _get_memory_snapshot_mb(
    default_available_mb: int = 4096,
    default_total_mb: int = 8192
) -> Dict[str, int]:
    """Return a best-effort memory snapshot in MB."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        available_mb = int(vm.available // (1024 * 1024))
        total_mb = int(vm.total // (1024 * 1024))
        return {
            "available_mb": max(1, available_mb),
            "total_mb": max(max(1, available_mb), total_mb),
        }
    except Exception:
        fallback_total = max(default_total_mb, default_available_mb)
        return {
            "available_mb": max(1, default_available_mb),
            "total_mb": max(1, fallback_total),
        }


def _recommended_free_ram_floor_mb(total_ram_mb: int) -> int:
    """RAM headroom to preserve for OS + transient process spikes."""
    total_ram_mb = max(1024, int(total_ram_mb or 0))
    return max(768, min(2048, total_ram_mb // 10))


def _get_available_ram_mb(default_mb: int = 4096) -> int:
    """Return currently available RAM in MB, or a conservative fallback."""
    return _get_memory_snapshot_mb(default_available_mb=default_mb)["available_mb"]


# Set minimal GDAL global defaults (defer thread decisions to phase-specific config)
available_ram_mb = _get_available_ram_mb(default_mb=4096)
cache_size_mb = max(512, min(8192, available_ram_mb * 3 // 4))  # 75% of RAM, max 8GB

# Only set cache at global level - thread settings will be phase-specific
gdal.SetConfigOption('GDAL_CACHEMAX', str(cache_size_mb))
gdal.SetConfigOption('COMPRESS_OVERVIEW', 'DEFLATE')
gdal.SetConfigOption('GDAL_TIFF_INTERNAL_MASK', 'YES')


def _configure_gdal_for_phase(phase: str, workers: int = 1, available_ram_mb: int = None):
    """
    Configure GDAL settings for specific processing phases.

    Args:
        phase: One of 'warp', 'geotiff'
        workers: Number of parallel workers
        available_ram_mb: Available RAM in MB (auto-detect if None)
    """
    if available_ram_mb is None:
        available_ram_mb = _get_available_ram_mb(default_mb=4096)

    if phase == 'warp':
        # Warp phase: single-threaded per worker to prevent oversubscription
        gdal.SetConfigOption('GDAL_NUM_THREADS', '1')
        cache_per_worker = max(256, available_ram_mb // max(1, workers))
        # SetCacheMax takes effect at runtime; the GDAL_CACHEMAX config option is
        # only read once when the block cache is first initialized, so mid-run
        # SetConfigOption('GDAL_CACHEMAX', ...) calls were being silently ignored.
        gdal.SetCacheMax(cache_per_worker * 1024 * 1024)

    elif phase == 'geotiff':
        # GeoTIFF phase: single-process translate with full CPU
        gdal.SetConfigOption('GDAL_NUM_THREADS', 'ALL_CPUS')
        cache_mb = max(512, min(8192, available_ram_mb * 3 // 4))
        gdal.SetCacheMax(cache_mb * 1024 * 1024)


class ChartSlicer:
    """Process FAA charts and create COGs."""

    def __init__(self, source_dir: Path, output_dir: Path, csv_file: Path, shape_dir: Path,
                 preview_mode: bool = False, download_delay: float = 8.0, temp_dir: Path = None):
        self.source_dir = source_dir
        self.output_dir = output_dir
        self.csv_file = csv_file
        self.shape_dir = shape_dir
        self.temp_dir = temp_dir if temp_dir else Path("/Volumes/projects/.temp")
        self.dole_data = defaultdict(list)
        self.srs_cache = {}  # Cache for shapefile SRS lookups
        self.preview_mode = preview_mode  # If True, only report what would be downloaded
        self.download_delay = download_delay  # Seconds to wait between downloads (to avoid rate limiting)
        self.last_download_time = 0  # Track last download time for throttling
        self._date_cache: Dict[str, Optional[datetime.date]] = {}
        self.date_key_map: Dict[str, Tuple[str, str]] = {}
        # GeoTIFF output settings (final pipeline stage: mosaic VRT -> GeoTIFF).
        # LZW/DEFLATE only - geotiff2pmtiles' TIFF reader cannot decode ZSTD.
        self.geotiff_compress = 'LZW'
        self.num_threads = 'ALL_CPUS'
        self.clip_projwin: Optional[Tuple[float, float, float, float]] = None
        # GeoTIFF progress/ETA tracking (populated in process_all_dates)
        self.geotiff_total_planned = 0
        self.geotiff_completed = 0
        self.geotiff_times: List[float] = []
        self.parallel_warp = 0
        # One resampling kernel for every warp (per-chart, GCP, mosaic). Lanczos:
        # nearest leaves stair-stepped text/runways at z12 (2026-09-29 DFW test:
        # SSIMULACRA2 42 nearest vs 85 lanczos) and compresses worse.
        self.resample_alg = gdal.GRA_Lanczos
        # In threaded warp mode we already parallelize by job; avoid extra internal threads on Apple Silicon.
        self.warp_multithread = not IS_APPLE_SILICON
        self.abbreviations = {
            "hawaiian_is": "hawaiian_islands",
            "dallas_ft_worth": "dallas_ft_worth",
            "mariana_islands_inset": "mariana_islands",
        }
        # Use default PROJ transformer selection to avoid strict-op failures on Alaska/dateline charts.
        self.transformer_options = None

        # File index caches for O(1) lookups
        self.files_by_name: Dict[str, Path] = {}  # Direct TIFs and ZIPs
        self.tifs_by_dir: Dict[str, List[Path]] = {}  # Extracted folder -> TIF list
        self.shapefile_index: Dict[str, Path] = {}  # Normalized location -> shapefile path

        # Per-chart full-sheet PMTiles emission (worklist: durable chart URIs,
        # R2 key sectionals/chart/<slug>/<date>[-half]). Off unless
        # chart_pmtiles_dir is set (--chart-pmtiles).
        self.chart_pmtiles_dir: Optional[Path] = None
        self.chart_temp_dir: Optional[Path] = None
        self.chart_manifest_path: Optional[Path] = None
        self.keep_chart_temp = False
        self.charts_only = False
        self.geotiff2pmtiles_bin = DEFAULT_BINARY.resolve()
        self._chart_manifest_lock = threading.Lock()
        self._chart_manifest_index: Optional[Dict[str, str]] = None  # key -> source filename
        # (date_key, location, uri_name, file) for every group refused because
        # two source files resolved to one chart key; reported at the end.
        self.chart_collisions: List[Tuple[str, str, str, str]] = []
        # Rows whose corner GCPs fail dole_v2.gcp_fit_problems at 'error' are
        # refused at load (an alternate row can still win the group) unless
        # --allow-gcp-misfit; (filename, location, date, reasons) for the report.
        self.allow_gcp_misfit = False
        self.gcp_refused: List[Tuple[str, str, str, List[str]]] = []

    def log(self, msg: str):
        """Print log message with timestamp."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {msg}")

    def normalize_name(self, name: str) -> str:
        """Normalize chart name consistently."""
        norm = name.strip().lower().replace(' ', '_').replace('-', '_').replace('.', '_').replace(',', '')
        while '__' in norm:
            norm = norm.replace('__', '_')
        return self.abbreviations.get(norm, norm)

    def sanitize_filename(self, name: str) -> str:
        """Remove spaces and special characters from filename."""
        name = name.replace(' ', '_')
        name = name.replace('-', '_')
        name = name.replace('.', '_')
        name = name.replace('(', '')
        name = name.replace(')', '')
        name = name.replace(',', '')
        while '__' in name:
            name = name.replace('__', '_')
        return name.lower()

    def _row_shapefile(self, row: Dict[str, str]) -> Optional[Path]:
        """Row's cutline shapefile (sectional or extents), for non-GCP warps."""
        cutline = dole_v2.row_cutline(row, self.shape_dir)
        if cutline and cutline["kind"] == "shapefile" and cutline["path"].exists():
            return cutline["path"]
        return None

    def _build_gcp_warp_context(self, row: Dict[str, str]) -> Optional[Dict[str, object]]:
        """
        Build per-row GCP warp inputs from the v2 columns:
        - pixel corners gcp1..gcp4 (TL, TR, BR, BL)
        - projected GCP coordinates in the row's LCC CRS
        - cutline (extents/inline-WKT geometry or shapefile path), or the
          "none" kind (dole_v2.CUTLINE_NONE): the sheet warps whole, unmasked,
          into the mosaic. A BLANK cutline is undecided and yields no context.
        """
        pixels = dole_v2.row_gcp_pixels(row)
        gcp_geo = dole_v2.row_gcp_lonlat(row)
        crs_str = dole_v2.row_lcc_crs(row)
        cutline = dole_v2.row_cutline(row, self.shape_dir)
        if not (pixels and gcp_geo and crs_str and cutline):
            return None
        if cutline["kind"] == "shapefile" and not cutline["path"].exists():
            self.log(f"    ✗ Cutline shapefile missing: {cutline['path']}")
            return None

        src_srs = osr.SpatialReference()
        dst_srs = osr.SpatialReference()
        try:
            if src_srs.ImportFromEPSG(4269) != 0:
                return None
            if dst_srs.SetFromUserInput(crs_str) != 0:
                return None
        except RuntimeError as e:
            # Malformed CRS raises rather than returning non-zero when GDAL
            # exceptions are enabled. Skip GCP warp; fall back to shapefile.
            self.log(f"    invalid CRS, falling back to shapefile warp: {crs_str!r} ({e})")
            return None
        if hasattr(src_srs, "SetAxisMappingStrategy") and hasattr(osr, "OAMS_TRADITIONAL_GIS_ORDER"):
            src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

        transformer = osr.CoordinateTransformation(src_srs, dst_srs)
        projected = []
        for lon, lat in gcp_geo:
            x, y, _z = transformer.TransformPoint(float(lon), float(lat))
            projected.append((x, y))

        return {
            "pixels": pixels,
            "projected": projected,
            "cutline": cutline,
            "source_crs": crs_str,
        }

    def _gcp_cutline_split_bounds_3857(self, cutline_ds: str, cutline_srs: str):
        """
        For a GCP-warp cutline that straddles the antimeridian, return two
        EPSG:3857 output windows (east-of-dateline, west-of-dateline), else
        None. Mirrors _antimeridian_split_bounds_3857 but is driven by the
        cutline geometry (the GCP VRT has no geotransform to derive from).
        """
        try:
            from osgeo import ogr
            ds = ogr.Open(str(cutline_ds))
            if ds is None:
                return None
            layer = ds.GetLayer(0)
            feature = layer.GetNextFeature()
            if feature is None:
                return None
            geom = feature.GetGeometryRef()
            src = osr.SpatialReference()
            if src.SetFromUserInput(cutline_srs if cutline_srs else "EPSG:4269") != 0:
                return None
            wgs = osr.SpatialReference()
            wgs.ImportFromEPSG(4326)
            for sr in (src, wgs):
                if hasattr(sr, "SetAxisMappingStrategy"):
                    sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            tr = osr.CoordinateTransformation(src, wgs)
            ring = geom.GetGeometryRef(0)
            pts = [tr.TransformPoint(ring.GetX(i), ring.GetY(i))[:2]
                   for i in range(ring.GetPointCount())]
            lons = [p[0] for p in pts]
            lats = [p[1] for p in pts]
            if max(lons) - min(lons) <= 180.0:
                return None  # no straddle - normal single warp

            world = 20037508.342789244
            def merc_x(lon):
                return lon / 180.0 * world
            def merc_y(lat):
                lat = max(min(lat, 85.0511), -85.0511)
                return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * world / math.pi
            y0, y1 = merc_y(min(lats)), merc_y(max(lats))
            east_lons = [l for l in lons if l < 0]   # just east of the dateline
            west_lons = [l for l in lons if l >= 0]  # just west of the dateline
            bounds = []
            if west_lons:
                bounds.append((merc_x(min(west_lons)), y0, world, y1))
            if east_lons:
                bounds.append((-world, y0, merc_x(max(east_lons)), y1))
            return bounds if len(bounds) == 2 else None
        except Exception:
            return None

    def _gcp_cutline_mismatch(self, context: Dict[str, object]) -> Optional[str]:
        """
        Reason string when a row's cutline cannot overlap its GCP footprint
        (bounding boxes disjoint in the row's LCC space), else None. Guard
        only - any error while checking returns None so a warp is never
        blocked by the check itself. A "none" cutline has no ring to check.
        """
        try:
            cutline = context["cutline"]
            ring = dole_v2.cutline_ring(cutline)
            if not ring:
                return None
            if cutline["kind"] == "shapefile":
                cutline_srs = self.get_shapefile_srs(cutline["path"])
            else:
                cutline_srs = dole_v2.CUTLINE_SRS
            src = osr.SpatialReference()
            dst = osr.SpatialReference()
            if src.SetFromUserInput(cutline_srs) != 0:
                return None
            if dst.SetFromUserInput(str(context["source_crs"])) != 0:
                return None
            if hasattr(src, "SetAxisMappingStrategy") and hasattr(osr, "OAMS_TRADITIONAL_GIS_ORDER"):
                src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            transformer = osr.CoordinateTransformation(src, dst)
            cut = [transformer.TransformPoint(float(x), float(y))[:2] for x, y in ring]
            gxs = [p[0] for p in context["projected"]]
            gys = [p[1] for p in context["projected"]]
            cxs = [p[0] for p in cut]
            cys = [p[1] for p in cut]
            if (min(cxs) > max(gxs) or max(cxs) < min(gxs)
                    or min(cys) > max(gys) or max(cys) < min(gys)):
                return ("cutline does not intersect the GCP footprint "
                        f"(cutline x {min(cxs):.0f}..{max(cxs):.0f} y {min(cys):.0f}..{max(cys):.0f} vs "
                        f"GCPs x {min(gxs):.0f}..{max(gxs):.0f} y {min(gys):.0f}..{max(gys):.0f})")
        except Exception:
            return None
        return None

    def _date_from_str(self, date_str: str) -> Optional[datetime.date]:
        """Parse YYYY-MM-DD date strings with caching."""
        if date_str in self._date_cache:
            return self._date_cache[date_str]
        try:
            parsed = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            parsed = None
        self._date_cache[date_str] = parsed
        return parsed

    def _date_range_key(self, start_date: Optional[str], end_date: Optional[str]) -> Optional[str]:
        """Build a stable date key that includes both start and end dates."""
        if not start_date:
            return None
        if not end_date or end_date == start_date:
            return start_date
        return f"{start_date}_to_{end_date}"

    def _date_key_sort_key(self, date_key: str) -> datetime.date:
        """Sort by start date for range keys."""
        start_date = self.date_key_map.get(date_key, (date_key, None))[0]
        parsed = self._date_from_str(start_date)
        return parsed if parsed else datetime.date.min

    def load_dole_data(self):
        """Load v2 CSV data into date-keyed groups."""
        self.log(f"Loading CSV: {self.csv_file.name}...")
        self.dole_data = defaultdict(list)
        self.date_key_map = {}
        total_rows = 0
        accepted_rows = 0
        skipped_missing_filename = 0
        undated_rows = 0
        gcp_warned = 0
        self.gcp_refused = []

        for row_idx, row in enumerate(dole_v2.load_rows(self.csv_file), start=1):
            total_rows += 1

            filename = (row.get('filename') or '').strip()
            if not filename:
                skipped_missing_filename += 1
                continue

            # Corner-GCP plausibility (the Boston 1953-70 class of error: a
            # wrong corner squeezes the whole sheet, and nothing downstream
            # notices). Same check as `dole_v2.py check-gcps`.
            gcp_level, gcp_reasons = dole_v2.gcp_fit_problems(row)
            if gcp_level == 'error' and not self.allow_gcp_misfit:
                self.log(f"  ✗ refusing {filename} ({row.get('location', '')} {row.get('date', '')}): "
                         f"corner GCPs fail the fit check - {'; '.join(gcp_reasons)}")
                self.gcp_refused.append((filename, row.get('location', ''), row.get('date', ''), gcp_reasons))
                continue
            if gcp_level != 'ok':
                gcp_warned += 1
                kept = " (kept: --allow-gcp-misfit)" if gcp_level == 'error' else ""
                self.log(f"  ⚠ GCP fit {filename}{kept}: {'; '.join(gcp_reasons)}")

            link = row.get('download_link', '')
            timestamp = None
            if 'web.archive.org/web/' in link:
                match = re.search(r'/web/(\d{14})/', link)
                if match:
                    timestamp = match.group(1)
            row['wayback_ts'] = timestamp

            start_date_raw = str(row.get('date') or '').strip()
            end_date_raw = str(row.get('end_date') or start_date_raw).strip()

            parsed_start = self._date_from_str(start_date_raw) if start_date_raw else None
            parsed_end = self._date_from_str(end_date_raw) if end_date_raw else parsed_start

            start_date = parsed_start.isoformat() if parsed_start else start_date_raw
            end_date = parsed_end.isoformat() if parsed_end else (end_date_raw or start_date)

            if start_date:
                date_key = self._date_range_key(start_date, end_date)
                if not date_key:
                    continue
            else:
                undated_rows += 1
                date_key = f"undated_{Path(filename).stem or f'row{row_idx}'}"

            # Duplicate rows for the same date|location are warp alternatives;
            # rows with complete pixel GCPs are tried first. Half-sheet rows
            # (…North/…South, …EAST/…WEST scans) are components of one chart,
            # not alternates: a trailing cardinal token in the filename stem —
            # or the catalog's explicit `half` column for scans whose names
            # carry no side (WASP _01/_02 recto/verso numbering) — splits the
            # group so both halves warp and mosaic together.
            norm_loc = self.normalize_name(row.get('location', ''))
            half_tok = dole_v2.row_half(row)
            if not half_tok:
                m = re.search(r'[\s_-](north|south|east|west)$',
                              Path(filename).stem, re.I)
                half_tok = m.group(1).lower() if m else ""
            half_suffix = f"|{half_tok}" if half_tok else ""
            if parsed_start and norm_loc:
                row['candidate_group'] = f"{start_date}|{norm_loc}{half_suffix}"
            else:
                token = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(filename).stem.strip().lower())
                token = re.sub(r"_+", "_", token).strip("_") or f"row{row_idx + 1}"
                row['candidate_group'] = f"undated|{token}"
            row['candidate_rank'] = "1" if dole_v2.row_gcp_pixels(row) else "2"

            row['start_date'] = start_date
            row['end_date'] = end_date if start_date else ""
            row['date_key'] = date_key
            self.dole_data[date_key].append(row)
            if date_key not in self.date_key_map:
                self.date_key_map[date_key] = (start_date, end_date)
            accepted_rows += 1

        self.log(f"Loaded {len(self.dole_data)} date ranges.")
        self.log(
            f"Accepted {accepted_rows}/{total_rows} rows "
            f"(undated={undated_rows}, missing filename skipped={skipped_missing_filename}, "
            f"GCP fit refused={len(self.gcp_refused)}, GCP fit warnings={gcp_warned})."
        )

    def _build_source_index(self):
        """
        Build file index for O(1) lookups instead of repeated os.walk calls.

        Creates:
        - files_by_name: Dict[str, Path] for direct TIFs and ZIPs
        - tifs_by_dir: Dict[str, List[Path]] keyed by extracted folder (ZIP stem)
        """
        self.log("Building source file index...")

        # Walk source_dir once and cache all files
        for root, dirs, files in os.walk(self.source_dir):
            root_path = Path(root)

            for filename in files:
                file_path = root_path / filename

                # Cache direct TIF, ZIP, PDF and JPG files by name (PDFs so a local
                # .pdf can be rasterized instead of re-downloading its .tif row;
                # JPGs for the simviation/archive-2004 chart rows)
                if filename.endswith(('.tif', '.zip', '.pdf', '.jpg')):
                    self.files_by_name[filename] = file_path

                # For TIFs inside extracted directories, also index by parent directory name
                if filename.endswith('.tif'):
                    parent_dir = root_path.name
                    # Only index if parent is not source_dir itself
                    if root_path != self.source_dir:
                        if parent_dir not in self.tifs_by_dir:
                            self.tifs_by_dir[parent_dir] = []
                        self.tifs_by_dir[parent_dir].append(file_path)

        self.log(f"  Indexed {len(self.files_by_name)} files and {len(self.tifs_by_dir)} directories")

    def _build_shapefile_index(self):
        """
        Build shapefile index for O(1) lookups instead of repeated globbing.

        Creates shapefile_index: Dict[str, Path] keyed by normalized location name.
        """
        self.log("Building shapefile index...")

        sectional_dir = self.shape_dir / "sectional"
        if not sectional_dir.exists():
            self.log(f"  WARNING: Sectional shapefile directory not found at {sectional_dir}")
            return

        # One controlled glob to find all shapefiles
        candidates = list(sectional_dir.glob("**/*.shp"))

        for shp in candidates:
            # Normalize the shapefile name once; used by _pick_shapefile_for_source
            # to upgrade to directional (_east/_west/...) variants per source file.
            shp_norm = self.normalize_name(shp.stem)
            self.shapefile_index[shp_norm] = shp

        self.log(f"  Indexed {len(self.shapefile_index)} shapefiles")

    def download_file(self, url: str, target_path: Path, timeout: int = 300, max_retries: int = 3) -> bool:
        """
        Download a file from URL to target path with throttling and retry logic.

        Implements:
        - Throttling to avoid rate limits (configurable download_delay)
        - Exponential backoff retry logic on failure
        - Progress reporting

        Returns: True if successful, False otherwise
        """
        if requests is None:
            self.log("ERROR: requests is required for downloading files. Install with: pip install requests")
            return False

        # Throttle downloads to avoid rate limiting
        elapsed = time.time() - self.last_download_time
        if elapsed < self.download_delay:
            wait_time = self.download_delay - elapsed
            self.log(f"    Waiting {wait_time:.1f}s to avoid rate limiting...")
            time.sleep(wait_time)

        retry_count = 0
        backoff_delay = 5  # Start with 5 second backoff

        while retry_count < max_retries:
            try:
                self.log(f"    Downloading: {url}")
                response = requests.get(url, timeout=timeout, stream=True)
                response.raise_for_status()

                # Get total file size
                total_size = int(response.headers.get('content-length', 0))

                # Download with progress
                downloaded = 0
                last_logged_percent = -10  # Track last logged percentage
                with open(target_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=1024*1024):  # 1MB chunks
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                current_percent = int((downloaded / total_size) * 100)
                                if current_percent >= last_logged_percent + 10:
                                    self.log(f"      Progress: {current_percent}%")
                                    last_logged_percent = current_percent

                file_size_mb = target_path.stat().st_size / (1024 * 1024)
                self.log(f"    ✓ Downloaded: {target_path.name} ({file_size_mb:.1f} MB)")

                # Update last download time for throttling
                self.last_download_time = time.time()

                # Some links deliver a ZIP saved under the row's .pdf/.tif name
                # (simviation realvfrcharts_alaska_pt*.zip); swap in the real member.
                if target_path.suffix.lower() != '.zip' and self._is_zip_payload(target_path):
                    if not self._extract_row_file_from_zip_payload(target_path):
                        return False

                # Some Wayback "TIF" links actually serve GeoPDFs; rasterize to a real
                # GeoTIFF before indexing so warping sees consistent TIFF sources.
                if target_path.suffix.lower() == '.tif' and self._is_pdf_payload(target_path):
                    if not self._convert_pdf_payload_to_tif(target_path):
                        return False

                # 16-bit LOC scans get rescaled to 8-bit on arrival so future
                # mosaics stay Byte like the rest of the archive.
                if target_path.suffix.lower() == '.tif' and not self._ensure_8bit_tif(target_path):
                    return False

                # Update file index with newly downloaded file
                self.files_by_name[target_path.name] = target_path
                return True

            except Exception as e:
                retry_count += 1
                error_str = str(e)
                self.log(f"    ✗ Download failed (attempt {retry_count}/{max_retries}): {error_str[:100]}")

                # Detect connection reset errors - server is rejecting us, slow down aggressively
                if 'Connection reset' in error_str or 'Connection aborted' in error_str:
                    # Increase global download delay to back off more for future requests
                    old_delay = self.download_delay
                    self.download_delay = max(self.download_delay * 1.5, self.download_delay + 5)
                    self.log(f"    ⚠ Connection error detected - increasing delay from {old_delay:.1f}s to {self.download_delay:.1f}s")

                if retry_count < max_retries:
                    self.log(f"    Retrying in {backoff_delay} seconds...")
                    time.sleep(backoff_delay)
                    backoff_delay *= 2  # Exponential backoff
                    # Remove partial file before retry
                    if target_path.exists():
                        target_path.unlink()
                else:
                    self.log(f"    Giving up after {max_retries} attempts")
                    if target_path.exists():
                        target_path.unlink()
                    return False

        return False

    def extract_zip(self, zip_path: Path, extract_dir: Path) -> bool:
        """
        Extract ZIP file to a directory with the same name (minus .zip).

        Returns: True if successful, False otherwise
        """
        try:
            if extract_dir.exists():
                self.log(f"    Directory already exists: {extract_dir.name}")
                return True

            self.log(f"    Extracting: {zip_path.name}")

            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)

            # Count extracted files and update index
            tif_files = list(extract_dir.glob('**/*.tif'))
            tif_count = len(tif_files)

            # Update tifs_by_dir index with newly extracted files
            dir_name = extract_dir.name
            self.tifs_by_dir[dir_name] = tif_files

            # Also add individual TIF files to files_by_name
            for tif_file in tif_files:
                self.files_by_name[tif_file.name] = tif_file

            self.log(f"    ✓ Extracted {tif_count} files to: {extract_dir.name}")
            return True

        except Exception as e:
            self.log(f"    ✗ Extraction failed: {e}")
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            return False

    @staticmethod
    def _is_pdf_payload(path: Path) -> bool:
        """True if the file's content is PDF, regardless of its extension."""
        try:
            with open(path, 'rb') as f:
                return f.read(5).startswith(b'%PDF')
        except OSError:
            return False

    @staticmethod
    def _is_zip_payload(path: Path) -> bool:
        """True if the file's content is a ZIP archive, regardless of extension."""
        try:
            with open(path, 'rb') as f:
                return f.read(4) == b'PK\x03\x04'
        except OSError:
            return False

    def _extract_row_file_from_zip_payload(self, path: Path) -> bool:
        """
        A download link can deliver a ZIP that gets saved under the row's
        .pdf/.tif filename (simviation realvfrcharts_alaska_pt*.zip rows, or a
        *_P.zip print bundle behind a renamed row). Extract the archive and
        replace `path` with the member whose stem matches it, converting
        PDF -> 300 dpi GeoTIFF when the row wants a .tif.
        """
        payload_dir = path.parent / f"{path.stem}_zip_payload"
        try:
            self.log(f"    {path.name} is a ZIP payload; extracting to find its real file...")
            with zipfile.ZipFile(path) as zf:
                if not payload_dir.exists():
                    zf.extractall(payload_dir)
        except Exception as e:
            self.log(f"    ✗ ZIP payload extraction failed for {path.name}: {e}")
            return False

        want_stem = path.stem.lower()
        member = None
        for cand in sorted(payload_dir.glob('**/*')):
            if cand.is_file() and cand.stem.lower() == want_stem:
                member = cand
                break
        if member is None:
            self.log(f"    ✗ No member named '{path.stem}.*' inside ZIP payload {path.name}")
            return False

        ok = False
        if member.suffix.lower() == path.suffix.lower():
            shutil.move(str(member), str(path))
            ok = True
        elif member.suffix.lower() == '.pdf' and path.suffix.lower() == '.tif':
            ok = self._convert_pdf_payload_to_tif(member, out_path=path)
        else:
            self.log(f"    ✗ Don't know how to turn member {member.name} into {path.name}")
        if ok:
            self.log(f"    ✓ Replaced ZIP payload {path.name} with member {member.name}")
            self.files_by_name[path.name] = path
            shutil.rmtree(payload_dir, ignore_errors=True)
        return ok

    @staticmethod
    def _asfound_sidecar(path: Path, suffix: str) -> Path:
        """Name for preserving an as-found source next to its derived copy.

        `<stem><suffix>`, or `<stem>.asfound<suffix>` if that name is already
        taken by something else (never clobber a sibling source).
        """
        keep = path.with_name(path.stem + suffix)
        if keep.exists():
            keep = path.with_name(path.stem + '.asfound' + suffix)
        n = 1
        while keep.exists():
            n += 1
            keep = path.with_name(f"{path.stem}.asfound{n}{suffix}")
        return keep

    def _ensure_8bit_tif(self, path: Path) -> bool:
        """
        Rescale 16-bit scans (LOC ca-series Trinidad CO / Portland OR batches)
        to 8-bit in place - gdal_translate -ot Byte -scale 0 65535 0 255 - so
        every mosaic stays Byte like the rest of the archive. Non-16-bit files
        pass through untouched. Returns False only on a failed conversion.
        """
        tmp = path.with_name(f"{path.stem}_8bit_tmp.tif")
        try:
            ds = gdal.Open(str(path))
            if ds is None:
                return True
            if ds.GetRasterBand(1).DataType != gdal.GDT_UInt16:
                ds = None
                return True
            self.log(f"    16-bit source detected: rescaling {path.name} to 8-bit (0..65535 -> 0..255)")
            out = gdal.Translate(str(tmp), ds, options=gdal.TranslateOptions(
                outputType=gdal.GDT_Byte,
                scaleParams=[[0, 65535, 0, 255]],
                creationOptions=['TILED=YES', 'BIGTIFF=YES', 'COMPRESS=LZW'],
            ))
            ds = None
            if out is None:
                self.log(f"    ✗ 8-bit rescale failed for {path.name}")
                return False
            out = None
            # Keep the as-found 16-bit scan beside the 8-bit working copy
            # (rawtiffs is as-found; the catalog row keeps pointing at the
            # .tif name the slicer consumes).
            # `.tiff`, not `.tif`: the source index globs *.tif per container
            # directory, and a zip member's sibling must not become a second
            # member of that row's container.
            keep = self._asfound_sidecar(path, '.16bit.tiff')
            os.rename(path, keep)
            os.replace(tmp, path)
            self.log(f"    ✓ Rescaled {path.name} to 8-bit (original kept as {keep.name})")
            return True
        except Exception as e:
            self.log(f"    ✗ 8-bit rescale failed for {path.name}: {e}")
            return False
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def _convert_pdf_payload_to_tif(self, path: Path, out_path: Optional[Path] = None) -> bool:
        """
        Rasterize a PDF (either a real .pdf or a PDF payload saved under a .tif
        name) to a GeoTIFF at 300 dpi, matching the previously converted
        *_PDFs_*.tif sources. Writes to out_path when given (keeping the source),
        otherwise converts in place. Georeferencing embedded in the PDF, when
        present, carries over to the output.
        """
        import threading
        dest = out_path if out_path is not None else path
        tmp_out = dest.with_name(f"{dest.stem}_pdfconv_{threading.get_ident()}.tif")
        try:
            self.log(f"    Converting PDF to GeoTIFF (300 dpi): {path.name} -> {dest.name}")
            ds = gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=['PDF'],
                             open_options=['DPI=300'])
            if ds is None:
                self.log(f"    ✗ GDAL could not open PDF: {path.name}")
                return False
            if ds.GetGeoTransform(can_return_null=True) is None and ds.GetGCPCount() == 0:
                self.log(f"    ⚠ PDF has no georeferencing; {dest.name} will need "
                         f"georeferencing before it can be warped")
            gdal.Translate(str(tmp_out), ds, options=gdal.TranslateOptions(
                format='GTiff',
                creationOptions=['TILED=YES', 'BIGTIFF=YES', 'COMPRESS=DEFLATE', 'ZLEVEL=1'],
            ))
            ds = None
            if dest == path:
                # In-place: rawtiffs holds sources exactly as found, so the
                # PDF payload (vector GeoPDF bytes) is kept beside the raster
                # under its honest extension rather than overwritten.
                # `.payload.pdf`, not `.pdf`: a bare <stem>.pdf could shadow a
                # catalog row of that name in the source index.
                keep = self._asfound_sidecar(path, '.payload.pdf')
                os.rename(path, keep)
                self.log(f"    ↳ as-found PDF payload kept as {keep.name}")
            os.replace(tmp_out, dest)
            self.log(f"    ✓ Converted PDF to GeoTIFF: {dest.name}")
            return True
        except Exception as e:
            self.log(f"    ✗ PDF to TIF conversion failed for {path.name}: {e}")
            try:
                if tmp_out.exists():
                    tmp_out.unlink()
            except OSError:
                pass
            return False

    @staticmethod
    def _pdf_is_chart_sheet(pdf: Path) -> bool:
        """
        True when a PDF page is a full chart sheet (>= ~14 inches on a side at
        300 dpi). Weeds out letter/A4 print sets (simviation realcharts pages,
        readme PDFs) that would rasterize into useless page tiles.
        """
        try:
            ds = gdal.OpenEx(str(pdf), gdal.OF_RASTER, allowed_drivers=['PDF'],
                             open_options=['DPI=300'])
            if ds is None:
                return False
            big = max(ds.RasterXSize, ds.RasterYSize) >= 4200
            ds = None
            return big
        except Exception:
            return False

    def _materialize_tifs_from_pdf_dir(self, extract_dir: Path) -> List[Path]:
        """
        Extracted zips that contain PDFs instead of TIFs (realcharts_sec*.zip,
        wayback *_P.zip print bundles, possibly double-nested): rasterize each
        PDF to a sibling .tif at the standing 300 dpi convention and return the
        tifs. In preview mode the PDFs are returned as-is (counted, not
        converted).
        """
        pdfs = sorted(p for p in extract_dir.glob('**/*.pdf') if p.is_file())
        tifs = []
        for pdf in pdfs:
            if not self._pdf_is_chart_sheet(pdf):
                self.log(f"    Skipping print-size PDF (not a chart sheet): {pdf.name}")
                continue
            if self.preview_mode:
                tifs.append(pdf)
                continue
            tif_path = pdf.with_suffix('.tif')
            if not tif_path.exists():
                if not self._convert_pdf_payload_to_tif(pdf, out_path=tif_path):
                    continue
            self.files_by_name[tif_path.name] = tif_path
            tifs.append(tif_path)
        if pdfs and not self.preview_mode:
            self.log(f"    {extract_dir.name}: materialized {len(tifs)}/{len(pdfs)} PDFs as GeoTIFFs")
        return tifs

    def _materialize_tif_from_local_pdf(self, filename: str) -> Optional[Path]:
        """
        CSV rows for PDF-sourced charts carry a .tif filename while the file on
        disk may be the original .pdf. Rasterize the local PDF next to itself
        instead of re-downloading.
        """
        if not filename.endswith('.tif'):
            return None
        pdf_name = f"{Path(filename).stem}.pdf"
        pdf_path = self.files_by_name.get(pdf_name)
        if not pdf_path or not pdf_path.exists():
            return None
        tif_path = pdf_path.parent / filename
        if self._convert_pdf_payload_to_tif(pdf_path, out_path=tif_path):
            self.files_by_name[filename] = tif_path
            return tif_path
        return None

    def _download_missing_files(self, allowed_dates: Optional[set] = None):
        """
        Preparation phase: Download all missing files upfront before processing begins.

        This collects all files referenced in self.dole_data that don't exist locally,
        then downloads them sequentially with proper throttling. This prevents burst
        requests to web.archive.org when processing dates with many missing files.

        Respects self.download_delay and self.preview_mode settings.
        """
        # Collect all files that need downloading
        missing_files = []  # List of (filename, download_link, location, date, is_zip)

        for date in self.dole_data:
            if allowed_dates is not None and date not in allowed_dates:
                continue
            for record in self.dole_data[date]:
                filename = record.get('filename', '')
                download_link = record.get('download_link', '')
                location = record.get('location', '')

                if not filename or not download_link:
                    continue

                # Check if file exists locally. Consult the recursive source index,
                # not just source_dir top level - prior downloads live in date subdirs.
                if filename.endswith('.zip'):
                    # ZIP files become directories after extraction
                    dir_name = filename[:-4]
                    dir_path = self.source_dir / dir_name
                    if dir_name in self.tifs_by_dir or dir_path.exists():
                        continue
                    # ZIP already on disk but never extracted: extract instead of re-downloading
                    zip_path = self.files_by_name.get(filename)
                    if zip_path and self.extract_zip(zip_path, zip_path.parent / dir_name):
                        continue
                    missing_files.append((filename, download_link, location, date, True))
                else:
                    # Direct TIF files
                    file_path = self.source_dir / filename
                    if filename not in self.files_by_name and not file_path.exists():
                        # A matching local .pdf can be rasterized instead of downloading
                        if self._materialize_tif_from_local_pdf(filename):
                            continue
                        missing_files.append((filename, download_link, location, date, False))

        if not missing_files:
            self.log("No missing files to download.")
            return

        # Sort by date (latest first to match processing order)
        missing_files.sort(key=lambda x: self._date_key_sort_key(x[3]), reverse=True)

        self.log(f"Found {len(missing_files)} missing files to download (sorted latest→oldest)")
        self.log(f"Download throttle: {self.download_delay}s between requests")

        # Estimate total time
        estimated_secs = len(missing_files) * self.download_delay
        estimated_mins = estimated_secs / 60
        self.log(f"Estimated time: ~{estimated_mins:.0f} minutes (assuming {self.download_delay}s per file)\n")

        # Download each file
        downloaded_count = 0
        failed_count = 0

        for idx, (filename, download_link, location, date, is_zip) in enumerate(missing_files, 1):
            self.log(f"  [{idx}/{len(missing_files)}] {date} - {location}")

            target_path = self.source_dir / filename

            # Download the file
            if self.download_file(download_link, target_path):
                downloaded_count += 1

                # If ZIP, extract it
                if is_zip:
                    dir_name = filename[:-4]
                    extract_dir = self.source_dir / dir_name
                    if self.extract_zip(target_path, extract_dir):
                        self.log(f"    ✓ Downloaded and extracted: {filename}")
                    else:
                        self.log(f"    ⚠ Downloaded but extraction failed: {filename}")
                        failed_count += 1
                else:
                    self.log(f"    ✓ Downloaded: {filename}")

                # No extra pause here: download_file() already throttles the next
                # request via last_download_time, so sleeping again would double the
                # effective spacing (e.g. ~16s at the 8s default).
            else:
                self.log(f"    ✗ Failed to download: {filename}")
                failed_count += 1
                # Still pause before retry to avoid hammering the server
                if idx < len(missing_files):
                    time.sleep(self.download_delay)

        # Summary
        self.log(f"\n=== Download Preparation Complete ===")
        self.log(f"Downloaded: {downloaded_count}/{len(missing_files)}")
        if failed_count > 0:
            self.log(f"Failed: {failed_count}")
        self.log(f"Processing will now use these files as they're available locally.\n")

    def resolve_filename(self, filename: str, download_link: str = '') -> List[Tuple[Path, Optional[str]]]:
        """
        Resolve filename from CSV to actual file path(s) using index cache.

        Supports:
        1. Direct .tif files: "file.tif" → finds file.tif
        2. Unzipped .zip directories: "file.zip" → finds all .tif files in file/ directory
        3. Auto-download if not found locally (when download_link provided)

        Returns: List of (file_path, None) tuples
        """
        if not filename:
            return []

        results = []

        # Case 1: .zip file (after unzipping, this becomes a directory)
        if filename.endswith('.zip'):
            # Remove .zip extension to get directory name
            dir_name = filename[:-4]  # Remove '.zip'
            extract_dir = self.source_dir / dir_name

            # Index the extracted directory if it exists but wasn't indexed
            if dir_name not in self.tifs_by_dir:
                direct_path = extract_dir
                if not direct_path.exists():
                    # The extracted dir may live in a subdir next to its zip
                    indexed_zip = self.files_by_name.get(filename)
                    if indexed_zip is not None:
                        candidate = indexed_zip.parent / dir_name
                        if candidate.exists() and candidate.is_dir():
                            direct_path = candidate
                            extract_dir = candidate
                if direct_path.exists() and direct_path.is_dir():
                    self.tifs_by_dir[dir_name] = [
                        t for t in direct_path.glob('**/*.tif') if t.is_file()
                    ]

            # A local zip that was never extracted (e.g. downloaded by the prep
            # phase, or a *_P.zip print bundle) can be extracted without a
            # re-download.
            if dir_name not in self.tifs_by_dir and not self.preview_mode:
                zip_path = self.files_by_name.get(filename, self.source_dir / filename)
                if zip_path.exists():
                    extract_dir = zip_path.parent / dir_name
                    if not self.extract_zip(zip_path, extract_dir):
                        self.log(f"    Failed to extract: {filename}")

            # Still nothing local: download + extract (but not in preview mode)
            if dir_name not in self.tifs_by_dir and download_link and not self.preview_mode:
                self.log(f"    File not found locally: {filename}")
                zip_path = self.source_dir / filename
                extract_dir = self.source_dir / dir_name
                if self.download_file(download_link, zip_path):
                    if not self.extract_zip(zip_path, extract_dir):
                        self.log(f"    Failed to extract: {filename}")
                else:
                    self.log(f"    Failed to download: {download_link}")

            tif_files = self.tifs_by_dir.get(dir_name) or []
            if not tif_files and extract_dir.exists():
                # Zip dirs holding only PDFs (realcharts_sec*.zip, wayback
                # *_P.zip print bundles): rasterize each PDF to a sibling .tif
                # (300 dpi convention) and mosaic from those.
                tif_files = self._materialize_tifs_from_pdf_dir(extract_dir)
                if tif_files:
                    self.tifs_by_dir[dir_name] = tif_files

            for tif_file in tif_files:
                results.append((tif_file, None))
            return results

        else:
            # Case 2: Direct .tif file
            # Check index FIRST (O(1) lookup)
            if filename in self.files_by_name:
                found = self.files_by_name[filename]
                # A downloader can save ZIP bytes under a row's .pdf/.tif name
                # (simviation realvfrcharts_alaska_pt*.zip). Materialize the
                # real member before handing the path to GDAL.
                if (not self.preview_mode and found.suffix.lower() != '.zip'
                        and self._is_zip_payload(found)):
                    if not self._extract_row_file_from_zip_payload(found):
                        return []
                # Rows that point straight at a PDF: warp from a 300 dpi
                # GeoTIFF conversion beside it, keeping resolution consistent
                # with the *_PDFs_* sources (GDAL would otherwise rasterize the
                # PDF at its internal default DPI mid-warp). Print-size PDFs
                # (multi-page half-size realcharts sets) are left alone.
                if (not self.preview_mode and found.suffix.lower() == '.pdf'
                        and self._is_pdf_payload(found)
                        and self._pdf_is_chart_sheet(found)):
                    tif_path = found.with_suffix('.tif')
                    if tif_path.exists() or self._convert_pdf_payload_to_tif(found, out_path=tif_path):
                        self.files_by_name[tif_path.name] = tif_path
                        found = tif_path
                results.append((found, None))
                return results

            # Not in index - check if file exists but wasn't indexed
            direct_path = self.source_dir / filename
            if direct_path.exists() and direct_path.is_file():
                # Update index for future lookups
                self.files_by_name[filename] = direct_path
                results.append((direct_path, None))
                return results

            # A matching local .pdf can be rasterized instead of downloading
            if not results and not self.preview_mode:
                local_tif = self._materialize_tif_from_local_pdf(filename)
                if local_tif:
                    results.append((local_tif, None))
                    return results

            # If not found, try to download (but not in preview mode)
            if not results and download_link and not self.preview_mode:
                self.log(f"    File not found locally: {filename}")
                tif_path = self.source_dir / filename

                if self.download_file(download_link, tif_path):
                    results.append((tif_path, None))
                else:
                    self.log(f"    Failed to download: {download_link}")

        return results

    def find_files(self, location: str, edition: str, timestamp: Optional[str], filename: Optional[str] = None, download_link: str = '') -> List[Union[Path, Tuple[Path, str]]]:
        """
        Find files from CSV filename.
        Filename must be provided in the v2 dole CSV.

        If file not found locally and download_link provided, will attempt download and extract.

        Returns:
            - List of (file_path, None) tuples for files
        """
        if not filename:
            return []

        resolved = self.resolve_filename(filename, download_link)
        return resolved

    def get_shapefile_srs(self, shapefile: Path) -> str:
        """Get the actual SRS of a shapefile in Proj4 format. Results are cached."""
        # Check cache first
        shapefile_key = str(shapefile)
        if shapefile_key in self.srs_cache:
            return self.srs_cache[shapefile_key]

        try:
            driver = ogr.GetDriverByName("ESRI Shapefile")
            dataset = driver.Open(str(shapefile), 0)
            if not dataset:
                result = 'EPSG:4326'  # Fallback to WGS84
            else:
                layer = dataset.GetLayer(0)
                srs = layer.GetSpatialRef()
                dataset = None

                if srs:
                    proj4 = srs.ExportToProj4()
                    result = proj4 if proj4 else 'EPSG:4326'
                else:
                    result = 'EPSG:4326'  # Fallback
        except Exception:
            result = 'EPSG:4326'  # Fallback on any error

        # Cache the result
        self.srs_cache[shapefile_key] = result
        return result

    def _guard_container_members(self, rec: Dict, location: str, found_files: List,
                                 shp_path: Optional[Path], gcp_context) -> List:
        """The zip-row cutline trap: a .zip row applies one cutline (and one
        GCP set) to every tif in the container. That is only right when each
        member selects its own directional cutline (Western Aleutian East/West).
        A container of insets (Hawaiian Islands + Honolulu/Mariana/Samoa 88)
        under one row clipped the insets away and overlaid Oahu at inset scale
        — it cost eight cycles their Samoa/Mariana coverage before it was
        understood. Keep one member per distinct cutline (the one whose name
        best matches the location), skip the rest loudly, and point at
        scripts/split_faa_inset_containers.py, which splits such rows.

        Half-sheets are not insets: a 2010-14 FAA zip holds "<Chart> NN
        North.tif" + "... South.tif", both inside the one sectional cutline,
        each filling its own part of it. Members are therefore grouped by
        (cutline, half token) — the chart-artifact pass's _half_from_stem —
        so a North/South pair stays two sheets. Grouping by cutline alone
        (2026-09-14 to 2026-12-14) dropped one half of every such chart from
        78 era mosaics in the 2026-10-03 reslice.
        """
        if len(found_files) <= 1:
            return found_files
        norm_loc = self.normalize_name(location)

        def path_of(info):
            return info[0] if isinstance(info, tuple) else info

        def name_score(info):
            stem = self.normalize_name(path_of(info).stem)
            return (stem.startswith(norm_loc), -len(stem))  # exact location name first, shortest next

        if gcp_context:
            keep = max(found_files, key=name_score)
            self.log(f"    ⚠ {location}: row carries GCPs but its container holds {len(found_files)} tifs; "
                     f"GCPs describe one image - warping only {path_of(keep).name}. Split the row "
                     f"(scripts/split_faa_inset_containers.py).")
            return [keep]
        by_cutline: Dict[Tuple[str, str], List] = {}
        for info in found_files:
            chosen = self._pick_shapefile_for_source(location, path_of(info), shp_path) if shp_path else None
            half = self._half_from_stem(path_of(info).stem, location)
            by_cutline.setdefault((str(chosen), half), []).append(info)
        kept = []
        for (cutline, _half), members in by_cutline.items():
            if len(members) == 1:
                kept.extend(members)
                continue
            winner = max(members, key=name_score)
            kept.append(winner)
            skipped = ", ".join(path_of(m).name for m in members if m is not winner)
            self.log(f"    ⚠ {location}: {len(members)} container members share cutline "
                     f"{Path(cutline).name if cutline != 'None' else '(none)'}; keeping {path_of(winner).name}, "
                     f"skipping {skipped}. One cutline cannot serve several sheets - split the row "
                     f"(scripts/split_faa_inset_containers.py).")
        return kept

    def _pick_shapefile_for_source(self, location: str, src_file: Path, default_shp: Optional[Path]) -> Optional[Path]:
        """
        Prefer directional shapefile variants (east/west/north/south) when the source filename
        encodes a directional split chart, e.g. Western Aleutian Islands East/West.
        """
        if default_shp is None:
            return None

        norm_loc = self.normalize_name(location)
        stem_norm = self.normalize_name(src_file.stem)
        for suffix in ("_east", "_west", "_north", "_south"):
            if suffix in stem_norm:
                variant_key = f"{norm_loc}{suffix}"
                variant = self.shapefile_index.get(variant_key)
                if variant:
                    return variant
        return default_shp

    def _antimeridian_split_bounds_3857(self, input_tiff: Path, src_crs: str = '') -> Optional[List[Tuple[float, float, float, float]]]:
        """
        Return split output bounds (EPSG:3857) for sources that cross the antimeridian.
        When a source spans +180/-180 in geographic space, a single warp can balloon to nearly
        world width. Splitting into east/west output windows keeps extents narrow.
        src_crs: row-declared CRS for sources whose file carries none.
        """
        try:
            ds = gdal.Open(str(input_tiff))
            if not ds:
                return None

            gt = ds.GetGeoTransform(can_return_null=True)
            projection = ds.GetProjection()
            if gt is None or (not projection and not src_crs):
                ds = None
                return None

            x_size = ds.RasterXSize
            y_size = ds.RasterYSize
            ds = None

            src_srs = osr.SpatialReference()
            if projection:
                if src_srs.ImportFromWkt(projection) != 0:
                    return None
            elif src_srs.SetFromUserInput(src_crs) != 0:
                return None
            geo_srs = osr.SpatialReference()
            if geo_srs.ImportFromEPSG(4326) != 0:
                return None
            merc_srs = osr.SpatialReference()
            if merc_srs.ImportFromEPSG(3857) != 0:
                return None

            if hasattr(src_srs, "SetAxisMappingStrategy") and hasattr(osr, "OAMS_TRADITIONAL_GIS_ORDER"):
                src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                geo_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                merc_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

            to_geo = osr.CoordinateTransformation(src_srs, geo_srs)
            to_merc = osr.CoordinateTransformation(geo_srs, merc_srs)

            corners_px = [
                (0.0, 0.0),
                (float(x_size), 0.0),
                (float(x_size), float(y_size)),
                (0.0, float(y_size)),
            ]
            lon_lat: List[Tuple[float, float]] = []
            for px, py in corners_px:
                x = gt[0] + (px * gt[1]) + (py * gt[2])
                y = gt[3] + (px * gt[4]) + (py * gt[5])
                lon, lat, _ = to_geo.TransformPoint(float(x), float(y))
                while lon > 180.0:
                    lon -= 360.0
                while lon < -180.0:
                    lon += 360.0
                lon_lat.append((lon, lat))

            lons = [p[0] for p in lon_lat]
            lats = [p[1] for p in lon_lat]
            if not lons or not lats:
                return None

            # Detect dateline crossing by large longitudinal jump between neighboring corners.
            max_jump = 0.0
            for idx in range(len(lons)):
                prev = lons[idx - 1]
                curr = lons[idx]
                jump = abs(curr - prev)
                if jump > max_jump:
                    max_jump = jump
            if max_jump < 180.0:
                return None

            pos_lons = [lon for lon in lons if lon >= 0.0]
            neg_lons = [lon for lon in lons if lon < 0.0]
            if not pos_lons or not neg_lons:
                return None

            lat_margin = 0.25
            lon_margin = 0.25
            lat_min = max(-85.0, min(lats) - lat_margin)
            lat_max = min(85.0, max(lats) + lat_margin)
            east_lon_min = max(-180.0, min(pos_lons) - lon_margin)
            west_lon_max = min(180.0, max(neg_lons) + lon_margin)

            lon_windows = [
                (east_lon_min, 180.0),
                (-180.0, west_lon_max),
            ]

            split_bounds: List[Tuple[float, float, float, float]] = []
            for lon_min, lon_max in lon_windows:
                if lon_max <= lon_min:
                    continue
                min_x, min_y, _ = to_merc.TransformPoint(float(lon_min), float(lat_min))
                max_x, max_y, _ = to_merc.TransformPoint(float(lon_max), float(lat_max))
                bounds = (
                    min(min_x, max_x),
                    min(min_y, max_y),
                    max(min_x, max_x),
                    max(min_y, max_y),
                )
                if (bounds[2] - bounds[0]) > 1000 and (bounds[3] - bounds[1]) > 1000:
                    split_bounds.append(bounds)

            return split_bounds if split_bounds else None
        except Exception:
            return None

    def _is_world_width_warp(self, output_raster: Path) -> bool:
        """Detect pathological outputs that balloon to near full-world width in EPSG:3857."""
        try:
            ds = gdal.Open(str(output_raster))
            if not ds:
                return False
            gt = ds.GetGeoTransform(can_return_null=True)
            if gt is None:
                ds = None
                return False
            width_m = abs(float(gt[1])) * float(ds.RasterXSize)
            ds = None
            return width_m >= WORLD_WIDTH_M
        except Exception:
            return False

    def _vrt_sources_exist(self, path: Path, depth: int = 0) -> bool:
        """
        True if every SourceFilename referenced by a VRT exists on disk
        (recursing one level into nested VRT sources). A bottom-strip checksum
        probe is not enough for VRTs: blocks outside a missing source's window
        read fine, so the IReadBlock explosion can hide anywhere in the raster.
        """
        if depth > 2:
            return True
        try:
            import xml.etree.ElementTree as ET
            root = ET.parse(str(path)).getroot()
            for el in root.iter():
                # Plain VRT sources use SourceFilename; warped VRTs use SourceDataset.
                if el.tag not in ('SourceFilename', 'SourceDataset'):
                    continue
                fn = (el.text or '').strip()
                if not fn:
                    continue
                src = (path.parent / fn) if el.get('relativeToVRT') == '1' else Path(fn)
                if not src.exists():
                    return False
                if src.suffix.lower() == '.vrt' and not self._vrt_sources_exist(src, depth + 1):
                    return False
            return True
        except Exception:
            return False

    def _is_reusable_output(self, path: Path) -> bool:
        """True only if `path` is a fully-readable, non-pathological warp output.

        Used by warp_and_cut to decide whether an existing intermediate can be reused on
        resume instead of re-warping. A corrupt/truncated leftover from an interrupted run
        (bad VRT XML, missing TIFF directory, a VRT whose source is gone, or missing pixel
        tiles) fails gdal.Open or the bottom-strip Checksum probe below and returns False,
        so it gets re-warped rather than silently poisoning the date's mosaic. Near-world-
        width outputs (bad georeferencing) are rejected too.
        """
        ds = None
        try:
            if not path.exists():
                return False
            # Size floor applies to rasters only: a legitimate VRT can be <1KB of XML.
            if path.suffix.lower() == '.vrt':
                if not self._vrt_sources_exist(path):
                    return False
            elif path.stat().st_size <= 1024:
                return False
            ds = gdal.Open(str(path))
            if ds is None:
                return False
            gt = ds.GetGeoTransform(can_return_null=True)
            if gt is None:
                return False
            if abs(float(gt[1])) * float(ds.RasterXSize) >= WORLD_WIDTH_M:
                return False
            # Read every block. A bottom-strip probe only caught truncation at
            # EOF; the corrupt-on-write DEFLATE temps seen under RAM pressure
            # (2026-07) fail in the middle, passed the strip, and then failed
            # the whole date at mosaic time on every resume (2026-09-08 audit).
            # A warped VRT is computed lazily, so a full read there would
            # redo the warp; its failure mode is a bad XML/source, which
            # gdal.Open and _vrt_sources_exist already cover — keep the strip.
            if path.suffix.lower() == '.vrt':
                strip = min(8, ds.RasterYSize)
                for band_idx in range(1, ds.RasterCount + 1):
                    ds.GetRasterBand(band_idx).Checksum(0, ds.RasterYSize - strip, ds.RasterXSize, strip)
            else:
                for band_idx in range(1, ds.RasterCount + 1):
                    ds.GetRasterBand(band_idx).Checksum()
            return True
        except Exception:
            return False
        finally:
            ds = None

    def _prepare_warp_job(self, src_file_info: Union[Path, Tuple[Path, Optional[str]]], location: str, edition: str,
                          shp_path: Optional[Path], temp_dir: Path, date: str, record: Optional[Dict] = None) -> List[Dict]:
        """
        Prepare warp job parameters for parallel processing.

        With pre-unzipped files, src_file_info is always a direct Path to a .tif file.
        No ZIP extraction needed.
        """
        norm_loc = self.normalize_name(location)
        jobs = []

        # Unpack the file info (should always be (Path, None) from unzipped structure)
        if isinstance(src_file_info, tuple):
            src_file, internal_file = src_file_info
        else:
            src_file = src_file_info
            internal_file = None

        # With pre-unzipped files, src_file is always a direct TIF path
        tiffs_to_warp = [src_file]

        # Decide intermediate format for warp output (TIFF default, VRT optional)
        warp_out = getattr(self, 'warp_output', 'tif').lower()
        suffix = '.vrt' if warp_out == 'vrt' else '.tif'

        # Create job entries for each TIFF
        for tiff in tiffs_to_warp:
            sanitized_stem = self.sanitize_filename(tiff.stem)
            temp_tif = temp_dir / f"{norm_loc}_{sanitized_stem}{suffix}"
            selected_shp = self._pick_shapefile_for_source(location, tiff, shp_path) if shp_path else None
            jobs.append({
                'input_tiff': tiff,
                'shapefile': selected_shp,
                'output_tiff': temp_tif,
                'location': norm_loc,
                'date': date,
                'record': record,
            })

        return jobs

    def _warp_worker(self, job: Dict) -> Dict:
        """Worker function for parallel warping operations."""
        success = self.warp_and_cut(
            job['input_tiff'],
            job['shapefile'],
            job['output_tiff'],
            record=job.get('record'),
        )

        return {
            'success': success,
            'output_tiff': job['output_tiff'] if success else None,
            'location': job['location'],
            'date': job['date'],
            'attempt_id': job.get('attempt_id')
        }

    # ---- warp-temp provenance -------------------------------------------
    # Every warp output gets a `<output>.georef.json` sidecar recording a
    # fingerprint of the inputs that produced it: the source file (path, size,
    # mtime), the row's georef columns (GCPs, cutline, LCC, rotation, crop,
    # src_crs), the cutline shapefile (path, size, mtime) and the warp mode.
    # Resume reuses a temp only when the sidecar matches the current row, and
    # the library rebuild restores only temps whose sidecar names a row that
    # still exists. Before this (2026-09-08 audit) a temp was trusted by
    # filename alone: a corrected GCP was ignored on rerun, a retired
    # alternate's leftover warp was mosaicked alongside the new winner, and
    # `washington_*` temps were credited to `washington_dc`.
    GEOREF_FIELDS = (
        'filename', 'location', 'date', 'end_date', 'rotation', 'src_crs', 'half', 'crop',
        'cutline', 'cutline_wkt', 'lcc_lat1', 'lcc_lat2', 'lcc_lat0', 'lcc_lon0',
    )

    @staticmethod
    def _sidecar_path(output: Path) -> Path:
        return output.with_name(output.name + '.georef.json')

    @staticmethod
    def _file_stamp(path: Optional[Path]) -> Optional[List]:
        if not path:
            return None
        try:
            st = Path(path).stat()
            return [str(Path(path).resolve()), st.st_size, int(st.st_mtime)]
        except OSError:
            return [str(path), None, None]

    def _georef_fingerprint(self, input_tiff: Path, record: Optional[Dict], shapefile: Optional[Path],
                            full_sheet: bool) -> str:
        rec = record or {}
        payload = {
            'input': self._file_stamp(input_tiff),
            'shapefile': self._file_stamp(shapefile),
            'full_sheet': bool(full_sheet),
            'warp_output': 'tif' if full_sheet else getattr(self, 'warp_output', 'tif').lower(),
            'resample': int(self.resample_alg),
            'row': {k: (rec.get(k) or '').strip() for k in self.GEOREF_FIELDS},
            'gcps': {k: (rec.get(k) or '').strip() for k in dole_v2.V2_FIELDS if k.startswith('gcp')},
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()

    def _write_sidecar(self, output: Path, fingerprint: str, input_tiff: Path, record: Optional[Dict],
                       shapefile: Optional[Path], full_sheet: bool) -> None:
        rec = record or {}
        data = {
            'fingerprint': fingerprint,
            'location': (rec.get('location') or '').strip(),
            'norm_loc': self.normalize_name(rec.get('location') or ''),
            'filename': rec.get('filename') or '',
            'input': str(input_tiff),
            'shapefile': str(shapefile) if shapefile else '',
            'full_sheet': bool(full_sheet),
            'written': datetime.datetime.now().isoformat(timespec='seconds'),
        }
        try:
            self._sidecar_path(output).write_text(json.dumps(data, sort_keys=True))
        except OSError as e:
            self.log(f"      ⚠ could not write warp sidecar for {output.name}: {e}")

    def _read_sidecar(self, output: Path) -> Optional[Dict]:
        try:
            return json.loads(self._sidecar_path(output).read_text())
        except (OSError, ValueError):
            return None

    def _discard_output(self, output: Path) -> None:
        for path in (output, self._sidecar_path(output)):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def warp_and_cut(self, input_tiff: Path, shapefile: Optional[Path], output_tiff: Path, record: Optional[Dict] = None,
                     full_sheet: bool = False) -> bool:
        """Warp (and cut) one source into output_tiff, reusing a matching temp on resume.

        See _warp_and_cut_impl for the warp itself. This wrapper owns the
        provenance sidecar: an existing output is reused only when it is fully
        readable AND its sidecar fingerprint matches the current inputs.
        """
        fingerprint = self._georef_fingerprint(input_tiff, record, shapefile, full_sheet)
        if self._is_reusable_output(output_tiff):
            side = self._read_sidecar(output_tiff)
            if side and side.get('fingerprint') == fingerprint:
                self.log(f"      ↻ Reusing existing warp output {output_tiff.name}")
                return True
            self.log(f"      ↻ Existing warp output {output_tiff.name} "
                     f"{'predates provenance sidecars' if not side else 'was made from different georef inputs'}"
                     f" - re-warping")
        self._discard_output(output_tiff)
        ok = self._warp_and_cut_impl(input_tiff, shapefile, output_tiff, record=record, full_sheet=full_sheet)
        if ok:
            self._write_sidecar(output_tiff, fingerprint, input_tiff, record, shapefile, full_sheet)
        else:
            self._discard_output(output_tiff)
        return ok

    def _warp_and_cut_impl(self, input_tiff: Path, shapefile: Optional[Path], output_tiff: Path,
                           record: Optional[Dict] = None, full_sheet: bool = False) -> bool:
        """Warp and cut TIFF using shapefile as cutline.

        If self.warp_output is set to "vrt", write a VRT instead of a TIFF
        to avoid the intermediate write/read of warped GeoTIFFs.

        full_sheet=True warps WITHOUT any cutline (collar/legend kept) and
        always writes a real GTiff — the per-chart PMTiles path. The cutline
        context is still resolved (GCP sanity checks, antimeridian windows);
        it just isn't applied as a mask. A row whose cutline is
        dole_v2.CUTLINE_NONE warps unmasked into the mosaic as well.
        """
        # Safety net for sources downloaded by earlier runs: a .tif that is really
        # a GeoPDF payload gets rasterized in place before warping.
        if self._is_pdf_payload(input_tiff):
            if not self._convert_pdf_payload_to_tif(input_tiff):
                return False

        no_cutline = record is not None and dole_v2.cutline_is_none(record)
        if record is not None:
            context = self._build_gcp_warp_context(record)
            if context:
                if self.warp_and_cut_from_row_gcps(input_tiff, record, output_tiff, full_sheet=full_sheet):
                    return True
                if full_sheet:
                    # A GCP row exists because the file's own georeferencing is
                    # not trusted. The mosaic path may still fall back to a
                    # cutline-protected shapefile warp, but a full-sheet warp
                    # has no cutline to catch a bad or missing CRS: falling
                    # back here published null-island artifacts for the 103
                    # GCP .jpg rows without src_crs (2026-09-08 audit).
                    self.log(f"      ✗ GCP warp failed for {input_tiff.name}; no plain-warp fallback for a GCP row")
                    return False
                if shapefile:
                    self.log(f"      ⚠ GCP warp failed for {input_tiff.name}; falling back to shapefile warp")
            elif not shapefile and not full_sheet and not no_cutline:
                self.log(f"      ✗ Missing/invalid GCP metadata and no shapefile fallback for {input_tiff.name}")
                return False

        # full_sheet needs no cutline: sources with embedded georef warp as-is,
        # and georef-less scans fail naturally inside gdal.Warp below. A
        # cutline=none row is the same unmasked warp, into the mosaic
        # (use_cutline below is already False: it has no shapefile).
        if no_cutline and not full_sheet:
            self.log(f"    {input_tiff.name}: cutline={dole_v2.CUTLINE_NONE} - warping the whole sheet unmasked")
        if not shapefile and not full_sheet and not no_cutline:
            self.log(f"      ✗ No shapefile available for {input_tiff.name}")
            return False

        if record is not None and (record.get('crop') or '').strip():
            self.log(f"      ⚠ {input_tiff.name}: crop is only applied to GCP rows - "
                     f"this warp uses the file's own georeferencing and reads the whole image")

        # Row-declared source CRS (jpg + world file sources: GDAL reads the
        # .JGW but not the .prj, and a warp without srcSRS silently passes
        # degrees through as target-CRS meters). '' -> trust the file.
        src_crs = dole_v2.row_src_crs(record) if record else ''

        try:
            warp_out = getattr(self, 'warp_output', 'tif').lower()
            # Full-sheet outputs feed geotiff2pmtiles (pure-Go TIFF reader,
            # skips VRTs) so they are always real GTiffs.
            to_vrt = warp_out == 'vrt' and not full_sheet
            self.log(f"    Warping {input_tiff.name} to {'VRT' if to_vrt else 'TIFF'}"
                     f"{' (full sheet)' if full_sheet else ''}...")

            # Step 1: Build an RGBA VRT source only for paletted inputs.
            # For non-paletted rasters, warp directly from source TIFF to skip an extra translate pass.
            sanitized_stem = self.sanitize_filename(input_tiff.stem)
            temp_vrt_name = None
            warp_source = str(input_tiff)

            src_ds = gdal.Open(str(input_tiff))
            if not src_ds:
                self.log(f"      ✗ Could not open {input_tiff.name}")
                return False
            # Refuse a CRS-less source outright. With a cutline GDAL raises
            # ("Cannot find source SRS"), but a full-sheet warp has no cutline
            # and gdal.Warp then SUCCEEDS with world-file degrees relabelled as
            # EPSG:3857 metres: a 3 m wide artifact at null island that passes
            # every downstream size check (2026-09-08 audit). The CRS belongs
            # in the row's src_crs column, never in an injected sidecar.
            if not src_crs and not src_ds.GetProjection() and src_ds.GetGCPCount() == 0:
                self.log(f"      ✗ {input_tiff.name} has no embedded CRS or GCPs and the row has no "
                         f"src_crs - refusing to warp (would land at null island). "
                         f"Set src_crs on the catalog row (usually EPSG:4269).")
                src_ds = None
                return False
            first_band = src_ds.GetRasterBand(1)
            has_color_table = bool(first_band and first_band.GetColorTable())
            src_ds = None

            if has_color_table:
                # Keep source VRT on disk only when downstream output is VRT.
                if to_vrt:
                    temp_vrt_path = output_tiff.parent / f"{sanitized_stem}_src.vrt"
                    temp_vrt_name = str(temp_vrt_path)
                else:
                    temp_vrt_name = f"/vsimem/{sanitized_stem}_src.vrt"

                translate_options = gdal.TranslateOptions(format="VRT", rgbExpand="rgba")
                ds_vrt = gdal.Translate(temp_vrt_name, str(input_tiff), options=translate_options)
                if not ds_vrt:
                    self.log(f"      ✗ Failed to prepare RGBA source VRT for {input_tiff.name}")
                    return False
                ds_vrt = None
                warp_source = temp_vrt_name

            # Get the actual SRS of the shapefile (don't hardcode EPSG:4326)
            shapefile_srs = self.get_shapefile_srs(shapefile) if shapefile else None
            use_cutline = shapefile is not None and not full_sheet
            split_bounds = self._antimeridian_split_bounds_3857(input_tiff, src_crs)
            if split_bounds:
                self.log(f"      ↺ Antimeridian source detected; splitting warp into {len(split_bounds)} windows")

            # Step 2: Warp with cutline. Write GTiff (default) or VRT when requested
            # Note: Not specifying xRes/yRes allows GDAL to maintain source resolution during warp
            # Intermediates are written uncompressed (INTERMEDIATE_CREATION_OPTS)
            def _safe_unlink(path: Path) -> None:
                try:
                    if path.exists():
                        path.unlink()
                except Exception:
                    pass

            def _run_warp(
                transformer_opts,
                output_path: Path,
                output_bounds: Optional[Tuple[float, float, float, float]] = None,
                force_vrt_output: bool = False
            ) -> bool:
                output_format = "VRT" if (to_vrt or force_vrt_output) else "GTiff"
                crop_to_cutline = output_bounds is None
                if output_format == "GTiff":
                    creation_opts = INTERMEDIATE_CREATION_OPTS
                else:
                    creation_opts = None
                _safe_unlink(output_path)
                warp_options = gdal.WarpOptions(
                    format=output_format,
                    srcSRS=src_crs or None,
                    dstSRS='EPSG:3857',
                    cutlineDSName=str(shapefile) if use_cutline else None,
                    cutlineSRS=shapefile_srs if use_cutline else None,
                    cropToCutline=crop_to_cutline if use_cutline else False,
                    dstAlpha=True,
                    resampleAlg=self.resample_alg,
                    creationOptions=creation_opts,
                    multithread=getattr(self, 'warp_multithread', True),
                    transformerOptions=transformer_opts or None,
                    warpOptions=['CUTLINE_ALL_TOUCHED=TRUE'] if use_cutline else None,
                    outputBounds=output_bounds
                )
                ds_out = gdal.Warp(str(output_path), warp_source, options=warp_options)
                if not ds_out:
                    return False
                ds_out = None
                return output_path.exists() and output_path.stat().st_size > 1024

            def _translate_vrt_to_tiff(src_vrt: Path, dst_tiff: Path) -> bool:
                _safe_unlink(dst_tiff)
                translate_opts = gdal.TranslateOptions(
                    format="GTiff",
                    creationOptions=INTERMEDIATE_CREATION_OPTS
                )
                ds_out = gdal.Translate(str(dst_tiff), str(src_vrt), options=translate_opts)
                if not ds_out:
                    return False
                ds_out = None
                return dst_tiff.exists() and dst_tiff.stat().st_size > 1024

            def _raster_pixel_area(path: Path) -> int:
                try:
                    ds_area = gdal.Open(str(path))
                    if not ds_area:
                        return 0
                    area = int(ds_area.RasterXSize) * int(ds_area.RasterYSize)
                    ds_area = None
                    return area
                except Exception:
                    return 0

            def _run_split_warp(transformer_opts, bounds_list: List[Tuple[float, float, float, float]]) -> bool:
                if not bounds_list:
                    return False

                part_vrts: List[Path] = []
                part_items: List[Tuple[Path, Tuple[float, float, float, float]]] = []
                merged_vrt: Optional[Path] = None
                try:
                    for idx, bounds in enumerate(bounds_list):
                        part_vrt = output_tiff.parent / f"{output_tiff.stem}_am_part{idx}.vrt"
                        if _run_warp(transformer_opts, part_vrt, output_bounds=bounds, force_vrt_output=True):
                            part_vrts.append(part_vrt)
                            part_items.append((part_vrt, bounds))
                        else:
                            _safe_unlink(part_vrt)

                    if not part_vrts:
                        return False

                    if len(part_vrts) == 1:
                        if to_vrt:
                            _safe_unlink(output_tiff)
                            part_vrts[0].replace(output_tiff)
                            part_vrts.clear()
                            return output_tiff.exists() and output_tiff.stat().st_size > 0
                        return _translate_vrt_to_tiff(part_vrts[0], output_tiff)

                    # If parts are on opposite sides of the WebMercator antimeridian,
                    # merging them into one VRT yields a full-world canvas. Pick one side.
                    has_pos = any(bounds[0] >= 0.0 for _, bounds in part_items)
                    has_neg = any(bounds[2] <= 0.0 for _, bounds in part_items)
                    if has_pos and has_neg:
                        stem_norm = self.normalize_name(input_tiff.stem)
                        preferred = None
                        if "_east" in stem_norm:
                            preferred = "neg"
                        elif "_west" in stem_norm:
                            preferred = "pos"

                        selected_item: Optional[Tuple[Path, Tuple[float, float, float, float]]] = None
                        if preferred == "neg":
                            neg_items = [item for item in part_items if item[1][2] <= 0.0]
                            if neg_items:
                                selected_item = max(neg_items, key=lambda item: _raster_pixel_area(item[0]))
                        elif preferred == "pos":
                            pos_items = [item for item in part_items if item[1][0] >= 0.0]
                            if pos_items:
                                selected_item = max(pos_items, key=lambda item: _raster_pixel_area(item[0]))

                        if selected_item is None:
                            selected_item = max(part_items, key=lambda item: _raster_pixel_area(item[0]))

                        selected_vrt = selected_item[0]
                        side = "west-hemisphere" if selected_item[1][2] <= 0.0 else "east-hemisphere"
                        self.log(f"      ↺ Antimeridian split spans both world edges; using {side} window for {input_tiff.name}")

                        if to_vrt:
                            _safe_unlink(output_tiff)
                            selected_vrt.replace(output_tiff)
                            part_vrts.remove(selected_vrt)
                            return output_tiff.exists() and output_tiff.stat().st_size > 0
                        return _translate_vrt_to_tiff(selected_vrt, output_tiff)

                    merged_vrt = output_tiff if to_vrt else (output_tiff.parent / f"{output_tiff.stem}_am_merge.vrt")
                    if (not to_vrt) and merged_vrt.exists():
                        _safe_unlink(merged_vrt)

                    merge_ds = gdal.BuildVRT(str(merged_vrt), [str(p) for p in part_vrts])
                    if not merge_ds:
                        return False
                    merge_ds = None

                    if to_vrt:
                        return merged_vrt.exists() and merged_vrt.stat().st_size > 0
                    return _translate_vrt_to_tiff(merged_vrt, output_tiff)
                finally:
                    for part in part_vrts:
                        _safe_unlink(part)
                    if merged_vrt and (not to_vrt):
                        _safe_unlink(merged_vrt)

            def _run_once(transformer_opts) -> bool:
                if split_bounds:
                    return _run_split_warp(transformer_opts, split_bounds)
                return _run_warp(transformer_opts, output_tiff)

            transformer_opts = getattr(self, 'transformer_options', None)
            success = False
            try:
                success = _run_once(transformer_opts)
            except Exception as e:
                if transformer_opts:
                    self.log(f"      ⚠ Warp failed with strict transformer options; retrying with relaxed options...")
                    try:
                        success = _run_once(['ALLOW_BALLPARK=YES'])
                    except Exception:
                        raise e
                else:
                    raise e
            if (not success) and transformer_opts:
                self.log(f"      ⚠ Warp returned no dataset with strict transformer options; retrying with relaxed options...")
                success = _run_once(['ALLOW_BALLPARK=YES'])

            # Safety guard: if output still spans near full-world width, retry with split bounds.
            if success and self._is_world_width_warp(output_tiff):
                self.log("      ⚠ Detected near-world-width warp output; forcing antimeridian split retry...")
                forced_bounds = split_bounds or self._antimeridian_split_bounds_3857(input_tiff, src_crs)
                if forced_bounds:
                    success = _run_split_warp(['ALLOW_BALLPARK=YES'], forced_bounds)
                if success and self._is_world_width_warp(output_tiff):
                    self.log("      ✗ Warp still produced pathological full-world width after retry")
                    success = False

            # Cleanup
            if temp_vrt_name and (not to_vrt) and temp_vrt_name.startswith("/vsimem/"):
                try:
                    gdal.Unlink(temp_vrt_name)
                except:
                    pass

            if success:
                file_size_mb = output_tiff.stat().st_size / (1024 * 1024) if output_tiff.exists() else 0
                size_label = f"{file_size_mb:.1f} MB" if not to_vrt else f"{output_tiff.stat().st_size} bytes"
                self.log(f"      ✓ Created {output_tiff.name} ({size_label})")
                return True

            _safe_unlink(output_tiff)
            self.log(f"      ✗ Warp failed for {input_tiff.name}")
            return False

        except Exception as e:
            try:
                if output_tiff.exists():
                    output_tiff.unlink()
            except Exception:
                pass
            self.log(f"      ✗ Error warping {input_tiff.name}: {e}")
            return False

    def warp_and_cut_from_row_gcps(self, input_tiff: Path, row: Dict, output_tiff: Path,
                                   full_sheet: bool = False) -> bool:
        """Warp and clip using row GCP metadata and inferred bounds.

        full_sheet=True skips the cutline mask (collar kept) and always writes
        a real GTiff. The cutline is still resolved for the GCP sanity check
        and the antimeridian-window computation; antimeridian charts keep the
        cutline mask even in full-sheet mode (a windowed full sheet would crop
        the collar anyway, and the split windows derive from the cutline).

        A row whose cutline is dole_v2.CUTLINE_NONE warps unmasked into the
        mosaic too (whole sheet, collar included) - there is no ring to clip
        to, so an antimeridian sheet without a cutline is refused rather than
        warped to world width.
        """
        context = self._build_gcp_warp_context(row)
        if not context:
            self.log(f"      ✗ Missing/invalid GCP metadata for {input_tiff.name}")
            return False

        # Rows scanned sideways store a display rotation; their GCP pixels are
        # authored in the rotated frame. Map them back to the raw file's frame
        # (the order-1 GCP fit absorbs the rotation, so no raster resampling).
        rotation = dole_v2.row_rotation(row)
        crop_win = None
        if rotation or (row.get('crop') or '').strip():
            src_ds = gdal.Open(str(input_tiff))
            if src_ds is None:
                self.log(f"      ✗ Cannot open {input_tiff.name} to apply rotation/crop")
                return False
            raw_w, raw_h = src_ds.RasterXSize, src_ds.RasterYSize
            src_ds = None
        if rotation:
            context["pixels"] = [
                dole_v2.px_display_to_raw(px, py, rotation, raw_w, raw_h)
                for px, py in context["pixels"]
            ]
            self.log(f"    Rotation {rotation}° CW: GCP pixels remapped to raw frame")

        # Overscan crop: only the row's crop window is read from the source,
        # for the mosaic and the full-sheet artifact alike, so scanner bed
        # never reaches a warp. The GCPs keep whole-image pixel coordinates
        # in the catalog; shift them into the window here. A bad crop fails
        # the row - warping the whole image instead would put the overscan
        # back without anyone noticing.
        try:
            if (row.get('crop') or '').strip():
                crop_win = dole_v2.row_crop_raw_window(row, raw_w, raw_h)
        except ValueError as e:
            self.log(f"      ✗ {e} - fix the dole row's crop")
            return False
        if crop_win:
            xoff, yoff, xsize, ysize = crop_win
            context["pixels"] = [(px - xoff, py - yoff) for px, py in context["pixels"]]
            self.log(f"    Crop: source window {xsize}x{ysize} at ({xoff},{yoff}) of {raw_w}x{raw_h}")

        # A wrong cutline ref or wrong GCP lat/lons otherwise "succeed" into an
        # all-alpha raster and ship an empty mosaic (Tulsa/Milwaukee, 2026-07 run).
        mismatch = self._gcp_cutline_mismatch(context)
        if mismatch:
            self.log(f"      ✗ {mismatch} for {input_tiff.name} - fix the dole row (cutline ref or GCP lat/lon)")
            return False

        no_cutline = context["cutline"]["kind"] == "none"
        mask = not full_sheet and not no_cutline  # apply the cutline as a warp mask?
        warp_out = getattr(self, 'warp_output', 'tif').lower()
        to_vrt = warp_out == 'vrt' and not full_sheet
        self.log(f"    Warping {input_tiff.name} from row GCPs to {'VRT' if to_vrt else 'TIFF'}"
                 f"{' (full sheet)' if full_sheet else ' (whole sheet, cutline=none)' if no_cutline else ''}...")

        sanitized_stem = self.sanitize_filename(input_tiff.stem)
        # Temp names keyed to the OUTPUT stem: 10 catalog filenames are
        # duplicated across locations, and the chart-pmtiles pass warps in a
        # thread pool — a shared /vsimem path keyed only to the source stem
        # would race.
        temp_stem = self.sanitize_filename(output_tiff.stem)
        if to_vrt:
            temp_gcp_vrt = output_tiff.parent / f"{temp_stem}_srcgcp.vrt"
        else:
            temp_gcp_vrt = Path(f"/vsimem/{temp_stem}_srcgcp.vrt")
        cutline_json: Optional[Path] = None

        try:
            gcps = []
            for idx in range(4):
                px, py = context["pixels"][idx]
                mx, my = context["projected"][idx]
                gcps.append(gdal.GCP(float(mx), float(my), 0.0, float(px), float(py)))

            # Keep restored LOC masters at their original precision in rawtiffs.
            # Scale only this rendering VRT so mixed-era mosaics remain Byte;
            # passing UInt16 through would make output depend on source order.
            src_ds = gdal.Open(str(input_tiff))
            if src_ds is None:
                self.log(f"      ✗ Could not open {input_tiff.name}")
                return False
            render_options = {}
            if src_ds.GetRasterBand(1).DataType == gdal.GDT_UInt16:
                render_options = {
                    'outputType': gdal.GDT_Byte,
                    'scaleParams': [[0, 65535, 0, 255]],
                }
            src_ds = None
            translate_options = gdal.TranslateOptions(
                format="VRT",
                GCPs=gcps,
                outputSRS=str(context["source_crs"]),
                srcWin=list(crop_win) if crop_win else None,
                **render_options,
            )
            ds_vrt = gdal.Translate(str(temp_gcp_vrt), str(input_tiff), options=translate_options)
            if not ds_vrt:
                self.log(f"      ✗ Failed to build GCP VRT for {input_tiff.name}")
                return False
            ds_vrt = None

            # Cutline: shapefile refs (extents/ or sectional/) pass through
            # directly; inline WKT overrides become a temp GeoJSON; "none"
            # has no dataset at all (no mask, whole sheet).
            cutline = context["cutline"]
            cutline_ds = cutline_srs = None
            if no_cutline:
                lons = [lon for lon, _lat in (dole_v2.row_gcp_lonlat(row) or [])]
                if lons and max(lons) - min(lons) > 180:
                    self.log(f"      ✗ {input_tiff.name}: GCPs straddle the antimeridian and the row has "
                             f"no cutline to split on - give it a cutline instead of '{dole_v2.CUTLINE_NONE}'")
                    return False
            elif cutline["kind"] == "shapefile":
                cutline_ds = str(cutline["path"])
                cutline_srs = self.get_shapefile_srs(cutline["path"])
            else:
                ring = dole_v2.cutline_ring(cutline)
                cutline_json = output_tiff.parent / f"{temp_stem}_cutline.geojson"
                with open(cutline_json, "w", encoding="utf-8") as f:
                    json.dump({
                        "type": "FeatureCollection",
                        "features": [{
                            "type": "Feature",
                            "properties": {},
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [[list(pt) for pt in ring]],
                            }
                        }]
                    }, f)
                cutline_ds = str(cutline_json)
                cutline_srs = dole_v2.CUTLINE_SRS

            # Antimeridian handling: a cutline straddling +/-180 balloons a
            # single 3857 warp to world width (Western Aleutian Islands). Warp
            # each side into its own clamped window and composite.
            split_bounds = None if no_cutline else self._gcp_cutline_split_bounds_3857(cutline_ds, cutline_srs)
            if split_bounds and full_sheet:
                self.log("      ↺ Antimeridian chart: full-sheet not supported, emitting cutline-trimmed")

            def _run_warp(transformer_opts):
                if split_bounds:
                    parts = []
                    for side_idx, bounds in enumerate(split_bounds):
                        part = output_tiff.parent / f"{sanitized_stem}_am{side_idx}.tif"
                        opts = gdal.WarpOptions(
                            format="GTiff",
                            dstSRS='EPSG:3857',
                            cutlineDSName=cutline_ds,
                            cutlineSRS=cutline_srs,
                            outputBounds=bounds,
                            dstAlpha=True,
                            resampleAlg=self.resample_alg,
                            polynomialOrder=1,
                            creationOptions=INTERMEDIATE_CREATION_OPTS,
                            multithread=getattr(self, 'warp_multithread', True),
                            transformerOptions=transformer_opts or None,
                            warpOptions=['CUTLINE_ALL_TOUCHED=TRUE']
                        )
                        part_ds = gdal.Warp(str(part), str(temp_gcp_vrt), options=opts)
                        if part_ds:
                            part_ds = None
                            parts.append(part)
                    if not parts:
                        return None
                    # Same convention as the shapefile path: merging opposite
                    # world edges makes a full-world canvas, so keep the side
                    # with the most pixels and drop the sliver.
                    def _area(p):
                        d = gdal.Open(str(p))
                        a = d.RasterXSize * d.RasterYSize
                        return a
                    best = max(parts, key=_area)
                    self.log(f"      ↺ Antimeridian split: keeping larger side "
                             f"({best.name}, {len(parts)} side(s) warped)")
                    for p in parts:
                        if p != best:
                            try:
                                p.unlink()
                            except OSError:
                                pass
                    if output_tiff.exists():
                        output_tiff.unlink()
                    best.replace(output_tiff)
                    return gdal.Open(str(output_tiff))
                warp_options = gdal.WarpOptions(
                    format="VRT" if to_vrt else "GTiff",
                    dstSRS='EPSG:3857',
                    cutlineDSName=cutline_ds if mask else None,
                    cutlineSRS=cutline_srs if mask else None,
                    cropToCutline=mask,
                    dstAlpha=True,
                    resampleAlg=self.resample_alg,
                    polynomialOrder=1,
                    creationOptions=None if to_vrt else INTERMEDIATE_CREATION_OPTS,
                    multithread=getattr(self, 'warp_multithread', True),
                    transformerOptions=transformer_opts or None,
                    warpOptions=['CUTLINE_ALL_TOUCHED=TRUE'] if mask else None
                )
                return gdal.Warp(str(output_tiff), str(temp_gcp_vrt), options=warp_options)

            transformer_opts = getattr(self, 'transformer_options', None)
            ds = None
            try:
                ds = _run_warp(transformer_opts)
            except Exception:
                if transformer_opts:
                    self.log("      ⚠ Warp failed with strict transformer options; retrying with relaxed options...")
                    ds = _run_warp(['ALLOW_BALLPARK=YES'])
                else:
                    raise

            if ds:
                ds = None
                if output_tiff.exists() and output_tiff.stat().st_size > 1024:
                    if self._is_world_width_warp(output_tiff):
                        self.log(f"      ✗ GCP warp produced pathological full-world width: {output_tiff.name}")
                        return False
                    self.log(f"      ✓ Warp complete: {output_tiff.name}")
                    return True

            self.log(f"      ✗ Warp failed for {input_tiff.name}")
            return False
        except Exception as e:
            self.log(f"      ✗ Error warping {input_tiff.name} from row GCPs: {e}")
            return False
        finally:
            try:
                if str(temp_gcp_vrt).startswith("/vsimem/"):
                    gdal.Unlink(str(temp_gcp_vrt))
                elif (not to_vrt) and Path(temp_gcp_vrt).exists():
                    Path(temp_gcp_vrt).unlink()
            except Exception:
                pass
            try:
                if cutline_json is not None and cutline_json.exists():
                    cutline_json.unlink()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Per-chart full-sheet PMTiles (durable chart URIs)
    #
    # One artifact per winning chart, R2 key sectionals/chart/<slug>/<date>
    # ([-north|-south|-east|-west] for half sheets), extension-less per
    # https://www.w3.org/Provider/Style/URI — local mirror files keep the
    # .pmtiles extension; scripts/publish_chart_pmtiles.py strips it on upload.
    # Runs per date BEFORE the mosaic resume-skip so already-mosaicked dates
    # still backfill chart artifacts. Every success is appended to a JSONL
    # manifest that publish + build_timeline_data.py consume.
    # ------------------------------------------------------------------

    CHART_HALF_RE = re.compile(r'[\s_-](north|south|east|west)$', re.I)
    # A cardinal token anywhere in a stem, as a whole word ("East SEC", not
    # the "West" inside "Western"). Only applied after the location name has
    # been removed from the stem, so "Key West SEC 97" carries no half.
    CHART_HALF_WORD_RE = re.compile(r'(?<![a-z])(north|south|east|west)(?![a-z])', re.I)
    CHART_SLUG_RE = re.compile(r'^[a-z0-9_]+$')

    def _half_from_stem(self, stem: str, location: str) -> str:
        """Cardinal half token encoded in a source file stem, or ''.

        FAA container members are named "<Location> East SEC.tif" — the
        token sits before a suffix, so an end-anchored match alone never saw
        it and both halves of every Western Aleutian zip row collapsed onto
        one chart key (2026-09-08 audit). Rule, in order: trailing token on
        the stem; else a whole-word token in the stem with the location name
        stripped (the mosaic pass's _pick_shapefile_for_source picks
        cutlines by the same substring idea, so the two passes now agree).
        """
        stem = stem or ''
        m = self.CHART_HALF_RE.search(stem)
        if m:
            return m.group(1).lower()
        norm_stem = ' ' + re.sub(r'[^a-z0-9]+', ' ', stem.lower()) + ' '
        norm_loc = ' ' + re.sub(r'[^a-z0-9]+', ' ', (location or '').lower()).strip() + ' '
        if norm_loc.strip() and norm_loc in norm_stem:
            norm_stem = norm_stem.replace(norm_loc, ' ', 1)
        m = self.CHART_HALF_WORD_RE.search(norm_stem)
        return m.group(1).lower() if m else ''

    def _chart_identity(self, rec: Dict, file_stem: Optional[str] = None) -> Optional[Tuple[str, str, str]]:
        """(slug, uri_name, half) for a row, or None if not URI-safe/derivable.

        The half token comes from the actual source file stem when given
        (halves are separate files), else from the CSV filename; when the
        stem carries no cardinal token, the catalog's explicit `half`
        column fills in (WASP-style _01/_02 scan numbering).
        """
        location = (rec.get('location') or '').strip()
        slug = self.normalize_name(location)
        if not slug or not self.CHART_SLUG_RE.fullmatch(slug):
            self.log(f"      ✗ chart URI: slug {slug!r} for {location!r} is not URI-safe - skipping")
            return None
        d = (rec.get('start_date') or rec.get('date') or '').strip()
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', d):
            self.log(f"      ✗ chart URI: no usable effective date for {location!r} - skipping")
            return None
        stem = file_stem if file_stem is not None else Path(rec.get('filename') or '').stem
        half = self._half_from_stem(stem, location) or dole_v2.row_half(rec)
        return slug, f"{d}-{half}" if half else d, half

    def _chart_manifest_load(self) -> Dict[str, str]:
        """key -> source filename, from the append-only JSONL (last line wins)."""
        if self._chart_manifest_index is None:
            with self._chart_manifest_lock:
                if self._chart_manifest_index is None:
                    self._chart_manifest_index = self._chart_manifest_read()
        return self._chart_manifest_index

    def _chart_manifest_read(self) -> Dict[str, str]:
        index: Dict[str, str] = {}
        path = self.chart_manifest_path
        if path and path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        index[entry['key']] = entry.get('filename', '')
                    except Exception:
                        continue
        return index

    def _chart_manifest_add(self, entry: Dict) -> None:
        with self._chart_manifest_lock:
            if self._chart_manifest_index is None:
                self._chart_manifest_index = self._chart_manifest_read()
            index = self._chart_manifest_index
            index[entry['key']] = entry.get('filename', '')
            self.chart_manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.chart_manifest_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def _is_valid_chart_pmtiles(self, path: Path) -> bool:
        """Size floor + PMTiles v3 header sanity (the geotiff2pmtiles output is
        written via a .part rename, but validate anyway so a corrupt artifact
        is redone rather than trusted on resume)."""
        try:
            if not path.exists() or path.stat().st_size < 4096:
                return False
            from pmtiles.tile import deserialize_header
            with open(path, 'rb') as f:
                header = deserialize_header(f.read(127))
            file_size = path.stat().st_size
            return (header['tile_data_offset'] + header['tile_data_length'] <= file_size
                    and header.get('addressed_tiles_count', 0) > 0)
        except ImportError:
            # No pmtiles module (non-venv python): size floor only.
            return path.exists() and path.stat().st_size >= 4096
        except Exception:
            return False

    def _chart_to_pmtiles(self, warped_tif: Path, out_pmtiles: Path) -> bool:
        """geotiff2pmtiles with the published-era recipe; atomic via .part rename."""
        binary = self.geotiff2pmtiles_bin
        if not binary.exists():
            self.log(f"      ✗ geotiff2pmtiles binary not found at {binary}")
            return False
        # Levels down to z0 (was z8 until 2026-10-03). The Leaflet viewer never
        # asks below z8 and downscales; the next/ renderer draws nothing below
        # an archive's minimum zoom, and a sheet fitted to a phone sits at z6-7.
        args = [str(binary), '-format', 'webp', '-quality', '80', '-min-zoom', '0',
                '-concurrency', '2']
        try:
            ds = gdal.Open(str(warped_tif))
            band_type = ds.GetRasterBand(1).DataType if ds else gdal.GDT_Byte
            band_count = ds.RasterCount if ds else 4
            ds = None
        except Exception:
            band_type, band_count = gdal.GDT_Byte, 4
        if band_type != gdal.GDT_Byte:
            # 16-bit sources (1947-61 class): same flags the era mosaics needed.
            args += ['-rescale', 'linear', '-rescale-range', '0,65535',
                     '-alpha-band', str(band_count)]
        part = out_pmtiles.with_name(out_pmtiles.stem + '.part.pmtiles')
        out_pmtiles.parent.mkdir(parents=True, exist_ok=True)
        try:
            if part.exists():
                part.unlink()
            proc = subprocess.run(args + [str(warped_tif), str(part)],
                                  capture_output=True, text=True, timeout=3600)
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or '').strip().splitlines()[-3:]
                self.log(f"      ✗ geotiff2pmtiles failed for {warped_tif.name}: {' | '.join(tail)}")
                return False
            os.replace(part, out_pmtiles)
            if not self._is_valid_chart_pmtiles(out_pmtiles):
                self.log(f"      ✗ chart pmtiles failed validation: {out_pmtiles.name}")
                out_pmtiles.unlink(missing_ok=True)
                return False
            return True
        except Exception as e:
            self.log(f"      ✗ chart pmtiles conversion error for {warped_tif.name}: {e}")
            return False
        finally:
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass

    def _chart_group_worker(self, date_key: str, state: Dict) -> None:
        """Emit the chart artifact(s) for one candidate group: try records in
        rank order until one warps (same winner semantics as the mosaic pass)."""
        chart_temp = self.chart_temp_dir / date_key
        for rec in state['records']:
            location = (rec.get('location') or '').strip()
            edition = (rec.get('edition') or '').strip()
            gcp_context = self._build_gcp_warp_context(rec)
            shp_path = None if gcp_context else self._row_shapefile(rec)
            found_files = self.find_files(location, edition, rec.get('wayback_ts'),
                                          rec.get('filename', ''), rec.get('download_link', ''))
            if not found_files:
                continue  # next alternate row

            produced_any = False
            # Resolve every file's chart key before converting any of them.
            # Two source files resolving to one chart key means the half rule
            # failed to tell them apart. Publishing whichever glob order
            # delivered first silently dropped the other half; the group fails
            # instead, with nothing converted, and the end-of-run report
            # lists it.
            sources = []
            names_seen = set()
            for src_file_info in found_files:
                src_file = src_file_info[0] if isinstance(src_file_info, tuple) else src_file_info
                ident = self._chart_identity(rec, file_stem=src_file.stem)
                if not ident:
                    return
                uri_name = ident[1]
                if uri_name in names_seen:
                    self.log(f"      ✗ chart URI collision within {location}: {src_file.name} also maps to "
                             f"{uri_name} - refusing to publish either (fix the half rule or the catalog)")
                    self.chart_collisions.append((date_key, location, uri_name, src_file.name))
                    return
                names_seen.add(uri_name)
                sources.append((src_file, ident))
            for src_file, (slug, uri_name, half) in sources:
                key = f"chart/{slug}/{uri_name}"
                out_pm = self.chart_pmtiles_dir / slug / f"{uri_name}.pmtiles"

                manifest = self._chart_manifest_load()
                existing_src = manifest.get(key)
                if self._is_valid_chart_pmtiles(out_pm):
                    if existing_src and existing_src != (rec.get('filename') or ''):
                        # Cool-URIs collision policy: never silently replace a
                        # different source scan under the same identity.
                        self.log(f"      ⚠ {key} already exists from {existing_src!r} - keeping it")
                    elif not existing_src:
                        self._chart_manifest_add(self._chart_manifest_entry(key, slug, uri_name, half, rec, date_key, out_pm, gcp_context))
                    produced_any = True
                    continue

                if self._is_pdf_payload(src_file):
                    if not self._convert_pdf_payload_to_tif(src_file):
                        continue
                chart_temp.mkdir(parents=True, exist_ok=True)
                warp_out = chart_temp / f"chartfull_{slug}_{self.sanitize_filename(src_file.stem)}.tif"
                ok = self.warp_and_cut(src_file, shp_path, warp_out, record=rec, full_sheet=True)
                if not ok or not self._is_reusable_output(warp_out):
                    try:
                        warp_out.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                if self._chart_to_pmtiles(warp_out, out_pm):
                    self._chart_manifest_add(self._chart_manifest_entry(key, slug, uri_name, half, rec, date_key, out_pm, gcp_context))
                    self.log(f"      ✓ chart pmtiles: {key} ({out_pm.stat().st_size / 1e6:.1f} MB)")
                    produced_any = True
                if not self.keep_chart_temp:
                    try:
                        warp_out.unlink(missing_ok=True)
                    except OSError:
                        pass
            if produced_any:
                return  # winner found; don't emit alternates

    def _chart_manifest_entry(self, key: str, slug: str, uri_name: str, half: str,
                              rec: Dict, date_key: str, out_pm: Path, gcp_context) -> Dict:
        return {
            'key': key,
            'slug': slug,
            'name': uri_name,
            'half': half,
            'd': (rec.get('start_date') or rec.get('date') or '').strip(),
            'e': (rec.get('end_date') or '').strip(),
            'date_key': date_key,
            'location': (rec.get('location') or '').strip(),
            'filename': rec.get('filename') or '',
            'edition': (rec.get('edition') or '').strip(),
            'warp': 'gcp' if gcp_context else 'georef',
            'size': out_pm.stat().st_size if out_pm.exists() else 0,
            'generated': datetime.datetime.now().isoformat(timespec='seconds'),
        }

    def _chart_worker_count(self) -> int:
        requested = getattr(self, 'parallel_warp', 0)
        if requested and requested > 0:
            return max(1, min(6, requested))
        return max(1, min(3, cpu_count - 2))

    def emit_chart_pmtiles_for_date(self, date_key: str, records: List[Dict]) -> None:
        group_states = self._build_group_states(date_key, records)
        if not group_states:
            return
        workers = self._chart_worker_count()
        _configure_gdal_for_phase('warp', workers=workers)
        self.log(f"  Chart pmtiles pass: {len(group_states)} chart group(s), {workers} worker(s)")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(self._chart_group_worker, date_key, state)
                       for state in group_states]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    self.log(f"      ✗ chart pmtiles worker error: {e}")

    def emit_chart_pmtiles_bulk(self, date_keys: List[str]) -> None:
        """Backfill mode: one continuous pool across every date's chart groups.
        The per-date pass starves on historical dates (median one chart per
        date), so a date-scoped pool runs effectively single-file; feeding all
        groups into one executor keeps every worker busy for the whole run."""
        jobs: List[Tuple[str, Dict]] = []
        for date_key in date_keys:
            for state in self._build_group_states(date_key, self.dole_data[date_key]):
                jobs.append((date_key, state))
        if not jobs:
            return
        workers = self._chart_worker_count()
        _configure_gdal_for_phase('warp', workers=workers)
        self.log(f"\n=== Chart pmtiles bulk pass: {len(jobs)} chart groups across "
                 f"{len(date_keys)} dates, {workers} workers ===")
        done = 0
        start = time.time()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(self._chart_group_worker, dk, st) for dk, st in jobs]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    self.log(f"      ✗ chart pmtiles worker error: {e}")
                done += 1
                if done % 25 == 0 or done == len(jobs):
                    rate = done / max(1e-9, time.time() - start)
                    eta_h = (len(jobs) - done) / max(1e-9, rate) / 3600
                    self.log(f"  bulk chart progress: {done}/{len(jobs)} groups "
                             f"({rate * 60:.1f}/min, ETA {eta_h:.1f}h)")
        self.log("=== Chart pmtiles bulk pass complete ===")

    def _make_geotiff_progress_cb(self, start_time: float):
        """Build a GDAL progress callback that logs per-job and overall ETA every 5%.

        Used by create_mosaic_geotiff (Warp) to report progress/ETA.
        """
        progress_state = {'last_pct': -5}

        def progress_cb(complete, message, cb_data):
            pct = int(complete * 100)
            if pct - progress_state['last_pct'] >= 5:
                progress_state['last_pct'] = pct
                elapsed = time.time() - start_time
                # Per-job ETA
                if pct > 0:
                    est_total = elapsed * 100 / pct
                    eta_sec = max(0, est_total - elapsed)
                    eta_min = eta_sec / 60
                    self.log(f"      GeoTIFF progress: {pct}% | ETA {eta_min:.1f} min")
                else:
                    eta_sec = 0
                    self.log(f"      GeoTIFF progress: {pct}%")

                # Overall ETA (based on completed GeoTIFFs)
                # remaining = total_planned - completed (current job counts as in-progress, not completed)
                completed = getattr(self, 'geotiff_completed', 0)
                total_planned = getattr(self, 'geotiff_total_planned', 0)
                remaining_jobs = max(0, total_planned - completed)
                durations = getattr(self, 'geotiff_times', [])
                if durations and remaining_jobs > 0:
                    avg_sec = sum(durations) / len(durations)
                    # Current job remaining + future jobs
                    overall_sec = eta_sec + (remaining_jobs - 1) * avg_sec if pct > 0 else remaining_jobs * avg_sec
                    overall_hours = overall_sec / 3600
                    if overall_hours >= 1:
                        self.log(f"      Overall ETA: {overall_hours:.1f} hours ({remaining_jobs} GeoTIFFs remaining, avg {avg_sec/60:.1f} min each)")
                    else:
                        self.log(f"      Overall ETA: {overall_sec/60:.1f} min ({remaining_jobs} GeoTIFFs remaining)")
            return 1

        return progress_cb

    # Web Mercator half-extent; 2*R/256/2**z is the zoom-z tile-grid pixel size.
    MERC_R = 20037508.342789244

    def _mosaic_grid(self, files: List[Path]) -> Tuple[float, Tuple[float, float, float, float]]:
        """Pixel size + snapped bounds for the era mosaic.

        The mosaic used to take the finest source pixel (22.7 m on modern eras,
        set by one 1:250k inset), upsampling every sectional ~2.2x only for
        geotiff2pmtiles to shrink it again: a second resample (with lanczos:
        3.6x slower, and a nearest mosaic threw away the lanczos gain - DFW
        z12 SSIMULACRA2 58) on ~2.8x more pixels than the archive keeps.
        Instead: take geotiff2pmtiles' own max-zoom rule on the finest source
        X pixel (floor(log2(2R / (px * 256)))), and mosaic straight onto that
        zoom's tile grid (pixel = 2R/256/2**z, bounds on pixel multiples of
        the origin). Same archive max zoom as before; the mosaic's one
        resample lands on the pixels the tiles are cut from (DFW z12 84.4,
        mosaic step ~2.4x faster than lanczos at 22.7 m, conversion reads
        2.8x fewer pixels). Square pixels by construction, which also retires
        the non-square finest-x/finest-y mosaics.
        """
        finest = None
        minx = miny = float('inf')
        maxx = maxy = float('-inf')
        for f in files:
            ds = gdal.Open(str(f))
            gt = ds.GetGeoTransform()
            w, h = ds.RasterXSize, ds.RasterYSize
            ds = None
            px = abs(gt[1])
            finest = px if finest is None else min(finest, px)
            xs = (gt[0], gt[0] + gt[1] * w)
            ys = (gt[3], gt[3] + gt[5] * h)
            minx, maxx = min(minx, *xs), max(maxx, *xs)
            miny, maxy = min(miny, *ys), max(maxy, *ys)
        zoom = max(0, min(28, math.floor(math.log2(2 * self.MERC_R / (finest * 256)))))
        res = 2 * self.MERC_R / 256 / 2 ** zoom
        bounds = self._snap_to_grid((minx, miny, maxx, maxy), res)
        self.log(f"    Mosaic grid: z{zoom} tile pixels ({res:.4f} m; finest source {finest:.4f} m)")
        return res, bounds

    def _snap_to_grid(self, bounds: Tuple[float, float, float, float], res: float) -> Tuple[float, float, float, float]:
        """Grow minX/minY/maxX/maxY outward to multiples of res from -R (the tile-grid origin)."""
        R = self.MERC_R
        minx, miny, maxx, maxy = bounds
        return (-R + math.floor((minx + R) / res) * res, -R + math.floor((miny + R) / res) * res,
                -R + math.ceil((maxx + R) / res) * res, -R + math.ceil((maxy + R) / res) * res)

    def create_mosaic_geotiff(self, input_files: List[Path], output_tiff: Path, compress: str = 'LZW') -> Tuple[bool, Optional[float]]:
        """Mosaic the individual warped chart rasters directly into one GeoTIFF.

        Uses gdal.Warp straight from the per-chart VRTs, so there is no
        intermediate mosaic VRT on disk - the charts stay virtual and the
        mosaic is the only materialized artifact. Overlapping charts composite
        via their alpha bands (last opaque source wins), matching the previous
        BuildVRT(resolution='highest') + Translate path.
        """
        try:
            # Validate inputs (skip missing/empty/corrupt-small files)
            valid_files = []
            for f in input_files:
                if not f.exists():
                    self.log(f"      Warning: Input file not found: {f.name}")
                    continue
                file_size = f.stat().st_size
                if file_size < 1024:  # Skip files smaller than 1KB (likely corrupt/empty)
                    self.log(f"      Warning: Skipping {f.name} (too small: {file_size} bytes)")
                    continue
                valid_files.append(f)

            if not valid_files:
                self.log(f"      ✗ No valid input files for mosaic")
                return False, None

            num_threads = getattr(self, 'num_threads', 'ALL_CPUS')
            if compress == 'NONE':
                self.log(f"    Creating mosaic GeoTIFF with no compression ({num_threads} threads)...")
            else:
                self.log(f"    Creating mosaic GeoTIFF with {compress} compression ({num_threads} threads)...")

            # Output grid: the Web Mercator tile grid of the max zoom geotiff2pmtiles
            # will pick for this mosaic, not the finest source pixel (see _mosaic_grid).
            res, grid_bounds = self._mosaic_grid(valid_files)

            # Configure GDAL for single-process mosaic creation (use all CPUs)
            _configure_gdal_for_phase('geotiff', workers=1)

            creation_opts = [
                'TILED=YES',
                'BIGTIFF=YES',
                'SPARSE_OK=TRUE',  # skip writing all-empty (alpha=0) tiles; geotiff2pmtiles reads them as empty
                'BLOCKXSIZE=1024',
                'BLOCKYSIZE=1024',
                f'NUM_THREADS={num_threads}'
            ]
            if compress != 'NONE':
                creation_opts.extend([
                    f'COMPRESS={compress}',
                    'PREDICTOR=2'
                ])
                if compress == 'DEFLATE':
                    creation_opts.append('ZLEVEL=1')

            # Optional clip window: projWin is ULX ULY LRX LRY -> Warp outputBounds is minX minY maxX maxY
            output_bounds = grid_bounds
            projwin = getattr(self, 'clip_projwin', None)
            if projwin:
                ulx, uly, lrx, lry = projwin
                output_bounds = self._snap_to_grid((ulx, lry, lrx, uly), res)
                self.log(f"    Applying clip bounds (minX,minY,maxX,maxY): {output_bounds}")

            start_time = time.time()
            progress_cb = self._make_geotiff_progress_cb(start_time)

            warp_kwargs = dict(
                format='GTiff',
                creationOptions=creation_opts,
                resampleAlg=self.resample_alg,
                xRes=res,
                yRes=res,
                multithread=True,
                warpMemoryLimit=1024,  # MB working buffer (default ~64) -> fewer, larger chunks
                warpOptions=['NUM_THREADS=ALL_CPUS'],  # parallelize the resampling compute (-wo)
                outputBounds=output_bounds,
                callback=progress_cb,
            )

            warp_options = gdal.WarpOptions(**warp_kwargs)
            # Write to a temp name and rename on success so an interrupted/failed
            # mosaic never leaves a partial file at the final path (the resume
            # logic treats an existing output as complete and skips the date).
            tmp_output = output_tiff.with_name(output_tiff.stem + '.partial.tif')
            ds = gdal.Warp(str(tmp_output), [str(f) for f in valid_files], options=warp_options)

            if ds:
                ds = None
                # An "empty" mosaic (every source warp clipped to nothing) still
                # writes a valid sparse GeoTIFF of a few KB and would otherwise
                # get logged as COMPLETE. Fail loudly and leave no output so the
                # date is retried after the source rows are fixed.
                empty_floor_bytes = 256 * 1024
                if tmp_output.stat().st_size < empty_floor_bytes:
                    self.log(f"      ✗ Mosaic wrote no pixels ({tmp_output.stat().st_size} bytes) - "
                             f"all sources clipped empty; check cutlines/GCPs of the rows feeding {output_tiff.name}")
                    tmp_output.unlink()
                    return False, None
                os.replace(tmp_output, output_tiff)
                file_size_mb = output_tiff.stat().st_size / (1024 * 1024) if output_tiff.exists() else 0
                elapsed = time.time() - start_time
                rate = file_size_mb / elapsed if elapsed > 0 else 0
                self.log(f"      ✓ Mosaic GeoTIFF created: {output_tiff.name} ({file_size_mb:.1f} MB in {elapsed:.1f}s, {rate:.1f} MB/s)")
                return True, elapsed
            else:
                self.log(f"      ✗ Failed to create mosaic GeoTIFF")
                if tmp_output.exists():
                    tmp_output.unlink()
                return False, None

        except Exception as e:
            self.log(f"    Error creating mosaic GeoTIFF: {e}")
            import traceback
            self.log(f"    {traceback.format_exc()}")
            try:
                tmp_output_path = output_tiff.with_name(output_tiff.stem + '.partial.tif')
                if tmp_output_path.exists():
                    tmp_output_path.unlink()
            except OSError:
                pass
            return False, None

    def _save_review_csv(self, report_data: List[Dict], output_path: Path) -> None:
        """Save review report to CSV file in matrix format (dates × locations)."""
        try:
            import csv as csv_module

            # Build data structures (same as console)
            dates = sorted(set(e['date'] for e in report_data), reverse=True)
            locations = sorted(set(e['location'] for e in report_data))

            # Build lookup: date -> location -> cell content
            matrix = defaultdict(dict)
            for entry in report_data:
                date = entry['date']
                loc = entry['location']

                # Determine cell content based on matches
                if entry['num_files'] > 0:
                    # Extract just filename
                    files = entry['source_files'].split(',')
                    if len(files) > 1:
                        cell = f"({len(files)} files)"
                    else:
                        filename = Path(files[0].strip()).name
                        # Truncate if too long
                        if len(filename) > 12:
                            filename = filename[:9] + "..."
                        cell = filename
                else:
                    cell = "---"

                matrix[date][loc] = cell

            # Write matrix format CSV
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv_module.writer(f)

                # Write header row with location names
                header = ['Date'] + locations
                writer.writerow(header)

                # Write data rows
                for date in dates:
                    row = [date]
                    for loc in locations:
                        cell_value = matrix[date].get(loc, "---")
                        row.append(cell_value)
                    writer.writerow(row)

            self.log(f"Review report saved to: {output_path}")
        except Exception as e:
            self.log(f"Warning: Could not save review CSV: {e}")

    def generate_review_report(self, auto_confirm: bool = False) -> bool:
        """
        Generate review report showing file matches for all dates.
        Saves CSV report and displays formatted summary.
        Returns True if user confirms to proceed, False otherwise.
        When auto_confirm is True, skips the prompt and proceeds.
        """
        self.log("\n=== Generating Processing Review ===")

        # Get all locations from CSV (not shapefiles)
        all_locations = set()
        for date, records in self.dole_data.items():
            for rec in records:
                norm_loc = self.normalize_name(rec.get('location', ''))
                if norm_loc:
                    all_locations.add(norm_loc)

        all_locations = sorted(all_locations)

        # Build CSV records lookup: date -> location -> record
        csv_lookup = defaultdict(dict)
        for date, records in self.dole_data.items():
            for rec in records:
                norm_loc = self.normalize_name(rec.get('location', ''))
                csv_lookup[date][norm_loc] = rec

        # Build report data for ALL locations on ALL dates
        sorted_dates = sorted(self.dole_data.keys(), key=self._date_key_sort_key, reverse=True)
        report_data = []

        for date in sorted_dates:
            for location in all_locations:
                # Check if this location has a CSV record for this date
                if location in csv_lookup[date]:
                    rec = csv_lookup[date][location]
                    edition = rec.get('edition', '')
                    timestamp = rec.get('wayback_ts')

                    # Row cutline: shapefile ref, inline WKT, or none (full sheet)
                    if rec.get('cutline_wkt', '').strip():
                        shapefile_found = "WKT"
                    elif dole_v2.cutline_is_none(rec):
                        shapefile_found = "NONE"
                    else:
                        shapefile_found = "YES" if self._row_shapefile(rec) else "NO"

                    # Find source files
                    filename = rec.get('filename', '')
                    download_link = rec.get('download_link', '')
                    found_files = self.find_files(location, edition, timestamp, filename, download_link)

                    if found_files:
                        # Handle both Path and (Path, internal_file) tuple formats
                        file_names = []
                        for f in found_files:
                            if isinstance(f, tuple):
                                path, internal = f
                                if internal:
                                    file_names.append(f"{path.name}/{internal}")
                                else:
                                    file_names.append(path.name)
                            else:
                                file_names.append(f.name)
                        source_files_str = ', '.join(file_names)
                    else:
                        # Check if filename exists in CSV but just not on disk yet
                        if filename:
                            # File is in CSV but not on disk - will be downloaded during processing
                            source_files_str = f"📥 WILL DOWNLOAD: {filename}"
                        else:
                            source_files_str = "NOT IN CSV"

                    report_entry = {
                        'date': date,
                        'location': location,
                        'edition': edition,
                        'shapefile_found': shapefile_found,
                        'source_files': source_files_str,
                        'num_files': len(found_files)
                    }
                else:
                    # No CSV record for this location on this date
                    report_entry = {
                        'date': date,
                        'location': location,
                        'edition': 'N/A',
                        'shapefile_found': 'N/A',
                        'source_files': 'NOT FOUND',
                        'num_files': 0
                    }

                report_data.append(report_entry)

        # Save CSV report
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = self.output_dir / f"processing_review_{timestamp}.csv"
        self._save_review_csv(report_data, csv_path)

        # Non-interactive: proceed without prompting
        if auto_confirm:
            self.log("Auto-confirm enabled (--yes): proceeding with processing.")
            return True

        # Get user confirmation
        while True:
            response = input("\nProceed with processing? (y/n): ").strip().lower()
            if response in ['y', 'yes']:
                return True
            elif response in ['n', 'no']:
                return False
            else:
                print("Please enter 'y' or 'n'")

    def _rebuild_vrt_library(self, all_locations: List[str]) -> Dict[str, Dict[str, List[Path]]]:
        """
        Rebuild vrt_library from existing temp warps for resume support.

        Only temps that carry a provenance sidecar (see _georef_fingerprint)
        are restored, and only when that sidecar names a row that still
        exists for the date with an identical fingerprint. Everything else
        is left on disk but ignored: a warp from a retired alternate, a temp
        made before a GCP correction, or a source-side VRT (`_src.vrt`,
        `_srcgcp.vrt`) that a warped VRT depends on must never become a
        mosaic input on its own. Location comes from the sidecar, never from
        a filename prefix (`washington_` also matches `washington_dc_*`).

        Returns:
            Dict mapping normalized location -> date -> list of warp paths
        """
        vrt_library: Dict[str, Dict[str, List[Path]]] = defaultdict(dict)

        if not self.temp_dir.exists():
            return vrt_library

        self.log("Rebuilding warp library from existing temp files...")
        all_norm = {self.normalize_name(loc) for loc in all_locations} | set(all_locations)

        found_count = 0
        unverified = 0
        for date_dir in (d for d in self.temp_dir.iterdir() if d.is_dir()):
            date = date_dir.name
            if '-' not in date:
                continue
            rows = self.dole_data.get(date, [])
            if not rows:
                continue
            by_loc_file = {}
            for rec in rows:
                by_loc_file.setdefault((self.normalize_name(rec.get('location') or ''),
                                        rec.get('filename') or ''), []).append(rec)

            for temp in list(date_dir.glob("*.tif")) + list(date_dir.glob("*.vrt")):
                name = temp.name
                if name.startswith("mosaic_") or name.endswith(("_rgba.vrt", "_src.vrt", "_srcgcp.vrt")):
                    continue
                side = self._read_sidecar(temp)
                if not side or side.get('full_sheet'):
                    unverified += 1
                    continue
                norm_loc = side.get('norm_loc') or self.normalize_name(side.get('location') or '')
                if norm_loc not in all_norm:
                    continue
                candidates = by_loc_file.get((norm_loc, side.get('filename') or ''), [])
                shapefile = Path(side['shapefile']) if side.get('shapefile') else None
                input_path = Path(side.get('input') or '')
                if not any(self._georef_fingerprint(input_path, rec, shapefile, False) == side.get('fingerprint')
                           for rec in candidates):
                    unverified += 1
                    continue
                vrt_library[norm_loc].setdefault(date, []).append(temp)
                found_count += 1

        if found_count > 0:
            total_pairs = sum(len(dates) for dates in vrt_library.values())
            self.log(f"  Restored {total_pairs} location-date entries from {len(vrt_library)} locations")
        else:
            self.log("  No reusable warp temps found (fresh run)")
        if unverified:
            self.log(f"  {unverified} temp file(s) ignored: no provenance sidecar or no matching current row "
                     f"(they are re-warped on demand)")

        return vrt_library

    def _build_group_states(self, date: str, records: List[Dict]) -> List[Dict]:
        """Group a date's rows by candidate_group (duplicate/alternate scans of
        one chart) and return fallback-attempt states sorted by candidate_rank.
        Shared by the mosaic pass and the chart-pmtiles pass so both pick the
        same winner."""
        record_groups = []
        record_group_map = {}
        for rec in records:
            location = (rec.get('location') or '').strip()
            edition = (rec.get('edition') or '').strip()
            candidate_group = (rec.get('candidate_group') or '').strip()
            if not candidate_group:
                norm_loc = self.normalize_name(location)
                candidate_group = f"{date}|{norm_loc}" if norm_loc else f"{date}|row"
                rec['candidate_group'] = candidate_group
            key = candidate_group
            if key not in record_group_map:
                record_group_map[key] = {
                    'location': location,
                    'edition': edition,
                    'candidate_group': candidate_group,
                    'records': []
                }
                record_groups.append(record_group_map[key])
            record_group_map[key]['records'].append(rec)

        group_states = []
        for group in record_groups:
            group['records'].sort(
                key=lambda r: int(str(r.get('candidate_rank', '')).strip())
                if str(r.get('candidate_rank', '')).strip().isdigit() else 9999
            )
            norm_loc = self.normalize_name(group['location'])
            group_states.append({
                'location': group['location'],
                'edition': group['edition'],
                'candidate_group': group['candidate_group'],
                'norm_loc': norm_loc,
                'records': group['records'],
                'next_index': 0,
                'done': False
            })
        return group_states

    def process_all_dates(self, date_range: Optional[Tuple[datetime.date, datetime.date]] = None):
        """Process date ranges in CSV into mosaicked GeoTIFFs, optionally limited by start date."""
        self.log("\n=== Starting Chart Processing ===")

        # Get all locations from CSV (not shapefiles)
        all_locations = set()
        for date, records in self.dole_data.items():
            for rec in records:
                norm_loc = self.normalize_name(rec.get('location', ''))
                if norm_loc:
                    all_locations.add(norm_loc)

        all_locations = sorted(all_locations)

        # Count how many locations have at least one row with a cutline
        locs_with_cutline = set()
        for records in self.dole_data.values():
            for rec in records:
                if (rec.get('cutline') or '').strip() or (rec.get('cutline_wkt') or '').strip():
                    norm_loc = self.normalize_name(rec.get('location', ''))
                    if norm_loc:
                        locs_with_cutline.add(norm_loc)
        self.log(f"Found {len(all_locations)} locations from CSV "
                 f"({len(locs_with_cutline)} with cutlines).")

        # Build processing date list (optionally filtered)
        sorted_dates = sorted(self.dole_data.keys(), key=self._date_key_sort_key)
        if date_range:
            start_date, end_date = date_range
            if start_date and end_date and start_date > end_date:
                start_date, end_date = end_date, start_date
            filtered = []
            for date_key in sorted_dates:
                start_str = self.date_key_map.get(date_key, (date_key, None))[0]
                date_obj = self._date_from_str(start_str)
                if not date_obj:
                    continue
                if start_date <= date_obj <= end_date:
                    filtered.append(date_key)
            sorted_dates = filtered

            if not sorted_dates:
                self.log("No dates found in the requested range. Nothing to process.")
                return

            self.log(f"Limiting processing to {len(sorted_dates)} date ranges ({start_date} to {end_date})")

        # === PREPARATION PHASE: Download all missing files upfront ===
        self.log("\n=== Preparing: Downloading missing files ===")
        self._download_missing_files(allowed_dates=set(sorted_dates))

        # Track all warped VRTs per location-date
        # Rebuild from existing temp files to support resume
        vrt_library = self._rebuild_vrt_library(all_locations)

        # Process each date range (earliest to latest)
        total_dates = len(sorted_dates)

        # GeoTIFF progress/ETA tracking (read by the geotiff progress callback)
        self.geotiff_total_planned = total_dates
        self.geotiff_completed = 0
        self.geotiff_times = []

        chart_backlog: List[str] = []

        for date_idx, date in enumerate(sorted_dates, 1):
            self.log(f"\n[{date_idx}/{total_dates}] Processing range: {date}")

            temp_dir = self.temp_dir / date
            temp_dir.mkdir(parents=True, exist_ok=True)

            output_tiff = self.output_dir / f"{date}.tif"

            # Per-chart full-sheet pmtiles (durable chart URIs). Runs BEFORE the
            # mosaic resume-skip so already-mosaicked dates still backfill chart
            # artifacts; its own resume check skips valid existing artifacts.
            if self.chart_pmtiles_dir:
                if self.charts_only:
                    # Deferred to one bulk pool after the loop — per-date pools
                    # starve on single-chart dates (see emit_chart_pmtiles_bulk).
                    chart_backlog.append(date)
                else:
                    try:
                        self.emit_chart_pmtiles_for_date(date, self.dole_data[date])
                    except Exception as e:
                        self.log(f"  ✗ Chart pmtiles pass failed for {date}: {e}")

            # --charts-only: chart artifacts are the whole job; never touch
            # mosaics (a backfill run must not regenerate the published set).
            if self.charts_only:
                continue

            # Resume: skip dates whose final mosaic GeoTIFF already exists
            if output_tiff.exists() and output_tiff.stat().st_size > 0:
                self.log(f"  ✓ GeoTIFF already exists - skipping {output_tiff.name}")
                self.geotiff_completed += 1
                continue

            records = self.dole_data[date]

            # Group records by candidate_group so early/master overlap rows are alternatives.
            group_states = self._build_group_states(date, records)

            # Track warped outputs selected per location for this date
            temp_warped_by_location = defaultdict(list)

            # Execute warp jobs in parallel, with fallback to duplicate rows on failure
            if group_states:
                requested_warp_workers = getattr(self, 'parallel_warp', 0)
                if requested_warp_workers and requested_warp_workers > 0:
                    warp_worker_upper_bound = max(1, min(requested_warp_workers, cpu_count))
                else:
                    warp_worker_upper_bound = max(2, cpu_count - 2)
                    if IS_APPLE_SILICON:
                        # Keep some headroom for system + upload threads on M-series SoCs.
                        warp_worker_upper_bound = min(warp_worker_upper_bound, 6)

                warp_worker_target = warp_worker_upper_bound
                warp_round_rate_ema = None
                warp_mem_per_worker_mb = 1200 if getattr(self, 'warp_output', 'tif').lower() == 'vrt' else 900
                if getattr(self, 'warp_multithread', True):
                    warp_mem_per_worker_mb += 256

                round_idx = 0
                while True:
                    warp_jobs = []
                    attempt_map = {}
                    made_progress = False

                    for state in group_states:
                        if state['done'] or state['next_index'] >= len(state['records']):
                            continue

                        rec = state['records'][state['next_index']]
                        location = (rec.get('location') or '').strip()
                        edition = (rec.get('edition') or '').strip()
                        timestamp = rec.get('wayback_ts')
                        filename = rec.get('filename', '')  # Get filename from CSV

                        attempt_num = state['next_index'] + 1
                        attempt_total = len(state['records'])
                        attempt_label = f" (option {attempt_num}/{attempt_total})" if attempt_total > 1 else ""

                        # Prefer per-row GCP context when available; fallback to
                        # the row's cutline shapefile for pre-georeferenced sources.
                        gcp_context = self._build_gcp_warp_context(rec)
                        shp_path = None
                        if not gcp_context:
                            shp_path = self._row_shapefile(rec)
                            if not shp_path and not dole_v2.cutline_is_none(rec):
                                # This row cannot warp; try the next alternate
                                # like every other per-row failure does. Marking
                                # the whole group done here made the mosaic pass
                                # disagree with the chart pass, which does move
                                # on to the next alternate (2026-09-08 audit).
                                self.log(
                                    f"    {location} (edition {edition}){attempt_label}: "
                                    "no valid GCP context and no cutline shapefile"
                                )
                                state['next_index'] += 1
                                made_progress = True
                                if state['next_index'] < len(state['records']):
                                    self.log(f"    {location} (edition {edition}): trying next duplicate option")
                                else:
                                    self.log(
                                        f"    ✗ {location} (edition {edition}): all "
                                        f"{len(state['records'])} option(s) exhausted - "
                                        f"location will be missing from {date}"
                                    )
                                continue

                        # Find source files (use filename from CSV if available)
                        download_link = rec.get('download_link', '')
                        found_files = self.find_files(location, edition, timestamp, filename, download_link)
                        if not found_files:
                            self.log(
                                f"    {location} (edition {edition}){attempt_label}: No source files found [CSV: {filename if filename else 'no match'}]"
                            )
                            state['next_index'] += 1
                            made_progress = True
                            if state['next_index'] < len(state['records']):
                                self.log(f"    {location} (edition {edition}): trying next duplicate option")
                            else:
                                self.log(
                                    f"    ✗ {location} (edition {edition}): all "
                                    f"{len(state['records'])} option(s) exhausted - "
                                    f"location will be missing from {date}"
                                )
                            continue

                        self.log(f"    {location} (edition {edition}){attempt_label}: {filename if filename else 'pattern match'}")

                        attempt_id = (state['candidate_group'], state['next_index'])
                        attempt_map[attempt_id] = state

                        # Prepare warp jobs for this record attempt
                        found_files = self._guard_container_members(rec, location, found_files, shp_path, gcp_context)
                        for src_file_info in found_files:
                            jobs = self._prepare_warp_job(
                                src_file_info,
                                location,
                                edition,
                                shp_path,
                                temp_dir,
                                date,
                                record=rec,
                            )
                            for job in jobs:
                                job['attempt_id'] = attempt_id
                            warp_jobs.extend(jobs)

                    if not warp_jobs:
                        if made_progress:
                            continue
                        break

                    round_idx += 1
                    warp_mem_snapshot = _get_memory_snapshot_mb(
                        default_available_mb=8192 if IS_APPLE_SILICON else 4096,
                        default_total_mb=16384 if IS_APPLE_SILICON else 8192
                    )
                    warp_reserve_mb = _recommended_free_ram_floor_mb(warp_mem_snapshot["total_mb"])
                    warp_mem_budget_mb = max(0, warp_mem_snapshot["available_mb"] - warp_reserve_mb)
                    warp_memory_cap = max(
                        1,
                        min(
                            warp_worker_upper_bound,
                            (warp_mem_budget_mb // warp_mem_per_worker_mb) if warp_mem_budget_mb > 0 else 1
                        )
                    )
                    current_warp_workers = max(
                        1,
                        min(warp_worker_target, warp_memory_cap, len(warp_jobs))
                    )
                    if current_warp_workers != warp_worker_target:
                        self.log(
                            f"  ↺ Autotune warp: workers {warp_worker_target}->{current_warp_workers} "
                            f"(free={warp_mem_snapshot['available_mb']}MB, floor={warp_reserve_mb}MB)"
                        )
                    warp_worker_target = current_warp_workers
                    _configure_gdal_for_phase('warp', workers=current_warp_workers)
                    self.log(
                        f"  Processing {len(warp_jobs)} warp jobs with {current_warp_workers} parallel workers "
                        f"(round {round_idx}, free RAM {warp_mem_snapshot['available_mb']}MB)..."
                    )
                    round_start = time.time()
                    results = []

                    with ThreadPoolExecutor(max_workers=current_warp_workers) as executor:
                        futures = {executor.submit(self._warp_worker, job): job for job in warp_jobs}

                        for future in as_completed(futures):
                            try:
                                result = future.result()
                                results.append(result)
                            except Exception as e:
                                self.log(f"    Error in parallel warp: {e}")

                    round_elapsed = max(0.001, time.time() - round_start)
                    round_successes = sum(1 for result in results if result.get('success'))
                    round_rate = round_successes / round_elapsed

                    if warp_round_rate_ema is None:
                        warp_round_rate_ema = round_rate
                    else:
                        if round_successes == 0 and warp_worker_target > 1:
                            next_workers = max(1, warp_worker_target - 1)
                            self.log(
                                f"  ↺ Autotune warp: workers {warp_worker_target}->{next_workers} "
                                f"(no successes in round {round_idx})"
                            )
                            warp_worker_target = next_workers
                        elif round_rate < (warp_round_rate_ema * 0.75) and warp_worker_target > 1:
                            next_workers = max(1, warp_worker_target - 1)
                            self.log(
                                f"  ↺ Autotune warp: workers {warp_worker_target}->{next_workers} "
                                f"(throughput drop to {round_rate:.3f} jobs/s)"
                            )
                            warp_worker_target = next_workers
                        elif (
                            round_rate >= (warp_round_rate_ema * 1.05)
                            and warp_worker_target < warp_worker_upper_bound
                            and len(warp_jobs) > warp_worker_target
                        ):
                            projected_workers = warp_worker_target + 1
                            projected_need_mb = warp_reserve_mb + (projected_workers * warp_mem_per_worker_mb)
                            if warp_mem_snapshot["available_mb"] >= projected_need_mb:
                                self.log(
                                    f"  ↺ Autotune warp: workers {warp_worker_target}->{projected_workers} "
                                    f"(throughput stable at {round_rate:.3f} jobs/s)"
                                )
                                warp_worker_target = projected_workers

                        warp_round_rate_ema = (warp_round_rate_ema * 0.7) + (round_rate * 0.3)

                    # Group results by attempt (validate output files)
                    outputs_by_attempt = defaultdict(list)
                    for result in results:
                        if result['success'] and result['output_tiff']:
                            output_file = result['output_tiff']
                            if output_file.exists() and output_file.stat().st_size > 1024:
                                if self._is_world_width_warp(output_file):
                                    self.log(f"      Warning: Skipping pathological full-world warp: {output_file.name}")
                                    continue
                                outputs_by_attempt[result.get('attempt_id')].append(output_file)
                            else:
                                self.log(f"      Warning: Skipping invalid warped file: {output_file.name}")

                    # Apply results and schedule fallback attempts as needed
                    for attempt_id, state in attempt_map.items():
                        attempt_outputs = outputs_by_attempt.get(attempt_id, [])
                        if attempt_outputs:
                            temp_warped_by_location[state['norm_loc']].extend(attempt_outputs)
                            state['done'] = True
                        else:
                            state['next_index'] += 1
                            made_progress = True
                            if state['next_index'] < len(state['records']):
                                self.log(
                                    f"    {state['location']} (edition {state['edition']}): warp failed; trying next duplicate option"
                                )
                            else:
                                self.log(
                                    f"    ✗ {state['location']} (edition {state['edition']}): all "
                                    f"{len(state['records'])} option(s) exhausted - "
                                    f"location will be missing from {date}"
                                )

                # Register warped outputs directly for mosaic (no per-location VRT combining)
                location_count = 0
                for norm_loc, temp_warped in temp_warped_by_location.items():
                    if not temp_warped:
                        continue
                    location_count += 1
                    if len(temp_warped) > 1:
                        self.log(f"      Using {len(temp_warped)} warped files for {norm_loc}")
                    else:
                        self.log(f"      Single file, using directly")

                    existing = vrt_library.get(norm_loc, {}).get(date, [])
                    if isinstance(existing, list):
                        combined = list(existing)
                    elif existing:
                        combined = [existing]
                    else:
                        combined = []

                    combined.extend(temp_warped)

                    # De-duplicate while preserving order
                    seen = set()
                    deduped = []
                    for p in combined:
                        key = str(p)
                        if key in seen:
                            continue
                        seen.add(key)
                        deduped.append(p)

                    vrt_library[norm_loc][date] = deduped

                if temp_warped_by_location:
                    self.log(f"  Processed {location_count} locations with data")
                else:
                    self.log(f"  No valid locations found with source files")
            else:
                self.log(f"  No valid locations found with source files")

            # Build mosaic inputs from exact date range matches only.
            # Validate every source with the full readability probe: restored temp
            # VRTs from prior runs can reference source rasters that no longer exist
            # (e.g. a renamed rawtiffs dir), which opens fine but explodes with
            # IReadBlock errors mid-mosaic. _is_reusable_output force-reads the
            # bottom strip so those (and near-world-width warps) are caught here.
            # Deterministic input order: sorted locations, then sorted file
            # names within a location. gdalwarp composites last-source-wins,
            # so half-sheet seams and same-location overlaps must not follow
            # thread completion order (they did, via as_completed).
            # Chart types stack by scale: WAC at the bottom, then sectionals,
            # TAC on top (dole_v2.CHART_TYPE_LAYER; type = location suffix).
            loc_layer = {loc: dole_v2.CHART_TYPE_LAYER[dole_v2.location_chart_type(loc.replace('_', ' '))]
                         for loc in all_locations}
            mosaic_sources = []
            for location in sorted(all_locations, key=lambda loc: (loc_layer[loc], loc)):
                entries = vrt_library.get(location, {}).get(date)
                if not entries:
                    continue
                candidates = entries if isinstance(entries, list) else [entries]
                candidates = sorted(candidates, key=lambda p: p.name)
                for entry in candidates:
                    if not self._is_reusable_output(entry):
                        self.log(f"      Warning: Skipping stale/unreadable mosaic source: {entry.name}")
                        # Remove the broken temp so future runs re-warp instead of re-probing
                        try:
                            entry.unlink()
                        except OSError:
                            pass
                        continue
                    mosaic_sources.append(entry)

            # Mosaic the per-chart VRTs directly into the final GeoTIFF (no mosaic VRT)
            if mosaic_sources:
                self.log(f"  Mosaicking {len(mosaic_sources)} sources -> {output_tiff.name}...")

                ok, elapsed = self.create_mosaic_geotiff(mosaic_sources, output_tiff, compress=self.geotiff_compress)
                if ok:
                    self.geotiff_completed += 1
                    if elapsed:
                        self.geotiff_times.append(elapsed)
                    self.log(f"  ✓✓✓ {date.upper()} GEOTIFF COMPLETE")
                else:
                    self.log(f"  ✗ Mosaic GeoTIFF creation failed")
                    # A mosaic read failure usually means a corrupt warp temp.
                    # Remove any input that no longer passes the full-read
                    # probe so the next --resume re-warps it instead of
                    # replaying the same multi-hour failure.
                    for src in mosaic_sources:
                        if src.suffix.lower() == '.tif' and not self._is_reusable_output(src):
                            self.log(f"    ↻ removing unreadable warp temp {src.name} so resume re-warps it")
                            try:
                                src.unlink(missing_ok=True)
                            except OSError:
                                pass
            else:
                self.log(f"  Skipping {date} - no data available")

        if chart_backlog:
            self.emit_chart_pmtiles_bulk(chart_backlog)

        if self.gcp_refused:
            self.log(f"\n✗ {len(self.gcp_refused)} catalog row(s) refused: corner GCPs fail the fit check "
                     f"(fix the corners, or rerun with --allow-gcp-misfit; list: dole_v2.py check-gcps):")
            for fname, location, date, reasons in self.gcp_refused:
                self.log(f"    {date}  {location}  {fname}  - {reasons[0]}")

        if self.chart_collisions:
            self.log(f"\n✗ {len(self.chart_collisions)} chart group(s) NOT published: two source files "
                     f"resolved to one chart key (half rule could not tell them apart):")
            for date_key, location, uri_name, fname in self.chart_collisions:
                self.log(f"    {date_key}  {location}  {uri_name}  <- {fname}")

        self.log("\n=== Processing Complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="FAA Chart Slicer - Warp, cut, and mosaic sectional charts into GeoTIFFs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s
  %(prog)s -s /path/to/charts -o /path/to/output -c master_dole_combined.csv -b shapefiles
        """
    )

    parser.add_argument(
        "-s", "--source",
        type=Path,
        default=Path("/Volumes/projects/rawtiffs"),
        help="Source directory containing TIFF/ZIP files (default: /Volumes/projects/rawtiffs)"
    )

    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("/Volumes/drive/sync"),
        help="Output directory for mosaicked GeoTIFFs (one {date}.tif per date) (default: /Volumes/drive/sync)"
    )

    parser.add_argument(
        "-c", "--csv",
        type=Path,
        default=Path("/Users/ryanhemenway/archive.aero/master_dole_v2.csv"),
        help="Master Dole CSV file, v2 schema (default: /Users/ryanhemenway/archive.aero/master_dole_v2.csv)"
    )

    parser.add_argument(
        "-b", "--shapefiles",
        type=Path,
        default=Path("/Users/ryanhemenway/archive.aero/shapefiles"),
        help="Directory containing shapefiles (default: /Users/ryanhemenway/archive.aero/shapefiles)"
    )

    parser.add_argument(
        "-t", "--temp-dir",
        type=Path,
        default=Path("/Volumes/projects/.temp"),
        help="Temporary directory for intermediate files (default: /Volumes/projects/.temp)"
    )

    parser.add_argument(
        "-r", "--resample",
        type=str,
        choices=['lanczos', 'cubic', 'cubicspline', 'bilinear', 'nearest'],
        default='lanczos',
        help="Resampling kernel for every warp, per-chart and mosaic (default: lanczos). "
             "'nearest' is faster but stair-steps text and lines at full zoom"
    )

    parser.add_argument(
        "--warp-output",
        type=str,
        choices=['tif', 'vrt'],
        default='tif',
        help="Intermediate warp output format. 'tif' (default) materializes each cutline warp so the "
             "parallel workers do the pixel reprojection concurrently, then the mosaic just composites. "
             "'vrt' keeps them virtual (tiny writes) but defers all warp compute into the single mosaic "
             "step, which is largely serial. Try both to compare on your data."
    )

    parser.add_argument(
        "--clip-projwin",
        type=float,
        nargs=4,
        metavar=('ULX', 'ULY', 'LRX', 'LRY'),
        default=None,
        help="Optional projWin window (in target CRS) applied when writing the GeoTIFF. "
             "Order: ULX ULY LRX LRY. Example for CONUS approx: --clip-projwin -13914936 6446276 -7347086 2753408"
    )

    parser.add_argument(
        "--compression",
        type=str,
        choices=['LZW', 'DEFLATE', 'NONE'],
        default='LZW',
        help="Mosaic GeoTIFF compression (default: LZW). LZW and DEFLATE are both readable by "
             "geotiff2pmtiles; DEFLATE adds PREDICTOR=2 + ZLEVEL=1. NONE writes uncompressed. "
             "ZSTD is intentionally omitted - geotiff2pmtiles' TIFF reader cannot decode it."
    )

    parser.add_argument(
        "--num-threads",
        type=str,
        default='ALL_CPUS',
        help="GTiff NUM_THREADS creation option for GeoTIFF writing (default: ALL_CPUS)"
    )

    parser.add_argument(
        "--parallel-warp",
        type=int,
        default=0,
        help="Number of parallel warp jobs (default: auto; Apple Silicon auto mode caps at 6 for better perf/watt)"
    )

    parser.add_argument(
        "--warp-multithread",
        action="store_true",
        help="Enable GDAL internal multithreading inside each warp job (off by default on Apple Silicon)"
    )

    parser.add_argument(
        "--download-delay",
        type=float,
        default=8.0,
        help="Seconds to wait between downloads to avoid rate limiting (default: 8.0, try 12.0-20.0 if hitting connection errors)"
    )

    parser.add_argument(
        "--chart-pmtiles",
        type=Path,
        default=None,
        metavar="DIR",
        help="Also emit one full-sheet PMTiles per winning chart into DIR/<slug>/<date>[-half].pmtiles "
             "(local mirror; publish with scripts/publish_chart_pmtiles.py to R2 sectionals/chart/... "
             "extension-less). Convention: /Volumes/drive/pmtiles_charts"
    )

    parser.add_argument(
        "--geotiff2pmtiles-bin",
        type=Path,
        default=None,
        metavar="PATH",
        help="Use this g2p executable without updating (offline/reproducible runs). "
             "Default with --chart-pmtiles: fetch upstream main once at startup and build with native WebP."
    )

    parser.add_argument(
        "--chart-temp",
        type=Path,
        default=None,
        metavar="DIR",
        help="Scratch dir for full-sheet chart warps (default: <temp-dir sibling> .temp_chartfull). "
             "Must NOT be inside --temp-dir: the mosaic resume globs those dirs for sources."
    )

    parser.add_argument(
        "--chart-manifest",
        type=Path,
        default=None,
        metavar="PATH",
        help="JSONL manifest of emitted chart pmtiles (default: <repo>/worklists/data/chart_pmtiles/manifest.jsonl)"
    )

    parser.add_argument(
        "--allow-gcp-misfit",
        action="store_true",
        help="Slice catalog rows whose corner GCPs fail the plausibility check (aspect off by >10%%, "
             "mirror order, or >5 km corner residual; see `dole_v2.py check-gcps`) instead of refusing them"
    )

    parser.add_argument(
        "--keep-chart-temp",
        action="store_true",
        help="Keep full-sheet warp GeoTIFFs after pmtiles conversion (default: delete on success)"
    )

    parser.add_argument(
        "--charts-only",
        action="store_true",
        help="With --chart-pmtiles: emit per-chart pmtiles only, skip all mosaic work "
             "(backfill mode — never rebuilds the published mosaic set)"
    )

    parser.add_argument(
        "-y", "--yes",
        action="store_true",
        help="Skip the 'Proceed with processing?' prompt (non-interactive)"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all dates without prompting (non-interactive; mutually exclusive with --start-date/--end-date)"
    )

    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Start of date range to process (use with --end-date for a one-line non-interactive run)"
    )

    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="End of date range to process (use with --start-date)"
    )

    args = parser.parse_args()

    # Validate paths
    if not args.source.exists():
        print(f"ERROR: Source directory not found: {args.source}")
        sys.exit(1)

    if not args.csv.exists():
        print(f"ERROR: CSV file not found: {args.csv}")
        sys.exit(1)

    if not args.shapefiles.exists():
        print(f"ERROR: Shapefiles directory not found: {args.shapefiles}")
        sys.exit(1)

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)

    # Create temp directory
    args.temp_dir.mkdir(parents=True, exist_ok=True)

    # Process
    slicer = ChartSlicer(args.source, args.output, args.csv, args.shapefiles,
                         preview_mode=False, download_delay=args.download_delay,
                         temp_dir=args.temp_dir)
    slicer.warp_output = args.warp_output
    slicer.clip_projwin = tuple(args.clip_projwin) if args.clip_projwin else None
    slicer.parallel_warp = args.parallel_warp
    if args.warp_multithread:
        slicer.warp_multithread = True

    # GeoTIFF output settings
    slicer.num_threads = args.num_threads
    slicer.geotiff_compress = (args.compression or 'LZW').strip().upper()

    # Per-chart full-sheet pmtiles emission
    if args.chart_pmtiles:
        chart_temp = args.chart_temp or args.temp_dir.parent / (args.temp_dir.name + '_chartfull')
        chart_temp = Path(str(chart_temp))
        # The mosaic resume rebuilds its source library by globbing under
        # temp-dir; a full-sheet tif in there would leak collars into mosaics.
        try:
            chart_temp.resolve().relative_to(args.temp_dir.resolve())
            print(f"ERROR: --chart-temp {chart_temp} must not be inside --temp-dir {args.temp_dir}.")
            sys.exit(1)
        except ValueError:
            pass
        try:
            slicer.geotiff2pmtiles_bin = (
                args.geotiff2pmtiles_bin.expanduser().resolve()
                if args.geotiff2pmtiles_bin else ensure_geotiff2pmtiles()
            )
        except (RuntimeError, OSError) as exc:
            print(f"ERROR: Could not prepare geotiff2pmtiles: {exc}")
            sys.exit(1)
        if (not slicer.geotiff2pmtiles_bin.is_file()
                or not os.access(slicer.geotiff2pmtiles_bin, os.X_OK)):
            print(f"ERROR: geotiff2pmtiles binary not found at {slicer.geotiff2pmtiles_bin} "
                  "or is not executable (required for --chart-pmtiles).")
            sys.exit(1)
        args.chart_pmtiles.mkdir(parents=True, exist_ok=True)
        chart_temp.mkdir(parents=True, exist_ok=True)
        slicer.chart_pmtiles_dir = args.chart_pmtiles
        slicer.chart_temp_dir = chart_temp
        slicer.chart_manifest_path = args.chart_manifest or (
            Path(__file__).resolve().parent.parent / "worklists" / "data" / "chart_pmtiles" / "manifest.jsonl")
        slicer.keep_chart_temp = args.keep_chart_temp
        slicer.charts_only = args.charts_only
        print(f"Chart pmtiles: mirror={args.chart_pmtiles} temp={chart_temp} "
              f"manifest={slicer.chart_manifest_path}")
    elif args.charts_only:
        print("ERROR: --charts-only requires --chart-pmtiles.")
        sys.exit(1)

    # Map resampling algorithm
    resample_map = {
        'lanczos': gdal.GRA_Lanczos,
        'nearest': gdal.GRA_NearestNeighbour,
        'bilinear': gdal.GRA_Bilinear,
        'cubic': gdal.GRA_Cubic,
        'cubicspline': gdal.GRA_CubicSpline
    }
    slicer.resample_alg = resample_map[args.resample]
    slicer.allow_gcp_misfit = args.allow_gcp_misfit

    slicer.load_dole_data()

    # Build indexes for O(1) lookups (after loading CSV data)
    slicer._build_source_index()
    slicer._build_shapefile_index()

    # During review phase, disable downloads (don't try to validate by downloading)
    # This prevents rate limiting during the review report generation
    slicer.preview_mode = True

    # Validate non-interactive date-range args early (before the slow review pass)
    if args.all and (args.start_date or args.end_date):
        print("ERROR: --all cannot be combined with --start-date/--end-date.")
        sys.exit(1)
    if bool(args.start_date) != bool(args.end_date):
        print("ERROR: --start-date and --end-date must be provided together.")
        sys.exit(1)

    cli_date_range = None  # None = unresolved; sentinel handled below
    if args.start_date and args.end_date:
        start_dt = slicer._date_from_str(args.start_date)
        end_dt = slicer._date_from_str(args.end_date)
        if not start_dt or not end_dt:
            print("ERROR: --start-date/--end-date must be valid YYYY-MM-DD dates.")
            sys.exit(1)
        if start_dt > end_dt:
            start_dt, end_dt = end_dt, start_dt
            print(f"Swapped range to {start_dt} - {end_dt}")
        cli_date_range = (start_dt, end_dt)

    # Generate review report and get user confirmation (without downloading)
    if not slicer.generate_review_report(auto_confirm=args.yes):
        print("Processing cancelled by user.")
        sys.exit(0)

    def _prompt_date_range() -> Optional[Tuple[datetime.date, datetime.date]]:
        while True:
            choice = input("Process all dates or a range? (all/range): ").strip().lower()
            if choice in {"all", "a", ""}:
                return None
            if choice in {"range", "r"}:
                start_str = input("Start date (YYYY-MM-DD): ").strip()
                end_str = input("End date (YYYY-MM-DD): ").strip()
                start_dt = slicer._date_from_str(start_str)
                end_dt = slicer._date_from_str(end_str)
                if not start_dt or not end_dt:
                    print("Please enter valid dates in YYYY-MM-DD format.")
                    continue
                if start_dt > end_dt:
                    start_dt, end_dt = end_dt, start_dt
                    print(f"Swapped range to {start_dt} - {end_dt}")
                return (start_dt, end_dt)
            print("Please enter 'all' or 'range'.")

    # Now enable downloads for actual processing
    slicer.preview_mode = False
    # Resolve date range non-interactively when CLI args supplied; else prompt.
    if args.all:
        date_range = None
    elif cli_date_range is not None:
        date_range = cli_date_range
    else:
        date_range = _prompt_date_range()
    slicer.process_all_dates(date_range=date_range)


if __name__ == '__main__':
    main()
