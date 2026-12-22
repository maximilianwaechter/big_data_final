# ================================================
# Philadelphia Police Complaint + Crime Analysis
# Big Data Final Project
# ================================================
# Purpose:
# 1. Download Philadelphia police district, census tract, complaint,
#    and complaint demographic data
# 2. Allocate tract populations to police districts using areal allocation
# 3. Calculate district-level complaint rates and disparity indicators
# 4. Pull crime incidents, classify as violent/nonviolent, and allocate
#    counts to districts and PSAs
# 5. Export GeoJSON + CSV for an interactive web dashboard (district + PSA)
# 6. Create supporting static figures for the report
# 7. Build building centroids with nearby crime counts from
#    Philadelphia building footprints
# ================================================

import os
import shutil
import re
import json
import math
import zipfile
import urllib.parse
import urllib.request
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# Optional deps for the heat raster step. Imported lazily so the script
# still runs if these are not installed (the heat step will be skipped).
try:
    import rasterio  # noqa: F401
    from rasterio.warp import calculate_default_transform, reproject, Resampling  # noqa: F401
    _HAS_RASTERIO = True
except Exception:
    _HAS_RASTERIO = False

# Planetary Computer STAC client for fetching real Landsat surface
# temperature scenes. If unavailable, the heat step stops with
# an error, because temperatures are never estimated.
try:
    from pystac_client import Client as _PCClient  # noqa: F401
    import planetary_computer as _PC  # noqa: F401
    _HAS_PC = True
except Exception:
    _HAS_PC = False


# ------------------------------------------------
# USER SETTINGS
# ------------------------------------------------
# To update the project, change these two lines and run the script again.
CRIME_YEAR = 2025
LANDSAT_SCENE = "LC08_L2SP_014032_20250704_02_T1"

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKING_DIR = os.environ.get("PROJECT_BUILD_DIR", os.path.join(REPO_DIR, "build"))   # downloads and intermediate files

DATA_URLS = {
    "police_stations": "https://services.arcgis.com/fLeGjb7u4uXqeF9q/arcgis/rest/services/PPD_Districts_HQ/FeatureServer/0/query?outFields=*&where=1%3D1&f=geojson",
    "police_districts": "https://hub.arcgis.com/api/v3/datasets/62ec63afb8824a15953399b1fa819df2_0/downloads/data?format=shp&spatialRefId=3857&where=1%3D1",
    "census_tracts": "https://hub.arcgis.com/api/v3/datasets/20332a074f0446b3b3190ba9d68b863e_0/downloads/data?format=shp&spatialRefId=3857&where=1%3D1",
    "police_psa": "https://services.arcgis.com/fLeGjb7u4uXqeF9q/arcgis/rest/services/Boundaries_PSA/FeatureServer/0/query?outFields=*&where=1%3D1&f=geojson",
    "complaints": "https://phl.carto.com/api/v2/sql?q=SELECT+*+FROM+ppd_complaints&filename=ppd_complaints&format=csv&skipfields=cartodb_id,the_geom,the_geom_webmercator",
    "complaint_demographics": "https://phl.carto.com/api/v2/sql?q=SELECT+*+FROM+ppd_complainant_demographics&filename=ppd_complainant_demographics&format=csv&skipfields=cartodb_id,the_geom,the_geom_webmercator",
    "crime_incidents": (
        "https://phl.carto.com/api/v2/sql?filename=incidents_part1_part2&format=csv&q="
        + urllib.parse.quote_plus(
            "SELECT objectid, dispatch_date, hour, text_general_code, point_x, point_y "
            "FROM incidents_part1_part2 "
            f"WHERE dispatch_date >= '{CRIME_YEAR}-01-01' "
            f"AND dispatch_date <= '{CRIME_YEAR}-12-31'"
        )
    ),
}

OUTPUT_DIR = "output"
WEB_DIR = "web"


# ------------------------------------------------
# SETUP
# ------------------------------------------------
def setup_project():
    os.makedirs(WORKING_DIR, exist_ok=True)
    os.chdir(WORKING_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(WEB_DIR, exist_ok=True)
    print(f"Working directory set to: {os.getcwd()}")


# ------------------------------------------------
# HELPER: Download one file
# ------------------------------------------------
def download_data(urls_dict):
    """
    Downloads shapefiles, CSV files, and GeoJSON files.
    Returns a dictionary of local file paths or URLs.
    """
    print("\nDOWNLOADING DATA")
    downloaded_files = {}

    for name, url in urls_dict.items():
        print(f"\nDownloading {name}...")

        try:
            if name in ("police_psa", "police_stations"):
                downloaded_files[name] = url
                print(f"  Using {name} service/GeoJSON URL directly: {url}")
                continue

            if "format=shp" in url:
                zip_path = f"{name}.zip"

                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req) as response, open(zip_path, "wb") as out_file:
                    out_file.write(response.read())

                extract_folder = name
                os.makedirs(extract_folder, exist_ok=True)

                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(extract_folder)

                shp_path = None
                for root, dirs, files in os.walk(extract_folder):
                    for file in files:
                        if file.endswith(".shp"):
                            shp_path = os.path.join(root, file)
                            break
                    if shp_path:
                        break

                if shp_path is None:
                    raise FileNotFoundError(f"No .shp file found in extracted folder for {name}")

                downloaded_files[name] = shp_path
                print(f"  Saved shapefile: {shp_path}")

            elif "f=geojson" in url:
                geojson_path = f"{name}.geojson"
                urllib.request.urlretrieve(url, geojson_path)
                downloaded_files[name] = geojson_path
                print(f"  Saved GeoJSON: {geojson_path}")

            elif "format=csv" in url or url.endswith(".csv"):
                csv_path = f"{name}.csv"
                urllib.request.urlretrieve(url, csv_path)
                downloaded_files[name] = csv_path
                print(f"  Saved CSV: {csv_path}")

        except Exception as e:
            print(f"ERROR downloading {name}: {e}")
            return None

    print(f"\nDownload complete: {len(downloaded_files)} datasets ready.")
    return downloaded_files


# ------------------------------------------------
# HELPER: standardize district ids
# ------------------------------------------------
def standardize_district_code(value):
    if pd.isna(value):
        return np.nan

    s = str(value).strip()

    if s == "" or s.lower() in ["na", "n/a", "none", "null", "<na>"]:
        return np.nan

    digits = re.sub(r"\D", "", s)

    if digits == "":
        return np.nan

    if len(digits) > 2:
        if digits.endswith("00"):
            digits = str(int(digits) // 100)
        else:
            digits = digits[-2:]

    return str(int(digits)).zfill(2)


# ------------------------------------------------
# HELPER: choose column by candidate list
# ------------------------------------------------
def find_column(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    for col in columns:
        col_l = col.lower()
        for cand in candidates:
            if cand.lower() in col_l:
                return col
    return None


# ------------------------------------------------
# FUNCTION 1: Spatial analysis - areal allocation to districts
# ------------------------------------------------
def spatial_analysis(districts_shp, tracts_shp):
    """
    Allocates census tract populations to police districts using area-weighted allocation.
    """
    print("\nSTEP 1: SPATIAL ANALYSIS - AREAL ALLOCATION")

    districts = gpd.read_file(districts_shp)
    tracts = gpd.read_file(tracts_shp)

    # The city's file holds one row per tract per census year. Keep only the
    # newest census, otherwise the population is counted twice.
    if "year" in tracts.columns:
        tracts = tracts[tracts["year"] == tracts["year"].max()].copy()
        print(f"Using {int(tracts['year'].max())} census population: {len(tracts)} tracts")

    tracts = tracts.to_crs(districts.crs)

    if "dist_numc" not in districts.columns:
        alt_dist = find_column(districts.columns, ["dist_num", "district", "district_1", "dist"])
        if alt_dist is None:
            raise ValueError("Could not find district code field in district shapefile.")
        districts = districts.rename(columns={alt_dist: "dist_numc"})

    districts["dist_numc"] = districts["dist_numc"].astype(str).str.strip().str.zfill(2)

    pop_columns = [col for col in tracts.columns if col.lower().startswith("count_")]

    pop_mapping = {}
    for col in pop_columns:
        col_lower = col.lower()
        if "all" in col_lower or "race" in col_lower:
            pop_mapping[col] = "Total"
        elif "black" in col_lower or "blac" in col_lower:
            pop_mapping[col] = "Black"
        elif "white" in col_lower or "whit" in col_lower:
            pop_mapping[col] = "White"
        elif "hisp" in col_lower:
            pop_mapping[col] = "Hispanic"
        elif "asia" in col_lower:
            pop_mapping[col] = "Asian"
        elif "mult" in col_lower:
            pop_mapping[col] = "Multiracial"

    if len(pop_mapping) == 0:
        raise ValueError("No usable tract population columns were found.")

    print(f"Population variables found: {pop_mapping}")

    tracts["tract_area"] = tracts.geometry.area

    fragments = gpd.overlay(tracts, districts, how="intersection")
    fragments["frag_area"] = fragments.geometry.area

    for pop_col in pop_mapping.keys():
        if pop_col in fragments.columns:
            fragments[f"{pop_col}_alloc"] = (
                fragments[pop_col] * (fragments["frag_area"] / fragments["tract_area"])
            )

    alloc_cols = [col for col in fragments.columns if col.endswith("_alloc")]
    pop_by_district = fragments.groupby("dist_numc")[alloc_cols].sum().reset_index()

    districts = districts.merge(pop_by_district, on="dist_numc", how="left")

    print(f"Allocated population to {len(districts)} police districts.")
    return districts, pop_mapping


# ------------------------------------------------
# FUNCTION 2: Load PSA geography
# ------------------------------------------------
def load_psa_geography(psa_source, districts_crs):
    """
    Loads police service areas (PSAs) and standardizes key fields.
    Accepts either a local file path or a GeoJSON/REST URL.
    """
    print("\nSTEP 2: LOAD PSA GEOGRAPHY")

    psa = gpd.read_file(psa_source)
    psa = psa.to_crs(districts_crs)

    psa_id_col = find_column(psa.columns, ["psa_num", "psa", "service_area", "area"])
    psa_dist_col = find_column(psa.columns, ["dist_num", "district", "dist"])

    if psa_id_col is None:
        raise ValueError("Could not identify PSA ID field in PSA data.")

    psa = psa.rename(columns={psa_id_col: "psa_id"})

    if psa_dist_col is not None and psa_dist_col != "psa_id":
        psa = psa.rename(columns={psa_dist_col: "dist_numc"})
    else:
        psa["dist_numc"] = np.nan

    psa["psa_id"] = psa["psa_id"].astype(str).str.strip()

    if "dist_numc" in psa.columns:
        psa["dist_numc"] = psa["dist_numc"].apply(standardize_district_code)

    print(f"Loaded {len(psa)} PSA polygons.")
    return psa


# ------------------------------------------------
# FUNCTION 3: Standardize complainant race
# ------------------------------------------------
def standardize_race(value):
    if pd.isna(value):
        return "Unknown"

    v = str(value).strip()
    if v == "" or v.lower() in ["unknown", "unk", "na", "n/a", "none"]:
        return "Unknown"

    v_lower = v.lower()

    if v_lower in ["black", "african american", "african-american"]:
        return "Black"
    elif v_lower in ["white", "caucasian"]:
        return "White"
    elif v_lower in ["asian", "asian/pacific islander", "asian pacific islander"]:
        return "Asian"
    elif v_lower in ["latino", "hispanic", "latino / hispanic", "hispanic/latino"]:
        return "Hispanic"
    else:
        return "Other"


# ------------------------------------------------
# FUNCTION 4: Complaint rates by district (legacy logic restored)
# ------------------------------------------------
def calculate_complaint_rates(districts, complaints_csv, demographics_csv, pop_mapping):
    """
    Calculates:
    - overall complaint rates
    - race-specific rates for Black, White, Asian, Hispanic
    - counts for Other and Unknown
    - complaint type counts and rates
    - disparity metrics using White rate as baseline
    """
    print("\nSTEP 3: CALCULATE DISTRICT COMPLAINT RATES")

    complaints = pd.read_csv(complaints_csv)
    complaint_demog = pd.read_csv(demographics_csv)

    complaints_full = complaints.merge(complaint_demog, on="complaint_id", how="left")

    complaints_full["complainant_race"] = (
        complaints_full.get("complainant_race", pd.Series(index=complaints_full.index))
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )
    complaints_full["complainant_race_clean"] = complaints_full["complainant_race"].apply(standardize_race)

    complaints_full["district_occurrence"] = pd.to_numeric(
        complaints_full["district_occurrence"], errors="coerce"
    )
    complaints_full["district_occurrence"] = (
        (complaints_full["district_occurrence"] / 100)
        .astype("Int64")
        .astype(str)
        .str.zfill(2)
    )

    districts["dist_numc"] = districts["dist_numc"].astype(str).str.strip().str.zfill(2)

    excluded = ["77", "00", "99", "na", "", "<NA>"]
    complaints_full = complaints_full[
        ~complaints_full["district_occurrence"].isin(excluded)
    ].copy()

    if "77" in districts["dist_numc"].values:
        districts = districts[districts["dist_numc"] != "77"].copy()

    valid_districts = set(districts["dist_numc"].unique())
    complaints_full = complaints_full[
        complaints_full["district_occurrence"].isin(valid_districts)
    ].copy()

    print(f"Processed valid complaints: {complaints_full['complaint_id'].nunique():,}")

    total_pop_candidates = [col for col, label in pop_mapping.items() if label == "Total"]
    if len(total_pop_candidates) == 0:
        raise ValueError("Could not identify total population column from census tract data.")
    total_pop_col = total_pop_candidates[0] + "_alloc"

    rate_groups = {}
    for col, label in pop_mapping.items():
        if label in ["Black", "White", "Asian", "Hispanic"]:
            rate_groups[label] = f"{col}_alloc"

    print(f"Rate groups available: {rate_groups}")

    all_complaint_types = []
    if "general_cap_classification" in complaints_full.columns:
        all_complaint_types = sorted(
            complaints_full["general_cap_classification"].dropna().astype(str).unique()
        )

    results = []

    for dist_id in districts["dist_numc"].unique():
        row = {"district_id": dist_id}

        dist_complaints = complaints_full[
            complaints_full["district_occurrence"] == dist_id
        ].copy()

        # A complaint can have several complainants, so count each complaint_id once.
        n_complaints = dist_complaints["complaint_id"].nunique()
        row["total_complaints"] = n_complaints

        dist_data = districts[districts["dist_numc"] == dist_id]
        total_pop = dist_data[total_pop_col].values[0] if len(dist_data) > 0 else 0

        row["total_population"] = round(float(total_pop), 0)
        row["overall_rate_per_1000"] = round(
            (n_complaints / total_pop * 1000) if total_pop > 0 else np.nan, 2
        )

        for race_label, pop_col in rate_groups.items():
            race_complaints = dist_complaints[
                dist_complaints["complainant_race_clean"] == race_label
            ]
            count = race_complaints["complaint_id"].nunique()
            pop = dist_data[pop_col].values[0] if len(dist_data) > 0 and pop_col in dist_data.columns else 0
            rate = (count / pop * 1000) if pop > 0 else np.nan

            row[f"{race_label}_complaints"] = count
            row[f"{race_label}_population"] = round(float(pop), 0) if pd.notnull(pop) else np.nan
            row[f"{race_label}_rate_per_1000"] = round(rate, 2) if pd.notnull(rate) else np.nan

        for extra_group in ["Other", "Unknown"]:
            extra_count = dist_complaints.loc[
                dist_complaints["complainant_race_clean"] == extra_group, "complaint_id"
            ].nunique()
            row[f"{extra_group}_complaints"] = extra_count

        for ctype in all_complaint_types:
            type_count = dist_complaints.loc[
                dist_complaints["general_cap_classification"] == ctype, "complaint_id"
            ].nunique()
            safe_name = (
                str(ctype)
                .replace(" ", "_")
                .replace("/", "_")
                .replace("-", "_")
                .replace(",", "")
                .replace("(", "")
                .replace(")", "")
            )

            row[f"{safe_name}_count"] = type_count
            row[f"{safe_name}_rate_per_1000"] = round(
                (type_count / total_pop * 1000) if total_pop > 0 else np.nan, 2
            ) if total_pop > 0 else np.nan

        results.append(row)

    summary = pd.DataFrame(results)

    if "White_rate_per_1000" in summary.columns:
        summary["black_white_ratio"] = np.where(
            summary["White_rate_per_1000"] > 0,
            summary.get("Black_rate_per_1000", np.nan) / summary["White_rate_per_1000"],
            np.nan
        )
        summary["hispanic_white_ratio"] = np.where(
            summary["White_rate_per_1000"] > 0,
            summary.get("Hispanic_rate_per_1000", np.nan) / summary["White_rate_per_1000"],
            np.nan
        )
        summary["asian_white_ratio"] = np.where(
            summary["White_rate_per_1000"] > 0,
            summary.get("Asian_rate_per_1000", np.nan) / summary["White_rate_per_1000"],
            np.nan
        )

        summary["black_white_flag"] = np.where(
            (summary.get("Black_rate_per_1000", np.nan).notna()) & (summary["White_rate_per_1000"] > 0),
            summary.get("Black_rate_per_1000", 0) > (2 * summary["White_rate_per_1000"]),
            False
        )
        summary["hispanic_white_flag"] = np.where(
            (summary.get("Hispanic_rate_per_1000", np.nan).notna()) & (summary["White_rate_per_1000"] > 0),
            summary.get("Hispanic_rate_per_1000", 0) > (2 * summary["White_rate_per_1000"]),
            False
        )
        summary["asian_white_flag"] = np.where(
            (summary.get("Asian_rate_per_1000", np.nan).notna()) & (summary["White_rate_per_1000"] > 0),
            summary.get("Asian_rate_per_1000", 0) > (2 * summary["White_rate_per_1000"]),
            False
        )

        summary["disparity_flag"] = summary["black_white_flag"]
    else:
        summary["black_white_ratio"] = np.nan
        summary["hispanic_white_ratio"] = np.nan
        summary["asian_white_ratio"] = np.nan
        summary["black_white_flag"] = False
        summary["hispanic_white_flag"] = False
        summary["asian_white_flag"] = False
        summary["disparity_flag"] = False

    summary["high_complaint_flag"] = (
        summary["overall_rate_per_1000"] > summary["overall_rate_per_1000"].median()
    )

    districts_map = districts.merge(
        summary, left_on="dist_numc", right_on="district_id", how="left"
    )

    return districts_map, summary, complaints_full, rate_groups


# ------------------------------------------------
# FUNCTION 5: Build crime points geodataframe
# ------------------------------------------------
def build_crime_geodataframe(crime_csv):
    """
    Builds a crime GeoDataFrame from incident CSV using lon/lat or xy fields.
    Filters to CRIME_YEAR only.
    """
    print("\nSTEP 4: LOAD CRIME INCIDENTS")

    crime = pd.read_csv(crime_csv)
    cols = list(crime.columns)

    date_col = find_column(cols, ["dispatch_date", "dispatch_date_time", "occur_date", "date"])

    if date_col is not None:
        crime[date_col] = pd.to_datetime(crime[date_col], errors="coerce")
        before = len(crime)
        crime = crime[crime[date_col].dt.year == CRIME_YEAR].copy()
        print(f"Filtered to {CRIME_YEAR} incidents: {len(crime):,} of {before:,} rows")

    lon_col = find_column(cols, ["lng", "lon", "longitude", "point_x"])
    lat_col = find_column(cols, ["lat", "latitude", "point_y"])

    if lon_col is None or lat_col is None:
        raise ValueError("Could not find longitude/latitude fields in crime incident CSV.")

    crime[lon_col] = pd.to_numeric(crime[lon_col], errors="coerce")
    crime[lat_col] = pd.to_numeric(crime[lat_col], errors="coerce")

    crime = crime[
        crime[lon_col].notna() & crime[lat_col].notna()
    ].copy()

    crime_gdf = gpd.GeoDataFrame(
        crime,
        geometry=gpd.points_from_xy(crime[lon_col], crime[lat_col]),
        crs="EPSG:4326"
    )

    print(f"Crime incidents with valid coordinates ({CRIME_YEAR}): {len(crime_gdf):,}")
    return crime_gdf


# ------------------------------------------------
# FUNCTION 6: Classify violent vs nonviolent crime
# ------------------------------------------------
def classify_crime_category(row, offense_col):
    """
    Very simple offense classification into violent/nonviolent.
    """
    if offense_col is None or pd.isna(row[offense_col]):
        return "Unknown"

    txt = str(row[offense_col]).lower()

    violent_terms = [
        "homicide", "murder", "rape", "robbery", "aggravated assault",
        "assault", "shooting", "weapon", "kidnapping", "manslaughter"
    ]

    for term in violent_terms:
        if term in txt:
            return "Violent"

    return "Nonviolent"


# ------------------------------------------------
# FUNCTION 7: Spatially assign crime to districts and PSAs
# ------------------------------------------------
def process_crime_data(crime_gdf, districts_gdf, psa_gdf):
    """
    Spatially joins crime incidents to district and PSA polygons,
    then aggregates violent/nonviolent totals.
    """
    print("\nSTEP 5: SPATIALLY ASSIGN CRIME TO DISTRICTS AND PSAS")

    crime_gdf = crime_gdf.to_crs(districts_gdf.crs)

    offense_col = find_column(crime_gdf.columns, [
        "text_general_code", "ucr_general", "offense", "offense_description",
        "dispatch_date_time", "crime_type"
    ])

    if offense_col is not None:
        crime_gdf["crime_category_simple"] = crime_gdf.apply(
            classify_crime_category, axis=1, offense_col=offense_col
        )
    else:
        crime_gdf["crime_category_simple"] = "Unknown"

    district_join = gpd.sjoin(
        crime_gdf,
        districts_gdf[["dist_numc", "geometry"]],
        how="left",
        predicate="within"
    )

    psa_keep = ["psa_id", "geometry"]
    if "dist_numc" in psa_gdf.columns:
        psa_keep.insert(1, "dist_numc")

    psa_join = gpd.sjoin(
        crime_gdf,
        psa_gdf[psa_keep],
        how="left",
        predicate="within"
    )

    district_summary = (
        district_join.groupby("dist_numc")
        .agg(
            total_crime=("crime_category_simple", "size"),
            violent_crime=("crime_category_simple", lambda x: (x == "Violent").sum()),
            nonviolent_crime=("crime_category_simple", lambda x: (x == "Nonviolent").sum()),
            unknown_crime=("crime_category_simple", lambda x: (x == "Unknown").sum())
        )
        .reset_index()
    )

    psa_summary = (
        psa_join.groupby("psa_id")
        .agg(
            total_crime=("crime_category_simple", "size"),
            violent_crime=("crime_category_simple", lambda x: (x == "Violent").sum()),
            nonviolent_crime=("crime_category_simple", lambda x: (x == "Nonviolent").sum()),
            unknown_crime=("crime_category_simple", lambda x: (x == "Unknown").sum())
        )
        .reset_index()
    )

    district_summary["violent_share"] = np.where(
        district_summary["total_crime"] > 0,
        district_summary["violent_crime"] / district_summary["total_crime"],
        np.nan
    )

    psa_summary["violent_share_from_crime"] = np.where(
        psa_summary["total_crime"] > 0,
        psa_summary["violent_crime"] / psa_summary["total_crime"],
        np.nan
    )

    districts_crime = districts_gdf.merge(district_summary, on="dist_numc", how="left")
    psa_crime = psa_gdf.merge(psa_summary, on="psa_id", how="left")

    for col in ["total_crime", "violent_crime", "nonviolent_crime", "unknown_crime"]:
        if col in districts_crime.columns:
            districts_crime[col] = districts_crime[col].fillna(0)
        if col in psa_crime.columns:
            psa_crime[col] = psa_crime[col].fillna(0)

    print("Crime counts assigned to district and PSA geographies.")
    return districts_crime, psa_crime, district_join, psa_join, crime_gdf


# ------------------------------------------------
# FUNCTION 7B: Export building footprints for web
# ------------------------------------------------
def export_building_footprints_for_web(buildings_geojson_path):
    """
    Copies/exports building footprints to web/building_footprints.geojson
    so they can be used later in the HTML/Cesium workflow.
    """
    print("\nSTEP 5B: EXPORT BUILDING FOOTPRINTS FOR WEB")

    buildings = gpd.read_file(buildings_geojson_path).to_crs(epsg=4326)
    out_path = os.path.join(WEB_DIR, "building_footprints.geojson")
    buildings.to_file(out_path, driver="GeoJSON")

    print(f"Saved building footprints GeoJSON: {out_path}")
    return out_path


# ------------------------------------------------
# FUNCTION 7C: Build building centroids with nearby crime counts
# ------------------------------------------------
def build_building_centroids_with_crime(crime_gdf, buildings_geojson_path, radius_m=100):
    """
    Creates building centroid points with crime counts within radius_m meters.
    Saves result to web/building_centroids_<year>_crime.geojson.
    """
    print("\nSTEP 5C: BUILD BUILDING CENTROIDS WITH CRIME COUNTS")

    buildings = gpd.read_file(buildings_geojson_path)

    id_col = find_column(buildings.columns, ["objectid", "bin", "id", "building_id"])
    if id_col is None:
        buildings["building_id"] = buildings.index.astype(str)
    else:
        buildings["building_id"] = buildings[id_col].astype(str)

    target_crs = "EPSG:26918"

    buildings = buildings.to_crs(target_crs)
    crime_local = crime_gdf.to_crs(target_crs)

    centroids = buildings.copy()
    centroids["geometry"] = centroids.geometry.centroid

    centroid_buffers = centroids[["building_id", "geometry"]].copy()
    centroid_buffers["geometry"] = centroid_buffers.geometry.buffer(radius_m)

    joined = gpd.sjoin(
        crime_local,
        centroid_buffers,
        how="inner",
        predicate="within"
    )

    crime_counts = (
        joined.groupby("building_id")
        .size()
        .reset_index(name="crime_nearby")
    )

    centroids = centroids.merge(crime_counts, on="building_id", how="left")
    centroids["crime_nearby"] = centroids["crime_nearby"].fillna(0).astype(int)

    centroids_wgs84 = centroids.to_crs("EPSG:4326")
    centroids_wgs84["lon"] = centroids_wgs84.geometry.x
    centroids_wgs84["lat"] = centroids_wgs84.geometry.y

    keep_cols = ["building_id", "crime_nearby", "lon", "lat", "geometry"]
    centroids_wgs84 = centroids_wgs84[keep_cols]

    out_path = os.path.join(WEB_DIR, f"building_centroids_{CRIME_YEAR}_crime.geojson")
    centroids_wgs84.to_file(out_path, driver="GeoJSON")

    print(f"Saved building centroid GeoJSON: {out_path}")
    return out_path


# ------------------------------------------------
# FUNCTION 8: Combine district outputs
# ------------------------------------------------
def combine_district_outputs(districts_complaints_gdf, districts_crime_gdf):
    """
    Combines district complaint and crime metrics into one GeoDataFrame
    and adds district-level crime rate columns that mirror PSA columns:
    - violent_share_from_crime
    - crime_rate_per_1000
    - violent_crime_rate_per_1000
    - nonviolent_crime_rate_per_1000
    """
    print("\nSTEP 6: COMBINE DISTRICT OUTPUTS")

    merged = districts_complaints_gdf.merge(
        districts_crime_gdf[
            [
                "dist_numc",
                "total_crime",
                "violent_crime",
                "nonviolent_crime",
                "unknown_crime",
                "violent_share"
            ]
        ],
        on="dist_numc",
        how="left"
    )

    merged["violent_share_from_crime"] = merged["violent_share"]

    if "total_population" in merged.columns:
        merged["crime_rate_per_1000"] = np.where(
            merged["total_population"] > 0,
            merged["total_crime"] / merged["total_population"] * 1000,
            np.nan
        )
        merged["violent_crime_rate_per_1000"] = np.where(
            merged["total_population"] > 0,
            merged["violent_crime"] / merged["total_population"] * 1000,
            np.nan
        )
        merged["nonviolent_crime_rate_per_1000"] = np.where(
            merged["total_population"] > 0,
            merged["nonviolent_crime"] / merged["total_population"] * 1000,
            np.nan
        )
    else:
        merged["crime_rate_per_1000"] = np.nan
        merged["violent_crime_rate_per_1000"] = np.nan
        merged["nonviolent_crime_rate_per_1000"] = np.nan

    return merged


# ------------------------------------------------
# FUNCTION 9: Allocate population + complaints to PSAs by area
# ------------------------------------------------
def allocate_complaints_to_psa(districts_dashboard_gdf, psa_gdf):
    """
    Area-weighted allocation of district population and complaint totals to PSAs.
    Assumes population and complaints are uniformly distributed within districts.
    """
    print("\nSTEP 7: ALLOCATE POPULATION & COMPLAINTS TO PSAS (AREAL)")

    psa = psa_gdf.to_crs(districts_dashboard_gdf.crs)

    districts = districts_dashboard_gdf[
        ["dist_numc", "geometry", "total_population", "total_complaints"]
    ].copy()
    districts["district_area"] = districts.geometry.area

    psa_fragments = gpd.overlay(psa, districts, how="intersection")
    psa_fragments["frag_area"] = psa_fragments.geometry.area

    psa_fragments = psa_fragments[psa_fragments["district_area"] > 0].copy()

    psa_fragments["pop_alloc"] = (
        psa_fragments["total_population"] *
        (psa_fragments["frag_area"] / psa_fragments["district_area"])
    )
    psa_fragments["complaints_alloc"] = (
        psa_fragments["total_complaints"] *
        (psa_fragments["frag_area"] / psa_fragments["district_area"])
    )

    psa_alloc = (
        psa_fragments.groupby("psa_id")[["pop_alloc", "complaints_alloc"]]
        .sum()
        .reset_index()
    )

    psa_with_alloc = psa.merge(psa_alloc, on="psa_id", how="left")
    psa_with_alloc[["pop_alloc", "complaints_alloc"]] = psa_with_alloc[
        ["pop_alloc", "complaints_alloc"]
    ].fillna(0)

    psa_with_alloc["complaint_rate_per_1000"] = np.where(
        psa_with_alloc["pop_alloc"] > 0,
        psa_with_alloc["complaints_alloc"] / psa_with_alloc["pop_alloc"] * 1000,
        np.nan
    )

    print("Allocated district population and complaints to PSAs using area weights.")
    return psa_with_alloc


# ------------------------------------------------
# FUNCTION 10: Export dashboard data
# ------------------------------------------------
def export_web_data(districts_dashboard_gdf, psa_dashboard_gdf, district_summary_csv, psa_summary_csv):
    """
    Exports GeoJSON and CSV for interactive district and PSA dashboard views.
    """
    print("\nSTEP 8: EXPORT WEB DATA")

    district_web = districts_dashboard_gdf.copy().to_crs(epsg=4326)
    psa_web = psa_dashboard_gdf.copy().to_crs(epsg=4326)

    district_geojson_path = os.path.join(WEB_DIR, "districts_results.geojson")
    psa_geojson_path = os.path.join(WEB_DIR, "psa_results.geojson")

    district_csv_path = os.path.join(OUTPUT_DIR, "district_summary.csv")
    psa_csv_path = os.path.join(OUTPUT_DIR, "psa_summary.csv")

    district_web.to_file(district_geojson_path, driver="GeoJSON")
    psa_web.to_file(psa_geojson_path, driver="GeoJSON")

    district_summary_csv.to_csv(district_csv_path, index=False)
    psa_summary_csv.to_csv(psa_csv_path, index=False)

    print(f"Saved GeoJSON: {district_geojson_path}")
    print(f"Saved GeoJSON: {psa_geojson_path}")
    print(f"Saved CSV: {district_csv_path}")
    print(f"Saved CSV: {psa_csv_path}")

    return district_geojson_path, psa_geojson_path, district_csv_path, psa_csv_path


# ------------------------------------------------
# FUNCTION 11: Supporting static figures
# ------------------------------------------------
def generate_supporting_maps(districts_dashboard_gdf, psa_dashboard_gdf):
    """
    Creates supporting static maps for the final report.
    """
    print("\nSTEP 9: GENERATE SUPPORTING MAPS")

    if "overall_rate_per_1000" in districts_dashboard_gdf.columns:
        fig, ax = plt.subplots(figsize=(10, 9))
        districts_dashboard_gdf.plot(
            column="overall_rate_per_1000",
            ax=ax,
            legend=True,
            cmap="YlOrBr",
            edgecolor="black",
            linewidth=0.6
        )
        ax.set_title("Overall Complaint Rate per 1,000 Residents", fontsize=15, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "district_complaint_rate.png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    if "violent_crime_rate_per_1000" in districts_dashboard_gdf.columns:
        fig, ax = plt.subplots(figsize=(10, 9))
        districts_dashboard_gdf.plot(
            column="violent_crime_rate_per_1000",
            ax=ax,
            legend=True,
            cmap="Reds",
            edgecolor="black",
            linewidth=0.6,
            missing_kwds={"color": "lightgrey", "label": "No data"}
        )
        ax.set_title("Violent Crime Rate per 1,000 Residents", fontsize=15, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "district_violent_crime_rate.png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    if "violent_share_from_crime" in psa_dashboard_gdf.columns:
        fig, ax = plt.subplots(figsize=(10, 9))
        psa_dashboard_gdf.plot(
            column="violent_share_from_crime",
            ax=ax,
            legend=True,
            cmap="Purples",
            edgecolor="black",
            linewidth=0.4,
            missing_kwds={"color": "lightgrey", "label": "No data"}
        )
        ax.set_title("PSA Violent Crime Share", fontsize=15, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "psa_violent_share.png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    if "disparity_flag" in districts_dashboard_gdf.columns:
        temp = districts_dashboard_gdf.copy()
        temp["disparity_label"] = temp["disparity_flag"].map(
            {True: "Flagged", False: "Not flagged"}
        )

        fig, ax = plt.subplots(figsize=(10, 9))
        temp.plot(
            column="disparity_label",
            ax=ax,
            categorical=True,
            legend=True,
            cmap="RdYlGn_r",
            edgecolor="black",
            linewidth=0.6
        )
        ax.set_title(
            "Districts Flagged for Black-White Complaint Rate Disparity",
            fontsize=15,
            fontweight="bold"
        )
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "district_disparity_flag.png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    print("Supporting maps saved to output/.")


# ------------------------------------------------
# FUNCTION: Export thinned crime points for the web overlay
# ------------------------------------------------
def export_crime_points_for_web(crime_gdf, max_points_per_category=12000):
    """
    Writes three thinned incident point files for the web overlay,
    split by the crime_category_simple field set in process_crime_data:
        web/crime_points_violent_<year>.geojson
        web/crime_points_nonviolent_<year>.geojson
        web/crime_points_<year>.geojson           (combined, kept for backwards compat)

    Each file keeps lon/lat plus a small set of useful fields if present
    (offense category, simplified violent/nonviolent label, dispatch hour).
    Random-samples each category down to max_points_per_category if needed
    so the browser stays responsive.
    """
    print("\nSTEP: EXPORT CRIME POINTS FOR WEB (split violent/nonviolent)")

    if crime_gdf is None or len(crime_gdf) == 0:
        print("  No crime points available, skipping export.")
        return None

    gdf = crime_gdf.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs).lower() not in ("epsg:4326", "wgs84"):
        gdf = gdf.to_crs("EPSG:4326")

    # Pick a clean subset of useful columns if they exist.
    keep_cols = ["geometry"]

    # Detailed offense text (e.g. "Aggravated Assault Firearm")
    cat_col = find_column(list(gdf.columns),
                          ["text_general_code", "ucr_general", "offense_description", "offense"])
    if cat_col is not None:
        gdf = gdf.rename(columns={cat_col: "offense"})
        keep_cols.append("offense")

    # Simplified Violent / Nonviolent / Unknown label produced by
    # classify_crime_category() inside process_crime_data().
    if "crime_category_simple" in gdf.columns:
        gdf = gdf.rename(columns={"crime_category_simple": "category"})
        keep_cols.append("category")
    else:
        gdf["category"] = "Unknown"
        keep_cols.append("category")
        print("  WARNING: crime_category_simple not found - run process_crime_data first.")

    date_col = find_column(list(gdf.columns),
                           ["dispatch_date_time", "dispatch_date", "occur_date", "date"])
    if "hour" in gdf.columns:            # local hour, supplied by the city
        keep_cols.append("hour")
    elif date_col is not None:
        gdf[date_col] = pd.to_datetime(gdf[date_col], errors="coerce")
        gdf["hour"] = gdf[date_col].dt.hour
        keep_cols.append("hour")

    gdf = gdf[[c for c in keep_cols if c in gdf.columns]].copy()

    # Drop anything outside Philly bbox just in case.
    minx, miny, maxx, maxy = -75.30, 39.85, -74.95, 40.15
    gdf["_x"] = gdf.geometry.x
    gdf["_y"] = gdf.geometry.y
    before = len(gdf)
    gdf = gdf[(gdf["_x"] >= minx) & (gdf["_x"] <= maxx) &
              (gdf["_y"] >= miny) & (gdf["_y"] <= maxy)].copy()
    gdf = gdf.drop(columns=["_x", "_y"])
    print(f"  Filtered to Philly bbox: {len(gdf):,} of {before:,} rows")

    paths = {}

    def _write_subset(subset_gdf, label, fname):
        if len(subset_gdf) > max_points_per_category:
            subset_gdf = subset_gdf.sample(
                n=max_points_per_category, random_state=42
            ).copy()
        out_path = os.path.join(WEB_DIR, fname)
        subset_gdf.to_file(out_path, driver="GeoJSON")
        print(f"  {label:<12} {len(subset_gdf):>6,} points -> {out_path}")
        return out_path

    violent_gdf = gdf[gdf["category"] == "Violent"].copy()
    nonviolent_gdf = gdf[gdf["category"] == "Nonviolent"].copy()

    paths["violent"] = _write_subset(
        violent_gdf, "Violent:", f"crime_points_violent_{CRIME_YEAR}.geojson"
    )
    paths["nonviolent"] = _write_subset(
        nonviolent_gdf, "Nonviolent:", f"crime_points_nonviolent_{CRIME_YEAR}.geojson"
    )

    # Combined file (capped at 2x the per-category limit) for any consumer
    # that wants the union without re-merging two files.
    combined = pd.concat([violent_gdf, nonviolent_gdf], ignore_index=True)
    combined_gdf = gpd.GeoDataFrame(combined, geometry="geometry", crs=gdf.crs)
    paths["combined"] = _write_subset(
        combined_gdf, "Combined:",
        f"crime_points_{CRIME_YEAR}.geojson"
    )

    return paths


# ------------------------------------------------
# CONSTANT: Philadelphia Police District station roster
# ------------------------------------------------
# All 21 active PPD district stations, with verified street addresses
# (cross-checked against the official PPD contacts page, Apple Maps,
# Waze, and Facebook listings). Coordinates were geocoded once via
# OpenStreetMap Nominatim using the full street address (intersections
# alone do not geocode reliably). The 25th District shares the building
# at 3901 Whitaker Ave with the 24th, so its marker is offset ~30 m east
# for clickability.
#
# This roster is the SINGLE SOURCE OF TRUTH for police station markers
# on the web map. We deliberately do not fetch from the city's ArcGIS
# feature service anymore because the PPD_Districts_HQ layer was retired
# and the previous fallback produced fake "Station 1...21" centroids.
PPD_STATION_ROSTER = [
    # (district_id, captain, division, address_display, street_address,
    #  phone, email, twitter_url, page_url, lon, lat)
    ("01", "Capt. Kelly Robbins", "South Police Division",
     "24th St. & Wolf St.", "2301 S 24th St, Philadelphia, PA 19145",
     "215-686-3010", "police.co_01@phila.gov",
     "https://x.com/PPD01Dist", "https://www.phillypolice.com/districts/1st-district/",
     -75.18640, 39.92325),
    ("02", "Capt. Andrew DiSanto", "Northeast Police Division",
     "7306 Castor Ave", "7306 Castor Ave, Philadelphia, PA 19152",
     "215-686-3020", "police.co_02@phila.gov",
     "https://x.com/PPD02Dist", "https://www.phillypolice.com/districts/2nd-district/",
     -75.06595, 40.05143),
    ("03", "Capt. George Mullen", "South Police Division",
     "11th St. & Wharton St.", "1100 Wharton St, Philadelphia, PA 19147",
     "215-686-3030", "police.co_03@phila.gov",
     "https://x.com/PPD03Dist", "https://www.phillypolice.com/districts/3rd-district/",
     -75.16274, 39.93326),
    ("05", "Capt. James Kimrey", "Northwest Police Division",
     "Ridge Ave. & Cinnaminson St.", "6666 Ridge Ave, Philadelphia, PA 19128",
     "215-686-3050", "police.co_05@phila.gov",
     "https://x.com/PPD05Dist", "https://www.phillypolice.com/districts/5th-district/",
     -75.22460, 40.03992),
    ("07", "Capt. Steven O'Brien", "Northeast Police Division",
     "Bustleton Ave. & Bowler St.", "9685 Bustleton Ave, Philadelphia, PA 19115",
     "215-686-3070", "police.co_07@phila.gov",
     "https://x.com/PPD07Dist", "https://www.phillypolice.com/districts/7th-district/",
     -75.03473, 40.08801),
    ("08", "Capt. Nicholas Deblasis", "Northeast Police Division",
     "Academy Rd. & Red Lion Rd.", "3100 Red Lion Rd, Philadelphia, PA 19114",
     "215-686-3080", "police.co_08@phila.gov",
     "https://x.com/PPD08Dist", "https://www.phillypolice.com/districts/8th-district/",
     -74.99873, 40.08117),
    ("09", "Capt. David Read", "Central Police Division",
     "401 N. 21st St.", "401 N 21st St, Philadelphia, PA 19103",
     "215-686-3090", "police.co_09@phila.gov",
     "https://x.com/PPD09Dist", "https://www.phillypolice.com/districts/9th-district/",
     -75.17324, 39.96178),
    ("12", "Capt. Matthew Johnson", "Southwest Police Division",
     "65th St. & Woodland Ave.", "6448 Woodland Ave, Philadelphia, PA 19142",
     "215-686-3120", "police.co_12@phila.gov",
     "https://x.com/PPD12Dist", "https://www.phillypolice.com/districts/12th-district/",
     -75.23386, 39.92580),
    ("14", "Capt. Stuart McCoullum", "Northwest Police Division",
     "Haines St. & Germantown Ave.", "43 W Haines St, Philadelphia, PA 19144",
     "215-686-3140", "police.co_14@phila.gov",
     "https://x.com/PPD14Dist", "https://www.phillypolice.com/districts/14th-district/",
     -75.17772, 40.03784),
    ("15", "Capt. Marques Newsome", "Northeast Police Division",
     "Harbison Ave. & Levick St.", "2831 Levick St, Philadelphia, PA 19149",
     "215-686-3150", "police.co_15@phila.gov",
     "https://x.com/PPD15Dist", "https://www.phillypolice.com/districts/15th-district/",
     -75.06414, 40.03241),
    ("16", "Capt. Amina Brown", "Southwest Police Division",
     "39th St. & Lancaster Ave.", "3900 Lancaster Ave, Philadelphia, PA 19104",
     "215-686-3160", "police.co_16@phila.gov",
     "https://x.com/PPD16Dist", "https://www.phillypolice.com/districts/16th-district/",
     -75.20045, 39.96166),
    ("17", "Capt. Kenneth McKinney", "South Police Division",
     "20th St. & Federal St.", "1201 S 20th St, Philadelphia, PA 19146",
     "215-686-3170", "police.co_17@phila.gov",
     "https://x.com/PPD17Dist", "https://www.phillypolice.com/districts/17th-district/",
     -75.17698, 39.93682),
    ("18", "Capt. Joseph Waters", "Southwest Police Division",
     "55th St. & Pine St.", "5510 Pine St, Philadelphia, PA 19143",
     "215-686-3180", "police.co_18@phila.gov",
     "https://x.com/PPD18Dist", "https://www.phillypolice.com/districts/18th-district/",
     -75.23253, 39.95423),
    ("19", "Capt. Lawrence Nuble", "Southwest Police Division",
     "61st St. & Thompson St.", "6100 W Thompson St, Philadelphia, PA 19151",
     "215-686-3190", "police.co_19@phila.gov",
     "https://x.com/PPD19Dist", "https://www.phillypolice.com/districts/19th-district/",
     -75.24019, 39.97141),
    ("22", "Capt. Brian Sprowal", "Central Police Division",
     "17th St. & Montgomery Ave.", "1747 W Montgomery Ave, Philadelphia, PA 19121",
     "215-686-3220", "police.co_22@phila.gov",
     "https://x.com/PPD22Dist", "https://www.phillypolice.com/districts/22nd-district/",
     -75.16345, 39.98106),
    # 24th and 25th Districts share the building at 3901 Whitaker Ave;
    # we represent them as a single combined marker.
    ("24-25", "Capt. Christopher Bullick (24th) / Capt. Stephen Bennis Jr. (25th)",
     "East Police Division",
     "3901 Whitaker Ave. (24th & 25th shared)",
     "3901 Whitaker Ave, Philadelphia, PA 19124",
     "215-686-3240 (24th) / 215-686-3250 (25th)",
     "police.co_24@phila.gov / police.co_25@phila.gov",
     "https://x.com/PPD24Dist", "https://www.phillypolice.com/districts/24th-district/",
     -75.12239, 40.00869),
    ("26", "Capt. Victoria Casale", "East Police Division",
     "E. Girard Ave. & Montgomery Ave.", "615 E Girard Ave, Philadelphia, PA 19125",
     "215-686-3260", "police.co_26@phila.gov",
     "https://x.com/PPD26Dist", "https://www.phillypolice.com/districts/26th-district/",
     -75.13246, 39.96958),
    ("35", "Capt. Walter Burks", "Northwest Police Division",
     "N. Broad St. & Champlost St.", "5960 N Broad St, Philadelphia, PA 19141",
     "215-686-3350", "police.co_35@phila.gov",
     "https://x.com/PPD35Dist", "https://www.phillypolice.com/districts/35th-district/",
     -75.14378, 40.04382),
    ("39", "Capt. Dana Bradley", "Northwest Police Division",
     "22nd St. & Hunting Park Ave.", "2201 W Hunting Park Ave, Philadelphia, PA 19140",
     "215-686-3390", "police.co_39@phila.gov",
     "https://x.com/PPD39Dist", "https://www.phillypolice.com/districts/39th-district/",
     -75.16475, 40.01096),
    ("77", "Capt. Samantha Brown", "Southwest Police Division",
     "8800 Essington Ave. (Airport)", "8800 Essington Ave, Philadelphia, PA 19153",
     "215-937-6918", "police.co_airport@phila.gov",
     None, "https://www.phillypolice.com/districts/77th-district/",
     -75.22148, 39.91427),
]


def _ordinal_suffix(n):
    if 11 <= (n % 100) <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


# ------------------------------------------------
# FUNCTION: Write police station GeoJSON for the web
# ------------------------------------------------
def export_police_stations_for_web(stations_url=None, districts_gdf=None):
    """Writes web/police_stations.geojson from the hardcoded PPD_STATION_ROSTER.

    The `stations_url` and `districts_gdf` arguments are kept for backwards
    compatibility with the call site in main(), but are no longer used.
    """
    print("\nSTEP: EXPORT POLICE STATIONS FOR WEB (hardcoded roster)")

    out_path = os.path.join(WEB_DIR, "police_stations.geojson")
    features = []
    for (did, captain, division, addr_disp, street_addr, phone, email,
         twitter, page, lon, lat) in PPD_STATION_ROSTER:
        if did == "77":
            name = "77th District (Airport)"
        elif did == "24-25":
            name = "24th & 25th Districts HQ"
        else:
            n = int(did)
            name = f"{n}{_ordinal_suffix(n)} District HQ"
        props = {
            "station_name": name,
            "district_id": did,
            "captain": captain,
            "division": division,
            "address": addr_disp,
            "street_address": street_addr,
            "phone": phone,
            "email": email,
            "twitter_url": twitter,
            "page_url": page,
            "geocode_source": "manual_verified",
        }
        features.append({
            "type": "Feature",
            "properties": props,
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
        })

    geojson = {"type": "FeatureCollection", "features": features}
    with open(out_path, "w") as f:
        json.dump(geojson, f, indent=2)
    print(f"  Saved {out_path}  ({len(features)} stations)")
    return out_path


# ------------------------------------------------
# FUNCTION: Build a heat-index raster for the web
# ------------------------------------------------
def load_landsat_surface_temperature(scene_id):
    """
    Reads Landsat Collection 2 Level-2 surface temperature (ST_B10) over
    Philadelphia from Microsoft Planetary Computer at its native 30 m.

    Cloud, cirrus and cloud-shadow pixels are removed using QA_PIXEL.
    Returns (temperature in deg F, transform, crs, scene date).
    Any failure raises an error. Temperatures are never estimated.
    """
    print("\nSTEP: LOAD LANDSAT SURFACE TEMPERATURE")
    if not (_HAS_RASTERIO and _HAS_PC):
        raise RuntimeError("Install rasterio, pystac-client and planetary-computer first.")
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    catalog = _PCClient.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=_PC.sign_inplace,
    )
    item = catalog.get_collection("landsat-c2-l2").get_item(scene_id)
    if item is None:
        raise RuntimeError(f"Landsat scene {scene_id} was not found.")

    bands = {}
    for band in ("lwir11", "qa_pixel"):
        with rasterio.open(item.assets[band].href) as src:
            box = transform_bounds("EPSG:4326", src.crs, -75.29, 39.86, -74.945, 40.15)
            window = from_bounds(*box, transform=src.transform).round_offsets().round_lengths()
            bands[band] = src.read(1, window=window)
            transform, crs = src.window_transform(window), src.crs

    dn, qa = bands["lwir11"], bands["qa_pixel"]
    clear = (dn > 0) & ((qa & 0b11110) == 0)     # dilated cloud, cirrus, cloud, shadow
    temp_f = np.where(clear, (dn * 0.00341802 + 149.0 - 273.15) * 9 / 5 + 32, np.nan)
    print(f"  {scene_id}: {clear.mean():.1%} clear pixels in the city window")
    return temp_f, transform, crs, item.datetime.date().isoformat()


# ------------------------------------------------
# FUNCTION: Build Heat-Vulnerability x Crime hex grid for the web
# ------------------------------------------------
def build_heat_crime_hex_grid_for_web(
    temp_f,
    temp_transform,
    temp_crs,
    scene_date,
    crime_gdf,
    districts_gdf,
    hex_size_m=500,
):
    """
    Builds a flat-top hex grid covering Philly, then for each hex computes:
      - mean Landsat surface temperature (all clear 30 m pixels inside the hex),
      - a Heat-Vulnerability Index (0-100) = percentile rank of mean temp
        across all Philly-overlapping hexes (so 0 = coolest in Philly,
        100 = hottest — a relative urban-heat-exposure score, not raw F),
      - violent / nonviolent / total crime counts for CRIME_YEAR,
      - a crime-density score (total per sq km),
      - heat tier (0/1/2 = low/mid/high) by HVI tercile,
      - crime tier (0/1/2) by share of incidents (busiest hexes holding 50%, next 30%, rest),
      - separate violent/nonviolent crime tiers for the toggle,
      - a 3x3 bivariate class index = heat_tier*3 + crime_tier (0-8).

    Writes web/heat_crime_hexes.geojson with all of those properties so the
    front-end can color hexes directly without re-doing any math.
    """
    print("\nSTEP: BUILD HEAT-VULNERABILITY x CRIME HEX GRID")

    minx, miny, maxx, maxy = -75.280, 39.870, -74.955, 40.140

    # ---- 1. Build flat-top hex grid in EPSG:3857 (meters) ----
    # Using shapely + a simple offset lattice. Flat-top hex with circumradius R:
    #   width  = 2R, height = sqrt(3)*R, horizontal step = 1.5R, vertical step = sqrt(3)*R
    from shapely.geometry import Polygon as ShpPolygon

    R = float(hex_size_m)  # circumradius in meters
    h = math.sqrt(3.0) * R

    # Project Philly bbox to 3857 to get meter bounds
    bbox_gdf = gpd.GeoDataFrame(
        geometry=[ShpPolygon([(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)])],
        crs="EPSG:4326",
    ).to_crs("EPSG:3857")
    mxmin, mymin, mxmax, mymax = bbox_gdf.total_bounds

    hexes = []
    col = 0
    x = mxmin - R
    while x < mxmax + R:
        y_offset = (h / 2.0) if (col % 2 == 1) else 0.0
        y = mymin - h + y_offset
        while y < mymax + h:
            cx, cy = x, y
            verts = [
                (cx + R * math.cos(math.radians(60.0 * k)),
                 cy + R * math.sin(math.radians(60.0 * k)))
                for k in range(6)
            ]
            hexes.append(ShpPolygon(verts))
            y += h
        x += 1.5 * R
        col += 1

    hex_gdf = gpd.GeoDataFrame({"hex_id": range(len(hexes))}, geometry=hexes, crs="EPSG:3857")
    hex_gdf_wgs = hex_gdf.to_crs("EPSG:4326")
    print(f"  Generated {len(hex_gdf)} candidate hexes (R={R} m).")

    # ---- 2. Clip to Philly districts so we don't shade rivers/NJ ----
    if districts_gdf is not None and len(districts_gdf) > 0:
        d = districts_gdf.copy()
        if d.crs is None:
            d = d.set_crs("EPSG:3857")
        d_wgs = d.to_crs("EPSG:4326")
        philly_union = d_wgs.geometry.union_all() if hasattr(d_wgs.geometry, "union_all") else d_wgs.geometry.unary_union
        # Keep hexes whose centroid is inside Philly
        centroids = hex_gdf_wgs.geometry.centroid
        mask = centroids.within(philly_union)
        hex_gdf_wgs = hex_gdf_wgs.loc[mask].reset_index(drop=True)
        hex_gdf_wgs["hex_id"] = range(len(hex_gdf_wgs))
        print(f"  Kept {len(hex_gdf_wgs)} hexes whose centroid lies inside Philly.")

    if len(hex_gdf_wgs) == 0:
        print("  No hexes after clipping; aborting.")
        return None

    # ---- 3. Mean surface temperature of the clear pixels inside each hex ----
    from rasterio.features import rasterize
    hex_utm = hex_gdf_wgs.to_crs(temp_crs)
    zones = rasterize(
        ((g, i + 1) for i, g in enumerate(hex_utm.geometry)),
        out_shape=temp_f.shape, transform=temp_transform, fill=0, dtype="int32",
    )
    ok = (zones > 0) & np.isfinite(temp_f)
    n = len(hex_gdf_wgs) + 1
    pixels = np.bincount(zones[ok], minlength=n)[1:]
    inside = np.bincount(zones[zones > 0], minlength=n)[1:]
    sums = np.bincount(zones[ok], weights=temp_f[ok], minlength=n)[1:]
    mean_temps = np.where(pixels > 0, sums / np.maximum(pixels, 1), np.nan).astype(np.float32)
    clear_share = pixels / inside
    if np.isnan(mean_temps).any():
        raise RuntimeError("Some hexes have no clear Landsat pixels. Choose a clearer scene.")
    print(f"  Lowest share of clear pixels in any hex: {clear_share.min():.0%}")
    hex_gdf_wgs["mean_temp_f"] = mean_temps.round(3)

    # ---- 4. Heat Vulnerability Index = percentile rank within Philly hexes ----
    valid_mask = ~np.isnan(mean_temps)
    valid_temps = mean_temps[valid_mask]
    if valid_temps.size > 0:
        # rank 1..N then map to 0..100
        order = valid_temps.argsort().argsort().astype(np.float32)
        hvi = np.full_like(mean_temps, np.nan, dtype=np.float32)
        hvi[valid_mask] = (order / max(1, valid_temps.size - 1)) * 100.0
    else:
        hvi = np.full_like(mean_temps, np.nan, dtype=np.float32)
    hex_gdf_wgs["heat_vuln_index"] = hvi

    # Heat tier (0/1/2) by terciles of HVI
    if valid_temps.size > 0:
        valid_hvi = hvi[valid_mask]
        sorted_hvi = np.sort(valid_hvi)
        n = sorted_hvi.size
        t1 = sorted_hvi[n // 3]
        t2 = sorted_hvi[(2 * n) // 3]
        heat_tier = np.zeros_like(hvi, dtype=np.int8)
        heat_tier[hvi >= t1] = 1
        heat_tier[hvi >= t2] = 2
        heat_tier[~valid_mask] = 0
        hex_gdf_wgs["heat_tier"] = heat_tier
        hex_gdf_wgs.attrs["heat_tier_cuts"] = (float(t1), float(t2))
        print(f"  HVI tercile cuts: {t1:.1f} / {t2:.1f}")
    else:
        hex_gdf_wgs["heat_tier"] = 0

    # ---- 5. Spatially join crimes to hexes (violent + nonviolent counts) ----
    if crime_gdf is None or len(crime_gdf) == 0:
        hex_gdf_wgs["violent_count"] = 0
        hex_gdf_wgs["nonviolent_count"] = 0
        hex_gdf_wgs["total_count"] = 0
    else:
        cg = crime_gdf.copy()
        if cg.crs is None:
            cg = cg.set_crs("EPSG:4326")
        elif str(cg.crs).lower() not in ("epsg:4326", "wgs84"):
            cg = cg.to_crs("EPSG:4326")
        if "crime_category_simple" not in cg.columns:
            cg["crime_category_simple"] = "Unknown"

        joined = gpd.sjoin(
            cg[["crime_category_simple", "geometry"]],
            hex_gdf_wgs[["hex_id", "geometry"]],
            how="inner",
            predicate="within",
        )

        counts = (
            joined.groupby(["hex_id", "crime_category_simple"])
            .size()
            .unstack(fill_value=0)
        )
        counts = counts.reindex(hex_gdf_wgs["hex_id"], fill_value=0)
        v = counts["Violent"].astype(int) if "Violent" in counts.columns else pd.Series(0, index=counts.index)
        nv = counts["Nonviolent"].astype(int) if "Nonviolent" in counts.columns else pd.Series(0, index=counts.index)
        hex_gdf_wgs["violent_count"] = v.values
        hex_gdf_wgs["nonviolent_count"] = nv.values
        hex_gdf_wgs["total_count"] = (v + nv).values
        print(f"  Joined crimes -> hexes: "
              f"violent total={int(v.sum())}, nonviolent total={int(nv.sum())}.")

    # ---- 6. Crime tiers by share of incidents, for total / violent / nonviolent ----
    # Crime is concentrated in a small share of places, so the tiers follow the incidents:
    #   high = the busiest hexes that together hold half of all incidents,
    #   mid  = the next busiest, up to 80%,
    #   low  = every other hex, including those with no incidents.
    def crime_share_tiers(values, high_share=0.50, mid_share=0.80):
        v = np.asarray(values, dtype=np.int64)
        if v.size == 0 or v.max() == 0:
            return np.zeros(v.shape, dtype=np.int8), (0.0, 0.0)
        busiest_first = np.sort(v)[::-1]
        running = np.cumsum(busiest_first)
        high_cut = busiest_first[np.searchsorted(running, high_share * running[-1])]
        mid_cut = busiest_first[np.searchsorted(running, mid_share * running[-1])]
        # Hexes tied with a cutoff go in the higher tier
        tiers = (v >= mid_cut).astype(np.int8) + (v >= high_cut).astype(np.int8)
        return tiers, (float(mid_cut), float(high_cut))

    total_tier, total_cuts = crime_share_tiers(hex_gdf_wgs["total_count"].values)
    violent_tier, violent_cuts = crime_share_tiers(hex_gdf_wgs["violent_count"].values)
    nonviolent_tier, nonviolent_cuts = crime_share_tiers(hex_gdf_wgs["nonviolent_count"].values)
    hex_gdf_wgs["crime_tier_total"] = total_tier
    hex_gdf_wgs["crime_tier_violent"] = violent_tier
    hex_gdf_wgs["crime_tier_nonviolent"] = nonviolent_tier

    # 3x3 bivariate class for the default (combined) view: heat_tier * 3 + crime_tier_total
    hex_gdf_wgs["biv_class_total"] = (
        hex_gdf_wgs["heat_tier"].astype(int) * 3 + hex_gdf_wgs["crime_tier_total"].astype(int)
    )
    hex_gdf_wgs["biv_class_violent"] = (
        hex_gdf_wgs["heat_tier"].astype(int) * 3 + hex_gdf_wgs["crime_tier_violent"].astype(int)
    )
    hex_gdf_wgs["biv_class_nonviolent"] = (
        hex_gdf_wgs["heat_tier"].astype(int) * 3 + hex_gdf_wgs["crime_tier_nonviolent"].astype(int)
    )

    # ---- 7. Save GeoJSON + side-car metadata ----
    out_path = os.path.join(WEB_DIR, "heat_crime_hexes.geojson")
    keep_cols = [
        "hex_id", "mean_temp_f", "heat_vuln_index", "heat_tier",
        "violent_count", "nonviolent_count", "total_count",
        "crime_tier_total", "crime_tier_violent", "crime_tier_nonviolent",
        "biv_class_total", "biv_class_violent", "biv_class_nonviolent",
        "geometry",
    ]
    hex_gdf_wgs[keep_cols].to_file(out_path, driver="GeoJSON")

    meta = {
        "hex_count": int(len(hex_gdf_wgs)),
        "hex_size_m": float(hex_size_m),
        "heat_source": "landsat_st_b10",
        "heat_scene": LANDSAT_SCENE,
        "heat_date": scene_date,
        "crime_year": CRIME_YEAR,
        "heat_tier_cuts_hvi": list(hex_gdf_wgs.attrs.get("heat_tier_cuts", (33.3, 66.7))),
        "crime_tier_cuts_total": list(total_cuts),
        "crime_tier_cuts_violent": list(violent_cuts),
        "crime_tier_cuts_nonviolent": list(nonviolent_cuts),
        "violent_total": int(hex_gdf_wgs["violent_count"].sum()),
        "nonviolent_total": int(hex_gdf_wgs["nonviolent_count"].sum()),
        "note": (
            "Heat-Vulnerability Index (0-100) = percentile rank of mean Landsat "
            "surface temperature (clear 30 m pixels) across Philly hexes. 0 = coolest area in Philly, "
            "100 = hottest. Heat tiers are thirds of hexes. High crime = busiest hexes holding 50% of "
            "incidents; mid = next 30%; low = the rest. Bivariate class = heat_tier*3 + crime_tier (0-8)."
        ),
    }
    meta_path = os.path.join(WEB_DIR, "heat_crime_hexes_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    bounds_path = os.path.join(WEB_DIR, "heat_index_bounds.json")
    with open(bounds_path, "w") as f:
        json.dump({
            "temp_min_f": round(float(mean_temps.min()), 1),
            "temp_max_f": round(float(mean_temps.max()), 1),
            "source": "landsat_st_b10", "units": "deg_F",
            "note": f"Range of hex mean surface temperature. {LANDSAT_SCENE}, {scene_date}.",
        }, f, indent=2)

    print(f"  Saved {out_path}")
    print(f"  Saved {meta_path}")
    print(f"  Saved {bounds_path}")
    return out_path


# ------------------------------------------------
# Copy finished files to data/ (notebook) and docs/ (live map)
# ------------------------------------------------
def publish_outputs():
    shared = [
        "heat_crime_hexes.geojson", "heat_crime_hexes_meta.json", "heat_index_bounds.json",
        "data_summary.json", "districts_results.geojson", "psa_results.geojson",
        "police_stations.geojson",
    ]
    points = [f"crime_points_{x}{CRIME_YEAR}.geojson" for x in ("", "violent_", "nonviolent_")]
    for name in shared + points:
        shutil.copy(os.path.join(WEB_DIR, name), os.path.join(REPO_DIR, "data", name))
    for name in shared:
        shutil.copy(os.path.join(WEB_DIR, name), os.path.join(REPO_DIR, "docs", name))


# ------------------------------------------------
# MAIN
# ------------------------------------------------
def main():
    print("\n" + "=" * 70)
    print("PHILADELPHIA POLICE COMPLAINT + CRIME ANALYSIS")
    print("BIG DATA FINAL PROJECT VERSION")
    print("=" * 70)

    setup_project()

    data_files = download_data(DATA_URLS)
    if data_files is None:
        print("ERROR: Download failed. Exiting.")
        return

    districts_with_pop, pop_mapping = spatial_analysis(
        data_files["police_districts"],
        data_files["census_tracts"]
    )

    psa_gdf = load_psa_geography(
        data_files["police_psa"],
        districts_with_pop.crs
    )

    districts_complaints_gdf, complaint_summary_df, complaints_full, rate_groups = (
        calculate_complaint_rates(
            districts_with_pop,
            data_files["complaints"],
            data_files["complaint_demographics"],
            pop_mapping
        )
    )

    crime_gdf = build_crime_geodataframe(data_files["crime_incidents"])

    districts_crime_gdf, psa_crime_gdf, district_join_points, psa_join_points, crime_gdf = (
        process_crime_data(
            crime_gdf,
            districts_with_pop,
            psa_gdf
        )
    )

    # Web overlays for the Heat x Crime tab
    export_crime_points_for_web(crime_gdf, max_points_per_category=12000)
    export_police_stations_for_web(
        data_files.get("police_stations"),
        districts_gdf=districts_with_pop
    )
    temp_f, temp_transform, temp_crs, scene_date = load_landsat_surface_temperature(LANDSAT_SCENE)
    build_heat_crime_hex_grid_for_web(
        temp_f=temp_f,
        temp_transform=temp_transform,
        temp_crs=temp_crs,
        scene_date=scene_date,
        crime_gdf=crime_gdf,
        districts_gdf=districts_with_pop,
        hex_size_m=500,
    )

    districts_dashboard_gdf = combine_district_outputs(
        districts_complaints_gdf,
        districts_crime_gdf
    )

    psa_with_complaints = allocate_complaints_to_psa(
        districts_dashboard_gdf,
        psa_crime_gdf
    )

    crime_cols = [
        "psa_id",
        "total_crime",
        "violent_crime",
        "nonviolent_crime",
        "unknown_crime",
        "violent_share_from_crime"
    ]
    psa_with_complaints = psa_with_complaints.merge(
        psa_crime_gdf[crime_cols],
        on="psa_id",
        how="left",
        suffixes=("", "_from_crime")
    )

    for col in ["total_crime", "violent_crime", "nonviolent_crime", "unknown_crime"]:
        if col in psa_with_complaints.columns:
            psa_with_complaints[col] = psa_with_complaints[col].fillna(0)

    psa_with_complaints["crime_rate_per_1000"] = np.where(
        psa_with_complaints["pop_alloc"] > 0,
        psa_with_complaints["total_crime"] / psa_with_complaints["pop_alloc"] * 1000,
        np.nan
    )
    psa_with_complaints["violent_crime_rate_per_1000"] = np.where(
        psa_with_complaints["pop_alloc"] > 0,
        psa_with_complaints["violent_crime"] / psa_with_complaints["pop_alloc"] * 1000,
        np.nan
    )
    psa_with_complaints["nonviolent_crime_rate_per_1000"] = np.where(
        psa_with_complaints["pop_alloc"] > 0,
        psa_with_complaints["nonviolent_crime"] / psa_with_complaints["pop_alloc"] * 1000,
        np.nan
    )

    psa_summary_df = pd.DataFrame(psa_with_complaints.drop(columns="geometry"))
    district_summary_for_csv = districts_dashboard_gdf.drop(columns="geometry")

    export_web_data(
        districts_dashboard_gdf,
        psa_with_complaints,
        district_summary_for_csv,
        psa_summary_df
    )

    generate_supporting_maps(districts_dashboard_gdf, psa_with_complaints)

    dates = pd.to_datetime(complaints_full["date_received"], errors="coerce", utc=True)
    with open(os.path.join(WEB_DIR, "data_summary.json"), "w") as f:
        json.dump({
            "complaints": int(complaints_full["complaint_id"].nunique()),
            "complaints_first": dates.min().date().isoformat(),
            "complaints_last": dates.max().date().isoformat(),
            "crime_year": CRIME_YEAR,
            "incidents_reported": len(pd.read_csv(data_files["crime_incidents"], usecols=["objectid"])),
            "incidents_with_coordinates": len(crime_gdf),
        }, f, indent=2)
    publish_outputs()

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("Main web files created:")
    print("  web/districts_results.geojson")
    print("  web/psa_results.geojson")
    print(f"  web/crime_points_{CRIME_YEAR}.geojson")
    print("  web/police_stations.geojson")
    print("  web/heat_index_bounds.json")
    print("  web/heat_crime_hexes.geojson")
    print("  web/heat_crime_hexes_meta.json")
    print("Summary tables created:")
    print("  output/district_summary.csv")
    print("  output/psa_summary.csv")
    print("Supporting maps created:")
    print("  output/district_complaint_rate.png")
    print("  output/district_violent_crime_rate.png")
    print("  output/psa_violent_share.png")
    print("  output/district_disparity_flag.png")
    print("=" * 70)


if __name__ == "__main__":
    main()