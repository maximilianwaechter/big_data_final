# Heat Vulnerability × Crime in Philadelphia

Final project for Big Data, Spring 2026.
Bivariate spatial analysis combining Landsat 8 land-surface temperature with
2025 Philadelphia Police Department incident records on a hex grid (about 0.4 km² per hex).

## Repository contents

| Path | Purpose |
|---|---|
| `heat_crime_final_project.ipynb` | Final-report notebook (executive summary + 5 project areas + figures + references) |
| `heat_crime_final_project.pdf`   | PDF export of the executed notebook |
| `data/`                          | Processed GeoJSON inputs (hexes, crime points, stations, metadata) |
| `figures/`                       | Static figures exported by the notebook |
| `docs/index.html`                | Interactive Leaflet map (deployed via GitHub Pages) |
| `environment.yml`                | Conda environment spec to reproduce the notebook |

## Main result

The hottest third of Philadelphia had 68% of the mapped 2025 incidents and the coolest third had 5%
(Spearman ρ = 0.77, 968 hexes). Half of all incidents fell in 147 hexes (15% of the city), and 127 of
those were also in the hottest third. This is an association, not evidence that heat causes crime.

## How the map groups are set

* **Heat:** three equal groups of hexes by surface temperature.
* **Crime:** high = the busiest hexes that together hold 50% of incidents, mid = the next 30%, low = the rest.

## December 2026 revision

* Crime data updated from 2024 to 2025. Complaint data now runs from January 2021 to May 2026.
* Heat rebuilt from a real Landsat scene. The first published map used estimated temperatures.
* City outline corrected in the notebook, PDF and figures. It was upside down before.
* Population is no longer counted twice (the city file holds both 2010 and 2020), so crime
  rates per 1,000 residents are about double the earlier ones and complaint rates about 70% higher.
* A complaint with several complainants is counted once.

These results replace the earlier version.

## Live interactive map

👉 **<https://maximilianwaechter.github.io/big_data_final/>**  

Two tabs: a bivariate **Heat × Crime** view (red = hot, blue = high-crime, purple = both)
and **Complaints and crime by area**, which compares police districts and Police Service Areas side by side. Click any of the 20 PPD station markers for
captain, division, address, phone, and email.

## Reproducing the notebook

```bash
conda env create -f environment.yml
conda activate philly-heat-crime
jupyter lab heat_crime_final_project.ipynb
```

Then **Run all** to regenerate every figure.

## Updating the data

Change `CRIME_YEAR` and `LANDSAT_SCENE` at the top of `src/final.py`, run it, then rerun the notebook.
The script writes new files to `data/` and `docs/`.

## Data sources

* **Landsat 8 Collection 2 Level-2, band ST_B10** — Microsoft Planetary Computer
  (scene `LC08_L2SP_014032_20250704_02_T1`)
* **2025 PPD incidents** — OpenDataPhilly (`phl.carto.com`)
* **Complaints against police, 2021 to May 2026** — OpenDataPhilly (`phl.carto.com`)
* **2020 census population by tract** — OpenDataPhilly
* **PPD district stations** — official phillypolice.com pages, geocoded with OpenStreetMap Nominatim
* **City boundary** — OpenDataPhilly
