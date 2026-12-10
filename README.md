# PCE Inflation Explorer

The explorer breaks down U.S. personal consumption expenditures (PCE) inflation by component using monthly data from the Bureau of Economic Analysis (BEA). It supports headline and core PCE, expenditure weights, comparisons between periods, and custom groupings of components.

The explorer is available on [Cloudflare](https://pce-explorer.cloud2718.workers.dev/) and [GitHub Pages](https://ruilov.github.io/pce/) during the migration. The [Cloudflare runbook](docs/cloudflare-migration.md) tracks the remaining cutover and automated refresh setup.

## Run locally

From the repository root, copy the public files to a temporary directory, start a static server, and open [the explorer](http://localhost:8000/index.htm).

```sh
pce_preview_dir=$(mktemp -d)
cp index.htm methodology.html core_non_housing.json \
  NIUnderlyingDetail_U20404_freq-M_year-ALL.csv \
  NIUnderlyingDetail_U20405_freq-M_year-ALL.csv \
  NIUnderlyingDetail_hierarchy.csv "$pce_preview_dir"
python3 -m http.server 8000 --bind 127.0.0.1 --directory "$pce_preview_dir"
```

The checked-in CSVs are enough to run the site. The browser downloads Tabulator and ECharts from a CDN. Copy the files again after editing to preview working changes. Serving a separate directory keeps the local BEA key outside the web root.

To preview the Cloudflare build, run `npm ci` and then `npm exec -- wrangler dev` from the repository root. Wrangler runs the build and checks before serving the site. Open the local URL it prints. The build only needs the checked-in data and the Python standard library.

## Project files

| File | Purpose |
| --- | --- |
| [`index.htm`](index.htm) | Browser app, data loading, calculations, tables, charts, and view state. |
| [`methodology.html`](methodology.html) | Fisher and Shapley decomposition, annualization, and core-mode rules. |
| [`core_non_housing.json`](core_non_housing.json) | Built-in Core Non-Housing view in the same format as an exported view. |
| [`download.py`](download.py) | Downloads the BEA tables and metadata, then builds the hierarchy CSV. |
| `NIUnderlyingDetail_*.csv` | BEA price indexes (2.4.4U), nominal expenditures (2.4.5U), metadata, and the derived hierarchy. |

## Refresh the data manually

Run `download.py` with Python and the requirements in `requirements-refresh.txt`. The script reads `BEA_API_KEY` from the environment, or `bea_api_key.txt` alongside the script. Use `python3 download.py --output-dir /path/to/staging` to write the four CSVs outside the checkout while they are being verified.

Before replacing the checked-in files, run `python3 scripts/validate_refresh.py /path/to/staging YYYY-MM` and build with `python3 scripts/build_site.py --data-dir /path/to/staging`. Spot-check the explorer against the [BEA release](https://www.bea.gov/data/income-saving/personal-income), then review and commit the data changes together. Keep the API key out of the repository.
