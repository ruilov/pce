# Cloudflare migration and BEA data updates

**Status:** The initial site is deployed to [Cloudflare](https://pce-explorer.cloud2718.workers.dev/) through Wrangler. [GitHub Pages](https://ruilov.github.io/pce/) continues to serve the verified `pages-fallback` commit `5be2729`. Workers Builds still needs the GitHub connection before scheduled releases can go live automatically. A custom domain can be added later.

## Recommendation

Keep `ruilov/pce` as the source for the app and full BEA downloads. Follow the existing F1 hosting pattern with **Cloudflare Workers Builds** publishing an asset-only Worker from a generated `dist/` directory. GitHub Actions will fetch, validate, and commit data on BEA release dates. Cloudflare will build and deploy the resulting Git commit. Each deployment has a version that can be rolled back with its data. Static asset requests are free and unlimited under the documented Workers pricing. [Cloudflare GitHub integration](https://developers.cloudflare.com/workers/ci-cd/builds/git-integration/github-integration/) · [Static assets billing](https://developers.cloudflare.com/workers/static-assets/billing-and-limitations/)

Both Workers Static Assets and Cloudflare Pages cap each file at **25 MiB**. The current uploads exceed that limit, but `index.htm` reads only `SeriesCode`, `TimePeriod`, and `DataValue` from each monthly table. A local projection of the October 2026 datasets measured the following sizes, before HTTP compression. [Workers limits](https://developers.cloudflare.com/workers/platform/limits/#static-assets) · [Pages limits](https://developers.cloudflare.com/pages/platform/limits/#file-size)

| Table | Checked-in CSV | Three-column CSV |
| --- | ---: | ---: |
| 2.4.4U price indexes | 29.10 MiB | 6.47 MiB |
| 2.4.5U nominal expenditures | 28.75 MiB | 6.87 MiB |

The compact files retain every row and the full January 1959 to October 2026 history. Splitting by year would add a manifest and more requests without solving a current size problem. Consider it if cold loads remain slow enough to justify loading older history on demand. R2 is another option if the site later needs to serve the original large files directly.

## Phase 1. Move the site

### 1. Prepare and verify the build locally

Record the baseline commit and the latest common month before publishing. The pre-migration baseline is `0c971c6` with data through October 2026. Use the latest verified committed data if it advances before the migration.

| File | Proposed change |
| --- | --- |
| `scripts/build_site.py` | Build the public site from the checked-in CSVs with Python's standard library. Project the two monthly files to `SeriesCode`, `TimePeriod`, and `DataValue`, using CSV quoting and preserving row order. Copy the hierarchy, preset, and methodology. Fail on missing inputs, empty output, unexpected files, or any asset above 25 MiB. |
| `index.htm`, `methodology.html` | Keep `index.htm` as the source and generate `dist/index.html`. Give the app a build-supplied data directory with the existing repository root as its local default. Keep the three logical CSV names in the snapshot fingerprint so deployment paths do not alter it. Point the built methodology backlink at the site root. Show a visible reload message if the built page cannot load its data. |
| `wrangler.jsonc` | Builds and checks the site before deploying `./dist` to `pce-explorer`. Uses the pinned runtime's compatibility date. Missing assets return 404. |
| `package.json`, `package-lock.json` | Pin Wrangler 4.124.0, matching F1's working version. Add `npm run build` and `npm run check` as the shared entry points. |
| `.gitignore` | Exclude `dist/`, `node_modules/`, `.wrangler/`, and `bea_api_key.txt`. |

Put the price, expenditure, and hierarchy CSVs under one content-hashed `dist/data/` directory. The built HTML references that directory as a unit. Browsers can cache those data URLs and revalidate the HTML and `release.json`. Include the source commit, data digest, latest common month, and the three asset paths in `release.json`. Use the Workers Builds commit SHA in Cloudflare and the checked-out Git SHA for local builds. This makes it possible to verify the live version even when BEA revisions change values without changing the last month. [Cloudflare HTML routing](https://developers.cloudflare.com/workers/static-assets/routing/advanced/html-handling/) · [Cache headers](https://developers.cloudflare.com/workers/static-assets/headers/) · [Version skew](https://developers.cloudflare.com/workers/versions-and-deployments/version-skew/) · [Workers Builds variables](https://developers.cloudflare.com/workers/ci-cd/builds/configuration/#default-variables)

Use these commands to verify the site locally.

```sh
npm ci
npm exec -- wrangler deploy --dry-run
npm exec -- wrangler dev
```

The local gate is an exact comparison of the original and compact series maps and an allowlist check on `dist/`. Smoke-test the built site at the local Wrangler URL in desktop and phone layouts. Compare sample headline and core contribution and weight values, test Compare and drill-down, apply the Core Non-Housing preset, import a pre-migration snapshot, and follow both methodology links. Check that a missing data URL returns a 404 and the app shows a visible error. Confirm the API key, raw CSVs, and downloader are outside the deployment directory.

### 2. Preserve the old site before merging

In `ruilov/pce` → **Settings → Pages**, record the current publishing source and last successful deployment. This setting was not visible through the unauthenticated API check. The public app at both entry points, methodology, preset, hierarchy, and monthly tables were verified byte for byte against `0c971c6`. Create a `pages-fallback` branch from that verified release with its data and assets. Add `.nojekyll` and copy the existing app to `index.html` on that branch so `/pce/` has an explicit entry file. Keep `/pce/index.htm` and `/pce/methodology.html` working. Use the original assets and relative paths so this branch can be restored independently of development on `master`.

If Pages already publishes from an isolated source, keep it there until cutover. If it publishes `master`, select `pages-fallback` at `/ (root)` and verify the existing public root, legacy entry point, data load, and methodology once GitHub reports success. Do this before merging the new root README, which GitHub Pages can otherwise use as its entry page. Record the working fallback commit for rollback. [GitHub Pages publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) · [GitHub Pages entry files](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site)

### 3. Connect Cloudflare and verify the first release

Merge the verified build changes into `master`. In the same Cloudflare account as F1, open **Workers & Pages → `pce-explorer` → Settings → Builds → Connect** on the existing Worker that serves `pce-explorer.cloud2718.workers.dev`. If `ruilov/pce` is absent, add it to the Cloudflare GitHub app's existing repository selection. A connection to the separate `pce` Pages project builds `pce-erj.pages.dev` and does not deploy this Worker. Use these Workers Builds settings. [Cloudflare GitHub integration](https://developers.cloudflare.com/workers/ci-cd/builds/git-integration/github-integration/) · [Workers Builds configuration](https://developers.cloudflare.com/workers/ci-cd/builds/configuration/)

| Setting | Value |
| --- | --- |
| Worker name | `pce-explorer` |
| Repository and production branch | `ruilov/pce`, `master` |
| Root directory | Repository root |
| Build command | Leave blank. Wrangler builds and validates the site using `wrangler.jsonc`. |
| Deploy command | Default `npx wrangler deploy` |
| Build token | Managed by Workers Builds |
| Non-production branch builds | Disabled initially, so `pages-fallback` pushes stay on GitHub Pages |
| Public route | Account `workers.dev` hostname for the initial launch |

Wait for the remote build. Verify that the public `/release.json` reports the expected Git SHA and month, all three versioned data URLs return the expected files, and the root and methodology render over HTTPS. Check that the published site serves the compact asset sizes and revalidates the HTML. Repeat the key browser checks on the public URL, confirm the original Pages site still works, and record the Cloudflare version ID and fallback commit. Workers Builds should be the sole production deploy path, as it is for ordinary F1 pushes.

## Phase 2. Automate releases

**Use BEA's release calendar to schedule the refresh.** The iCalendar feed includes the release time and the reporting month in each *Personal Income and Outlays* event. The schedule has November 2026 data on December 23, 2026 and December 2026 data on January 28, 2027. The reporting month in the event will be the expected month for validation. [BEA calendar feeds](https://www.bea.gov/news/schedule/icalendar) · [Upcoming releases](https://www.bea.gov/news/schedule) · [2027 schedule](https://www.bea.gov/news/schedule/next-year)

1. **Add the release schedule.** Generate exact UTC triggers and their reporting months from BEA's calendar. Start 15 minutes after each release and retry the following day. Accept a scheduled run up to 48 hours late. Recheck the calendar on scheduled release attempts and once a week. The weekly run can also catch a release that moved or was missed in the preceding eight days. Report changes to upcoming dates for schedule regeneration and support a manual reporting-month override. This keeps the 15-minute target without daily polling or an additional scheduling service. [GitHub schedule behavior](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

2. **Prepare and validate the refresh.** Write the full API downloads to a temporary directory, log only safe status details, pace full-history requests, and honor BEA's retry guidance. Compare line sets in the metadata, which defines the hierarchy. Validate observations against each table's own history, including previously reported series and the new month's headline and core inputs. Preserve identical repeated series/month values in row order and reject conflicting repeats. Explicitly check the core identity in the target month. Build the compact site before accepting any download. [BEA API guide](https://apps.bea.gov/api/_pdf/bea_web_service_api_user_guide.pdf)
3. **Test the workflow manually before enabling its schedule.** In GitHub **Settings → Secrets and variables → Actions**, add the `BEA_API_KEY` secret and set `PCE_PUBLIC_ORIGIN` to the verified Cloudflare origin. Leave `PCE_AUTO_REFRESH` unset for now. Run **Refresh BEA data → Run workflow** on `master` with `dry_run` and `force` checked and the currently published month entered. A new release can be published manually by clearing `dry_run`. The publishing job uses `contents: write` and copies only the validated CSVs. Verify that an Actions-authored push triggers Workers Builds. If it does not, store a production branch deploy hook as `CLOUDFLARE_DEPLOY_HOOK` and retest. [Cloudflare deploy hooks](https://developers.cloudflare.com/workers/ci-cd/builds/deploy-hooks/)
4. **Enable the schedule and verify the next release.** Set the repository variable `PCE_AUTO_REFRESH` to `true` once the site and manual dry run are verified. Match the month and data digest in `release.json` and verify all three data files. Record the source SHA for traceability. Later app commits can carry the same data, and a build hook queues the current branch rather than a specific commit. If only deployment failed, check the current branch and retry its verified build without downloading data again. Keep Actions failure notifications enabled. GitHub may disable scheduled workflows in public repos after 60 days without repository activity. [GitHub schedule behavior](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

Run `python3 scripts/bea_release_schedule.py generate` when the calendar audit flags changed dates or the next year's dates become available. Review and commit the generated workflow schedule and `scripts/bea_release_dates.json` together.

## Phase 3. Redirect the old URLs

Use the Cloudflare URL for testing while the Pages fallback remains live. After Phase 2 produces its first successful new release in Cloudflare, update `pages-fallback` so `/pce/`, `/pce/index.htm`, and `/pce/methodology.html` lead to the corresponding Cloudflare pages. Use static redirect pages with visible links as a fallback. Verify those old URLs in a clean browser session, then update the README and GitHub repository website field to the Cloudflare URL. If using a custom hostname for launch, attach and verify it before updating any old links. [Workers Custom Domains](https://developers.cloudflare.com/workers/configuration/routing/custom-domains/)

If the initial Cloudflare launch fails, keep using the verified Pages site. If problems appear after cutover, pause automated runs, restore the last good Cloudflare version, and fix or revert the bad source change before resuming deployments. If necessary, revert the Pages redirect commit to restore the original app. Test that a browser left open across deployment or rollback can recover with a reload. [Cloudflare rollbacks](https://developers.cloudflare.com/workers/versions-and-deployments/rollbacks/)

## Account setup

| When | Access or configuration |
| --- | --- |
| Local testing | Wrangler 4.124.0 is installed in the `f1_companion` checkout. A live `wrangler whoami` check confirmed OAuth authentication, and Wrangler could list deployments for the F1 gateway. Reuse that login for PCE if hosting in the same account. [Wrangler authentication](https://developers.cloudflare.com/workers/wrangler/commands/general/#login) |
| Initial deploy | Check Workers creation permissions and GitHub authority to connect the app and change Pages settings. Grant the existing Cloudflare GitHub app access to `ruilov/pce`. Create the Worker and connect Workers Builds to `master`. Test a PCE-scoped build credential before granting broader permissions on the shared account. [Workers roles](https://developers.cloudflare.com/workers/authorization/workers/) · [Workers Builds configuration](https://developers.cloudflare.com/workers/ci-cd/builds/configuration/) |
| Production hostname | Choose the account's `workers.dev` address or attach an unused custom hostname in an active Cloudflare zone. [Custom Domain requirements](https://developers.cloudflare.com/workers/configuration/routing/custom-domains/#add-a-custom-domain) |
| Scheduled updates | Add the existing `BEA_API_KEY` to GitHub Actions secrets and confirm Actions may write data commits to `master`. If the branch requires pull requests, agree on an automated merge path before enabling unattended publication. The preferred Workers Builds setup needs no Cloudflare API token in GitHub Actions. |

The initial hosting work can proceed on `workers.dev` once the Pages fallback and Cloudflare GitHub access are in place. Only the automated publishing step depends on confirming that the workflow can write to `master`.
