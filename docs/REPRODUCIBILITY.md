# Input availability and reproduction limits

## Frederikse acquisition and the remaining input gap

Original Frederikse source payloads are acquired separately. Download the
spreadsheet and ensemble directly from the [original Zenodo deposit][frederikse] using the
[bootstrap acquisition command](../README.md#bootstrap-and-scientific-inputs).

The command verifies SHA-256 against `load_models/load_models/data/manifest.json`, reuses exact
existing files and refuses conflicts. It writes into that library's source-input directory.
The spreadsheet and ensemble are available publicly with the exact pinned file sizes and MD5s;
both downloads have also been checked against the pinned SHA-256 values.

Two additional pinned inputs are **not supplied by that deposit in the required form**:

- `global_basin_timeseries.csv` is a local export of the spreadsheet's Global sheet. Its original
  conversion recipe is absent. A straightforward spreadsheet conversion gives tiny rounding and
  header differences and does not reproduce the required byte checksum. No substitute is used.
- The pinned attribution `README` differs from the current deposit's README. Citation metadata
  alone cannot reproduce those exact bytes.

The download command fails after acquiring the two verified public files if either local input
is absent, and names the missing files. Restore legally obtained exact copies at the manifest paths
for the current release. A fully public pipeline needs a maintained deterministic CSV conversion
and an explicit update of the source inventory/attribution, with numerical comparison against the
current inputs. Until then, bootstrap can install the code, but tests and load preparation requiring
those sources cannot complete from public downloads alone.

[frederikse]: https://zenodo.org/records/3862995

## Other input provisioning

Bootstrap restores the 78 pinned toolbox resources from the two included archive parts. Additional
corrections, their attribution and `source_resources.tsv` remain in the toolbox source tree.
The upstream GitLab/private archive URLs in resource manifests identify provenance; bootstrap uses
the included bytes and does not need those upstream accounts. Raw monthly GRACE downloads still
require Earthdata authentication.

The load library contains its geographic source archive. Original literature-budget digitizations,
calibrated tables and their corresponding comparison panels are excluded. The small derived history
regression fixture remains with its regeneration script; [NOTICE](../NOTICE) records its
CC BY-SA 4.0 attribution. Scientific inputs retain their original terms.

## Scientific and execution limits

- Automated release checks cover components and synthetic integration. Full native calculations
  and independent-machine reproduction are outside those checks. No completed study or figure
  inventory is bundled as a reference result.
- GRACE raw downloads require Earthdata authentication and live provider availability. Pinned
  ancillary corrections support processing through May 2026; later downloads are not automatically
  supported scientific inputs. Full-resolution MSSA accuracy needs scientific assessment.
- Fresh studies use the released code and refreshed fit defaults. They need not equal previously
  generated products whose recipes or source identities differ. Compare pinned recipes as well as
  numerical outputs; do not relabel an earlier collection as a newly computed study.
- The public collection needs the full parameter sweep, its UNIFORM cases, the selected LIA history,
  native processed centre products and the monthly reference pair. A partial transferred scalar
  subset is insufficient. Collection task and product choices must be recorded before freezing.
- Source and runtime hashes bind calculations. Moving between the private workspace and this
  exported tree changes those identities; regenerate studies for strict certified reuse. The
  archival product readers provide separate moved-product interfaces where supported.
- Cartopy may need network access for Natural Earth coastlines if the required assets are absent.
  SLURM accounts, partitions, limits and filesystem semantics must be checked at the target site.
