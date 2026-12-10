# Rheology study reproduction

This source release contains the numerical workflow and the publicly reproducible manuscript
figures: 1–3, panels 4A/4B and S1–S10. Combined Figure 4 and panels 4C/4D/S11 require private
literature-budget inputs and are excluded. The public command does not offer a full collection.
The [scope and input limits](docs/REPRODUCIBILITY.md) describe what remains to be validated.

The pipeline is:

```text
bootstrap → mandatory tests → GRACE downloads and processing → postseismic and tidal constraints
          → load-model studies → public figure collection
```

Run commands from the repository root. This release has no private Git submodules or paper PDFs.
Scientific [references](docs/REFERENCES.md) identify the source publications and datasets.
`publication.json` records checksums of the exported source files.

## Bootstrap and scientific inputs

```bash
bash scripts/bootstrap.sh --data-parent /absolute/path/to/data-parent
workspace_venv/bin/python scripts/download_frederikse.py
```

Bootstrap provisions Python 3.12.1, the pinned dependencies and five editable libraries. Managed
interpreters support Linux x86_64/aarch64; elsewhere set `WORKSPACE_PYTHON` to Python 3.12.1.
It restores checksum-pinned offline GRACE resources and applies the pinned pymssa patch.
`--runtime-only` is accepted for launcher compatibility; this release installs runtime tools.
Optional `--gmt` requires native GMT >=6.5; default Cartopy figures do not need GMT.

The Frederikse download verifies the original public spreadsheet and ensemble. The exact local
CSV and attribution README still need restoration as explained in the
[gap report](docs/REPRODUCIBILITY.md#frederikse-acquisition-and-the-remaining-input-gap).
Missing inputs fail rather than being replaced with approximate conversions.

## Data locations

Ignored `data_path.txt` stores the absolute **parent** of `common_data`. Numerical threads are
configured in `config/numerical_threads.toml`; worker counts are independent.

| Location | Ownership |
| --- | --- |
| Library data and `scientific_inputs/` | Authoritative inputs, profiles and recipes |
| `workflow_inputs/local/` | Generated machine-specific designs and pinned revisions |
| `common_data/data/scripts/pygfotoolbox/GRACE(-FO)/` | Monthly inputs and GRACE outputs |
| `common_data/data/scripts/alna/` | Love numbers and constraint-fit products |
| `common_data/data/scripts/load_models/` | Prepared load inputs and studies |
| `common_data/figures/scripts/` | Persistent figures by library |
| `common_data_cluster_backup/` | Optional repatriated cluster products |

Both data trees are beneath the configured parent. Fresh calculations write to `common_data`.
The backup tree is an alternative read location for transferred products. Transfer payloads,
completions, manifests and inventories together; an isolated array cannot certify a study.
Rebuild machine-specific designs on the new machine and preserve original checksummed records.

## Tests

After restoring the required offline inputs:

```bash
bash scripts/check.sh --list-tests
bash scripts/check.sh
```

Tests run in dependency order. A failed prerequisite blocks downstream suites. The inventory
matches the source scope: numerical rheology, tidal constraints, GRACE, load processing and the
public renderers. Tests for excluded applications are not shipped. The private development
workspace retains their full coverage. These are behavioral tests, not development lint checks.
Scientific tests require processed GRACE products and are selected separately below.

## GRACE download and processing

Create an Earthdata account and configure credentials privately on the execution machine, either
in `~/.netrc` for `urs.earthdata.nasa.gov` or through `--prompt-credentials` in an interactive run.
Copy the settings example once and edit the run name, worker counts and scheduler limits:

```bash
cp python_scripts/load_workflow.env.example python_scripts/load_workflow.env
bash python_scripts/run_load_workflow.sh grace --pipeline ddk5 --workers 12 --prompt-credentials
sudo bash scripts/protect_monthly_solutions.sh --apply
bash scripts/protect_monthly_solutions.sh --check
bash scripts/check.sh --scientific --grace-stage ddk5
bash python_scripts/run_load_workflow.sh grace --pipeline mssa --workers 12
sudo bash scripts/protect_monthly_solutions.sh --apply
bash scripts/protect_monthly_solutions.sh --check
bash scripts/check.sh --scientific
```

The May 2026 cutoff matches the pinned corrections. DDK5 downloads all four centres, processes and
registers the completed branch. MSSA consumes the registered raw snapshot without redownloading;
matching branch identities are required. Processing creates fresh `pipeline_validation/` runs and
updates `processed/current.json` only after successful verification. Administrator protection
covers retained monthly solutions while future output roots remain writable.

GRACE uses local parallel workers, including inside a SLURM allocation. For batch execution, put
the same foreground command in a site-specific batch script with an explicit `cd` to this checkout.
Request CPUs matching `--workers`, sufficient memory and walltime. Use configured `.netrc`
credentials in batch jobs; do not submit interactive password prompts.

## Postseismic and tidal constraints

```bash
workspace_venv/bin/python python_scripts/run_postseismic_fits.py --workers 12
```

The maintained entry point integrates the tidal attenuation constraints from Benjamin et al.
(2006), exports postseismic equivalent-alpha fits, reuses or computes compatible tidal end members,
fits mantle alpha and refreshes the study defaults. The manuscript mask `__x_` includes Mf, Mm
and 18.6 years and excludes Chandler. The constituent producers are
`integrate_tidal_constraints.py`, `fit_post_seismic.py`, `post_seismic_tidal_end_members.py` and
`fit_tidal_mantle_alpha.py`; their `--help` describes focused execution.

The combined command uses local parallel workers and can run in a SLURM allocation. It has no
native distributed scheduler option. It verifies checksums before publishing defaults and prunes
only its superseded owned tidal/inverse revisions and native case caches after success. Current
CSVs and provenance remain. The updater replaces selected source defaults and the parameter
comparison document; saved designs retain their pinned settings. Run constraints before designs.

## Load-model studies

Keep `LOAD_TEMPLATE` empty in the settings file to prepare inputs from registered GRACE products.
Set a stable `RUN_NAME`, your `SLURM_ACCOUNT` and site resource limits there. The settings file is
sourced after inherited environment variables.

```bash
bash python_scripts/run_load_workflow.sh coarse --backend slurm --runtime-only
bash python_scripts/run_load_workflow.sh reference --grace-solution MSSA \
  --mode monthly --backend slurm --runtime-only
bash python_scripts/run_load_workflow.sh full --backend slurm --runtime-only
```

Coarse provides a bounded full-export production check. The monthly reference supplies dated
fields and maps; full retains scalar ensembles, including UNIFORM cases for S10. ALNA producers
finish before load consumers. Use `--backend parallel --workers N` for local execution. The
[parameter comparison](load_models/docs/PIPELINE_PARAMETERS.html) describes the study axes.

Coarse and reference wait in the calling session. Full submits a scheduler coordinator and returns
a job ID; submission is not completion. Monitor its printed logs and verify completion:

```bash
bash python_scripts/run_load_workflow.sh full --status
```

Designs live under `workflow_inputs/local/pipeline-configs/<RUN_NAME>-<stage>/`. Compatible retries
resume pinned work; `--regenerate` deliberately prepares a replacement for changed settings.
Missing, stale or damaged inputs fail. Intermediate/native-resolution studies are also supported
through the launcher's help; they are not substitutes for complete manuscript parameter coverage.

## Public figure collection

Copy `python_scripts/rheology_figures/collection.json` to
`workflow_inputs/local/paper-collection.json`. Replace every `SET_...` field with completed ALNA,
scalar-study, monthly-reference and centre-product locations from your run. `{common_data}` selects
fresh products; `{transfer}` selects the repatriated backup tree. The reference task pair is read
from the selected saved records; it is not guessed from task ordering.

```bash
bash python_scripts/run_rheology_figures.sh --collection public \
  --collection-config workflow_inputs/local/paper-collection.json \
  --study-name full --reference-model reference
```

This produces 1–3, 4A/4B and S1–S10, their receipts and a merged PDF. It does not read private
budget files or render replacement panels. S10 selects UNIFORM cases; ordinary figures exclude
them. LIA histories and a monthly reference are required for their corresponding figures.
Use `--figures` for one source group, as listed by `--help`.

Defaults replace only owned public working exports under
`common_data/figures/scripts/load_models/rheology_manuscript/public/current/`, with numerical
inputs in the corresponding `data/scripts/` hierarchy. Private full-collection destinations are
separate. Use `--output` and `--data-output` for another persistent destination. The final receipt
records the scope and omitted panels; incomplete rendering does not declare success.
`pdfunite` is needed for the merged collection. Check PNG/PDF layouts, units/signs, dates,
identities and sweep completeness before accepting the reproduction.

## Version and citation

The paper source snapshot is tagged `v4.0.0`; its GitHub Release supplies a source ZIP and SHA-256
checksum. Archive that exact release with Zenodo and cite the resulting version-specific DOI.
The tag fixes the code snapshot; external inputs and execution limits remain documented in the
[reproduction report](docs/REPRODUCIBILITY.md). Later changes on `main` do not alter this tag.

## License

Original code uses GNU GPL version 3; see [LICENSE](LICENSE). [NOTICE](NOTICE) records toolbox and
scientific-data attribution. The code license does not replace third-party data terms.
