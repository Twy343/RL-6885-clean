# Reproducing the experiments

Run commands from the repository root. The reference environment was Python 3.11.5, NumPy 1.26.4 and Matplotlib 3.10.0 on Linux. No study needs a GPU.

## Check the archived observations

On a workstation, install [the dependencies](../requirements.txt) into a Python 3.11 environment. Run `python scripts/check.py` for the numerical checks or `python scripts/check.py --figures` to also render the ten PNGs and three PDFs. On Insomnia, `sbatch scripts/worker.sbatch` runs the latter command on a compute node. Outputs go to `build/check/`. Keep Python assertions enabled.

The [checker](../scripts/check.py) verifies [file hashes](../results/SHA256SUMS), tests the sign and tie conventions against synthetic data and repeats J from H. Three independent calculations then reconstruct the adjusted intervals from archived units. They check exact discrete decisions where available and require absolute numerical error below 10⁻¹². Font rendering can differ across systems.

| Studies | Source | Comparisons | Archived checks |
|---|---|---:|---|
| A–G | [Inventory](../src/report_inventory.py) | 51 | [Results](../results/report/inventory_final.csv) |
| H–I | [Comparisons](../src/report_comparison_audit.py) | 29 | [Results](../results/comparison/comparison_checks.csv) |
| J–K | [Follow-ups](../src/report_followup_audit.py) | 18 | [Results](../results/followup/followup_checks.csv) |

## Study map

Each linked worker defines its layout IDs and design parameters. The final column gives the bootstrap seed. The count after × is the number of tasks per panel or block, except for B and C where it counts interruption cutoffs.

| Study | Worker | Validation or paired units | Deployment | Seed |
|---|---|---:|---:|---:|
| A · Record identity | [records](../src/report_records.py) | 256 × 64 | 256 layouts | 688651 |
| B · Interruption | [prefix](../src/report_prefix.py) | 2,048 × 49 | Same layouts | 688652 |
| C · Earlier updates | [release](../src/report_release.py) | 2,048 × 49 | Same layouts | 688653 |
| D · Overlap | [overlap](../src/report_overlap.py) | 256 × 64 | 256 layouts | 688654 |
| E · Retention | [size](../src/report_size.py) | 128 × 256 | 256 layouts | 688655 |
| F · Request order | [traffic](../src/report_traffic.py) | 32 × 32 | 520 user-days | 688656 |
| G · History length | [length](../src/report_length.py) | 128 × 256 | 256 layouts | 688657 |
| H · Selectors | [h](../src/report_h.py) | 128 × 256 | 256 layouts | 688659 |
| I · Replay priorities | [i](../src/report_i.py) | 128 × 64 | 256 layouts | 688660 |
| J · Matched rollouts | [j](../src/report_j.py) | Reuses H | Reuses H | 688662 |
| K · EVB panel size | [k](../src/report_k.py) | 128 × 256 | 1,024 layouts | 688663 |

The [random stream generator](../src/replay_core.py) combines 688581, a purpose and design indices. The [history model](../src/report_length_model.py) separately resamples A with seed 688658. Nested small panels stay within their parent blocks. The two graphs remain paired. Each study uses 20,000 bootstrap draws of whole validation units and independently resampled deployment units, or whole paired layouts for B and C.

Read `*_primary.csv` for percentile intervals with Bonferroni adjustment within each study. The `passed` column indicates whether the interval supports the tested direction. The studies evolved sequentially, and there is no adjustment across the entire research program. Secondary intervals are pointwise 95%.

- `*_choices.npz` stores validation decisions or block frequencies. The accompanying SHA-256 digest identifies the choices frozen before deployment. `*_return.npz` stores deployment outcomes. B and C store paired curves in `*_units.npz`.
- In A, F and G, `copy` means **remove** the copied transition. In A and F, `other` means remove a different transition. H–K use `exclude` for deletion.
- `iid`, `mix` and `hot` denote uniform, mixed and popularity-skewed demand. `pooled` averages the two graph results.

## Regenerate simulations on Slurm

`bash scripts/reproduce.sh plan` prints the job sequence without submitting anything. The [worker](../scripts/worker.sbatch) uses Insomnia's `short` partition, `edu` account and `anaconda/2023.09` module. Adjust these settings for another cluster. Each worker uses one CPU, 1 GiB and a 5–12 minute limit. The launcher limits arrays to two concurrent tasks.

Full regeneration needs David Heckerman's [MSNBC.com Anonymous Web Data](https://doi.org/10.24432/C5390X), UCI Machine Learning Repository, 1999, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [reader](../src/report_trace.py) checks the ZIP hash and merges `msn-sports` into `sports`. F uses the first 64 category events of eligible rows. The repository contains only aggregate results and numerical analysis units.

Choose shared storage outside the checkout with room for the intermediate arrays. The example uses a sibling directory.

```bash
work="$(dirname "$PWD")/replay-runs"
mkdir -p "$work"
export REPORT_RUN="$work/run-$(date -u +%Y%m%dT%H%M%S)"
export TRACE_ZIP="$REPORT_RUN-msnbc.zip"
curl -fLsS 'https://archive.ics.uci.edu/static/public/133/msnbc+com+anonymous+web+data.zip' -o "$TRACE_ZIP"
echo "c5b8295caef74a6ed592e743c1c92c488e44a1e3c0287ed6940f3778a83df708  $TRACE_ZIP" | sha256sum -c -
bash scripts/reproduce.sh full
```

The launcher requires a new output directory. It submits jobs with success dependencies and records their IDs in `$REPORT_RUN/jobs.txt`. The first run writes to `stage/` and the repeat to `verify/`. Each selection study freezes decisions before independent testing. J deliberately reads the published H archive to preserve the original paired reanalysis. The final jobs reconstruct the intervals and render figures. Inspect `logs/` for failures and `verify/*_audit.csv` for the repeat comparisons.

```bash
jobs=$(cut -d' ' -f1 "$REPORT_RUN/jobs.txt" | paste -sd, -)
sacct -X -j "$jobs" --format=JobID,State,ExitCode,Elapsed
```
