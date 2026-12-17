# When more validation makes replay selection worse

A tabular reinforcement learning study of **advance replay**. A planner has time for a limited number of Bellman backups before learning where the next episode starts. Can it use past requests to decide which states to update first?

The planner predicts the next start by copying the successor of a previous request. A common way to validate that strategy is to restart from historical transitions. If the evaluator can draw the same record that supplied the prediction, the strategy can look good even when requests are independent.

## Main result

With 48 past requests and uniform independent demand, increasing validation from 16 to 256 tasks raised the probability of choosing the weaker schedule from **72.6% to 99.6%**. Mean held-out return fell by **0.001683** per 16 requests, with an adjusted interval of [−0.002042, −0.001342]. That is about 0.01% of total return. [Selection rates](results/report/length_rules.csv) · [Adjusted estimates](results/report/length_primary.csv)

![The effect of collecting longer request histories and increasing the number of validation tasks](figures/04_history.png)

Longer histories dilute the influence of the copied record. Excluding it improves selection under uniform demand but can reduce return when requests concentrate on a few entrances. With unrestricted expected-value replay, the effect of increasing validation under uniform demand remains uncertain.

## Explore the evidence

- [ICML-format report](report/advance-replay.pdf) and [guide to the tables and figures](report/README.md) connect the main claims to the archived results.
- [Experimental design and findings](docs/experiments.md) covers the mechanism, competing methods, follow-up tests and limitations.
- [Reproduction guide](docs/reproduction.md) maps studies A–K to source files, sampling units, seeds and commands.
- [Results](results/) contains the paired observations, frozen decisions and tables behind the [figures](figures/).
- [References](references.bib) lists the related methods and data source.

## Verify the results

On a workstation with Python 3.11, run these commands from the repository root in a virtual environment.

```bash
python -m pip install -r requirements.txt
python scripts/check.py --figures
```

The check reconstructs 98 adjusted comparisons and writes figures to `build/check/`. It uses the archived observations and requires no download or GPU. On Columbia Insomnia, submit `sbatch scripts/worker.sbatch` from the repository root.
