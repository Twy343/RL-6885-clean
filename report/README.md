# When More Validation Selects a Worse Replay Schedule

The [PDF](advance-replay.pdf) has five pages of main text. The references, team statement, derivation, settings and reproduction guide follow on pages 6–8. The numerical release is commit `89c802fb0d4a422a8e6c35410cd7c70f9d94d8b5`.

## Build the paper

The paper uses the [official ICML 2026 style](https://icml.cc/Conferences/2026/AuthorInstructions) in preprint mode. The class-project notice is set in `main.tex`. The five style and bibliography support files come from the [conference archive](https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip). The source includes pre-rendered vector figures, table bodies and a stand-alone bibliography, so building the PDF requires no experiment data.

Run `tectonic main.tex` from this directory (tested with Tectonic 0.17.0). Alternatively, open `main.tex` in a LaTeX project with XeLaTeX and BibTeX. The title block and contribution text share `authors.tex`. Confirm author names, order and individual roles before submission.

## Check the numbers

From the top of the full grading archive, run on a workstation or CPU compute node with Python 3.11.

```bash
python -m pip install -r requirements.txt
python scripts/check.py --figures
python report/evidence.py
```

The checker validates the 86 archived files and reconstructs 98 adjusted comparisons from compressed sampling units. Its plots under `build/check/` are the full study figures. The paper uses a subset of the results. The last command regenerates Figures 2–3 and the numerical rows in Tables 1–4 and 6 under `report/assets/`. Figure 1 is a worked example in `example.tex`. Table 5 records the design in the experiment workers. Recompile after regenerating the assets.

For the full Slurm workflow and data source, see [Reproduction](../docs/reproduction.md). The external UCI archive is only needed for simulating the trace study from scratch. The [experiment guide](../docs/experiments.md) includes two additional interruption studies B and C. Their 23 adjusted comparisons are outside the main paper.

## Map from claims to results

Paths below are relative to `results/`. All filenames in the last column have a `.csv` extension. The worker prefix is `src/report_`. The study A worker is `records.py`, and J reuses H's archived decisions. For each study, `*_primary.csv` lists the adjusted means, lower and upper bounds, ordered halves, confidence levels and direction tests. Other interval tables use pointwise 95% bounds.

| Paper location | Study and directory | Files and selection |
|---|---|---|
| Abstract and Sections 4.2–4.3 | G · `report/` | `length_rules` for `episode,pooled,full` at 16 and 256 tasks. `length_primary` for return changes and fresh margins. `length_scores` for fixed-arm advantages. |
| Table 1 and random-copy control | A · `report/` | `record_rules` for `iid,episode,pooled`, `record_primary` for deployment gains and `record_matching` for `random`. The rule `other` retains the copy and `copy` deletes it. |
| Figure 2A and retention gains | E · `report/` | `size_rates` and `size_primary` for `integrated,pooled`. Rules `zero`, `nine` and `quarter` retain the copy with probabilities 0, 0.09 and 0.25. |
| Figure 2B, Table 6 and Appendix C.1 | A and G · `report/` | `length_predictions`, `length_roots`, `length_matching` and `length_primary`. Regenerate predictions with `REPLAY_STAGE=build/check python src/report_length_model.py predict` after running the checker. |
| Section 4.4, Figure 3 and Table 2 | H · `comparison/` | `h_rules` for `pooled` error rates, `h_scores` for bias and fixed-arm advantage, `h_primary` for the 17 adjusted contrasts. |
| Three-record control | D · `report/` | `overlap_primary` for full minus disjoint scores and disjoint minus full returns. |
| Matched rollout comparison | J · `followup/` | `j_pairs` and `j_primary` for width 256 and four draws. Subtract splitting from exclusion. |
| Table 3 and unrestricted replay | I · `comparison/` | `i_arms`, `i_primary` and `i_choices`. For five-way selection, add `evb_u` and `evb_f` frequencies under `pooled,all`. Timings are in `time_first` and `time_second` in milliseconds per 16 repairs. |
| Table 4 and tie sensitivity | K · `followup/` | `k_primary` for direct within-rule changes, `k_arms` for the held-out advantage, `k_widths` for selections and ties and `k_changes` for split-tie scores. |
| Trace transfer | F · `report/` | `trace_support` for eligible rows, `traffic_rules` for the observed selections and `traffic_primary` for the paired shuffle comparison. |

`iid` denotes uniform demand, `mix` the structured mixture and `hot` the popularity-skewed workload. `pooled` averages the two graph-specific estimates after evaluation. Table captions state where values are multiplied by 1,000. The archive retains unrounded values.
