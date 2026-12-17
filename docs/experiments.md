# Evaluating advance replay

## Task and decision rule

The [simulator](../src/replay_graph.py) has two rooms of 16 cells each and 16 entrances. Each entrance leads with equal probability to one cell in each room. At a cell, the planner can stop for a known payoff or continue. Continuing ends the episode with probability 0.25, moves to a neighbor with probability 0.30 or returns to an entrance with probability 0.45. A **home** link leads to the cell's own entrance. An **away** link follows a random cycle to another entrance. Both graphs have the same incoming counts. The discount factor is 15/16.

![Planning and scoring the same policies from different starts](../figures/01_design.png)

In the selection experiments, each repair begins with values fitted to an old model from 4 or 32 observations per state. The planner knows the changed model and has yet to observe the next start. An interruption occurs uniformly between 24 and 72 backups, inclusive. Two schedules first update all 32 interior states.

- **Gap** orders entrances by increasing absolute difference between the old action values.
- **Forecast** moves the predicted entrance to the front. It uses the successor of the most recent earlier occurrence of the current request and falls back to gap if none exists.

Only cutoffs 33–47 can separate these two policies. Other schedules can revisit states. We compare returns at equal numbers of backups. Scoring and planning costs vary by method.

A panel of validation tasks chooses forecast when the mean forecast-minus-gap score exceeds 10⁻¹¹. We freeze each choice, then evaluate both schedules on independent tasks at the actual next requests. Return sums 16 discounted episode values. If two evaluators select forecast with frequencies q₁ and q₂ and its held-out advantage is Δ, their return difference is **(q₁ − q₂) Δ**. We compute this product on each graph before averaging. Large score errors can have little impact when the evaluators agree or the schedules have similar returns.

## Which record drives the error?

**A · Record identity.** For a history with m matching transitions, compare removing the copied record c with removing another record r. If D(y) is the fixed policies' value difference at start y, the change in mean score is

```text
[D(successor of r) − D(successor of c)] / (m − 1)
```

With fewer than two records both evaluators use a uniform start. Equal successors cancel. Preserving duplicates lets the experiment isolate the effect of record identity.

Under uniform demand, removing the latest copied record reduced forecast selection from 93.2% to 41.4% and increased deployment return by 0.00360 [0.00209, 0.00524]. Copying the second latest or a random record shifted the benefit to removing that record instead. [Figure](../figures/02_identity.png) · [Primary comparisons](../results/report/record_primary.csv)

**E · Controlled retention.** We varied the probability of keeping the copy while holding the restart pool size fixed. Increasing validation from 16 to 256 tasks gained 0.001351 [0.000681, 0.002069] at 0% retention and lost 0.001359 [0.000721, 0.002029] at 25%. These scores average over possible restarts and trajectories. [Figure](../figures/03_retention.png) · [Primary comparisons](../results/report/size_primary.csv)

**G · More tasks or longer histories?** With all records eligible, the probability of restarting at the predicted label fell from 40.98% at 48 warm requests to 7.23% at 1,536. A [model fitted to A](../src/report_length_model.py) predicted opposite rankings on the two graphs at 448 requests. Fresh data confirmed the positive forecast margin away and negative margin at home. With one rollout per request, more tasks hurt at 48 requests. At 1,536 the estimated improvement was +0.000463 [−0.000058, +0.000977], leaving the long-history benefit uncertain. [Predictions](../results/report/length_predictions.csv) · [Observed estimates](../results/report/length_primary.csv)

## When does exclusion help?

The uniform workload draws all entrances independently with equal probability. The mixture equally weights uniform, repeat and hidden-cycle processes. The latter two follow their structured pattern with probability 0.75 and otherwise draw uniformly. Skewed demand draws independently with 70% of requests concentrated on four entrances.

**D · Overlap and demand.** A scheduler used three records to prioritize distinct successors. Replacing its three validation records with disjoint records lowered the validation margin on every workload. It improved deployment by 0.00956 under uniform demand and reduced it by 0.00525 under the mixture and 0.00570 under skew. Popularity alone can make prediction useful. [Figure](../figures/05_demand.png) · [Primary comparisons](../results/report/overlap_primary.csv)

**F · Observed sequences.** We transferred the order of the first 64 events of 1,544 long user-days from the [MSNBC.com dataset](https://doi.org/10.24432/C5390X). Within-row shuffling preserved counts. Forecast's held-out advantage was 0.02191 larger on the observed order, and both deletion rules always selected it on those sequences. Only 0.156% of the archive met the length requirement. Rewards, category mappings and dynamics were simulated. [Primary comparisons](../results/report/traffic_primary.csv)

## Comparisons with other methods

**H · Selectors.** We adapted repeated splitting from [Nie et al.](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5ee7ed60a7e8169012224dec5fe0d27f-Abstract-Conference.html) and Identifiable Bellman Error Selection from [Liu et al.](https://www.ifaamas.org/Proceedings/aamas2026/pdfs/VDEF3989.pdf). Splitting refits the forecast on one subset and evaluates on another. The Bellman method uses independent simulator draws for fitting and scoring a residual estimator. Chronological validation uses the next observed request. A privileged reference knows its distribution.

The table gives the percentage of panels choosing the weaker schedule at 256 tasks, using independent deployment means to identify the better arm on each graph.

| Selector | Uniform | Mixture | Skew |
|---|---:|---:|---:|
| Full reuse | 99.6% | 0.4% | 2.3% |
| Exclude copy | 30.9% | 1.2% | 37.1% |
| Chronological | 35.5% | 0.8% | 33.6% |
| Four splits | 23.8% | 0.0% | 26.2% |
| Bellman error | 89.1% | 10.5% | 14.5% |
| Known distribution | 2.0% | 0.0% | 5.9% |

Exclusion gained 0.005112 over full reuse under uniform demand and lost 0.001519 under skew. The uniform advantage over chronology was inconclusive. [Figure](../figures/h_selectors.png) · [Selection rates](../results/comparison/h_rules.csv) · [Primary comparisons](../results/comparison/h_primary.csv)

**J · Matched rollouts.** A post hoc reanalysis of H gave both exclusion and splitting four draws per request. Under uniform demand, error was 17.2% versus 23.8%. The return difference was +0.000331 [−0.000201, +0.000956]. Neither method had a clear return advantage across workloads. Splitting required extra planning. [Figure](../figures/j_matched.png) · [Paired comparisons](../results/followup/j_primary.csv)

**I · Dynamic priorities.** We compared [prioritized sweeping](https://doi.org/10.1023/A:1022635613229) using the [largest residual](https://cdn.aaai.org/ICAPS/2007/ICAPS07-015.pdf) and [expected value of backup (EVB)](https://doi.org/10.1038/s41593-018-0232-z). EVB weights the gain from an action change by expected discounted visits. Sweeping gained 0.741–0.747 over gap and forecast EVB gained 0.855–0.857 at equal backup counts. Median CPU time per 16 repairs was roughly 1.4 ms for gap, 3.3 ms for sweeping and 20 ms for EVB. The two unrestricted EVB variants produced nearly equal returns. [Figure](../figures/i_schedules.png) · [Returns](../results/comparison/i_arms.csv) · [Timings](../results/comparison/time_first.csv) · [Second timing run](../results/comparison/time_second.csv)

**K · Independent EVB test.** Uniform EVB assumes uniform starts. Forecast EVB places 75% of its mass on the prediction and spreads the rest uniformly. With EVB restricted to ordering entrances after an interior pass, increasing validation from 16 to 256 tasks under uniform demand changed deployment by −0.000141 [−0.000202, −0.000086] with full reuse and +0.000422 [0.000203, 0.000688] with exclusion. These results use direct value scoring. With one rollout, 26.8% of small exclusion panels tied and the sign depended on the tie rule. Unrestricted EVB showed no resolved panel-size effect under uniform demand. [Figure](../figures/k_width.png) · [Primary comparisons](../results/followup/k_primary.csv) · [Ties](../results/followup/k_widths.csv)

## Separate interruption experiment

**B and C** study a planner with an uncertain return graph. At 80 backups, interleaving entrance updates with their first readers beat grouping them between two interior passes by 0.02346 without fees and 0.03175 with rank fees. Under uniform interruption from 32 through 80, the same schedules lost 0.26198 and 0.39107. Advancing writes while preserving the inputs read reduced those losses on fresh layouts. [Figure](../figures/06_interruption.png) · [B](../results/report/prefix_primary.csv) · [C](../results/report/release_primary.csv)

## Interpretation

[Prior work on reuse bias](https://ijcai.org/proceedings/2023/502) addresses importance sampling. Here the overlap changes the distribution of validation starts. Following the emphasis on [selected-policy value](https://proceedings.mlr.press/v149/tang21a.html), we report score error, decisions and held-out returns separately. The measured costs depend on demand, the available schedules and the simulator. The evidence supports checking how validation starts were constructed. It gives no universal advantage to deletion.
