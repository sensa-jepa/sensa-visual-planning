<h1 align="center">Visual Planning with SenSa<br>on Four H-JEPA Benchmarks</h1>

<p align="center">
  <a href="Sensa-Report.pdf"><b>Technical report</b></a> &nbsp;·&nbsp;
  <a href="CLIENT.md"><b>Run your experiment</b></a> &nbsp;·&nbsp;
  <a href="episodes.csv"><b>Episode data</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/planning_eval.py"><b>H-JEPA evaluator</b></a> &nbsp;·&nbsp;
  <a href="verification/README.md"><b>Verification</b></a>
</p>

<p align="center">Gary Djigo<br><sub>Independent researcher · France</sub></p>

SenSa is a CPU-based controller for goal-conditioned visual planning. On the **200 fixed tasks** from [Figure 6 of H-JEPA](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/docs/RESULTS.md), it reached the goal in **600 of 600 episodes (100%)** across three planning seeds. It reached 573 goals within half the action budget.

The controller compares the current image with a goal image and updates its plan every ten actions. Visual AntMaze also supplies 27 proprioceptive measurements that exclude global position.

**[Run your own experiment](CLIENT.md)** · Start from the [official H-JEPA evaluator](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/planning_eval.py). Edit the simulation on your computer and save your own videos, plots and timing records. Sign in with GitHub CLI to request a live session automatically. No invitation is required.

**[Verify your session offline](CLIENT.md#verify-your-session-offline)** · Check the service signature and replay the recorded actions in your own simulator. Compare the locally measured outcome and the reconstructed observations with the session record.

## Closed-loop results

The published series used one fixed SenSa controller and four environment-specific adapters. We evaluated each of the 50 tasks per environment with three planning seeds. These tasks also informed development. The three seeds measure repeated performance of the same controller. H-JEPA changes the training seed as well as the planning seed.

| Environment | SenSa success rate | By half budget | Median first step | Action budget |
|---|---:|---:|---:|---:|
| Visual AntMaze | 100% (150/150) | 100% (150/150) | 110 | 350 |
| Push-T | 100% (150/150) | 86% (129/150) | 26 | 90 |
| FourRoom Distractors | 100% (150/150) | 100% (150/150) | 60 | 210 |
| OGBench Cube | 100% (150/150) | 96% (144/150) | 10 | 30 |
| **All four** | **100% (600/600)** | **95.5% (573/600)** | — | — |

**[Push-T replication](verification/README.md#push-t-reset-verification)** · SenSa reached 150/150 goals in a separate run with recorded reset draws. [GitHub Actions](https://github.com/sensa-jepa/sensa-visual-planning/actions/runs/51397506823) reproduced all 150 outcomes and all 13,500 post-action images. The table above refers to the original study. [Report, Appendix A](Sensa-Report.pdf#page=4)

The simulator recorded the first successful step and continued through the full action budget. The controller ran on an 8-core x86-64 CPU with 16 hardware threads. Across 102,000 calls it used 277.42 seconds, excluding simulation and rendering. [Table 2 of the report](Sensa-Report.pdf#page=2) gives latency percentiles and processor package energy.

<details>
<summary>Controller latency, memory and energy by environment</summary>

| Environment | Median (ms) | P95 (ms) | P99 (ms) | Peak (MiB) | CPU package (Wh) |
|---|---:|---:|---:|---:|---:|
| Visual AntMaze | 2.437 | 4.896 | 6.387 | 773.6 | 2.596 |
| Push-T | 2.378 | 8.463 | 15.636 | 773.6 | 0.274 |
| FourRoom Distractors | 1.895 | 5.583 | 6.909 | 773.6 | 0.980 |
| OGBench Cube | 4.120 | 8.974 | 9.636 | 1393.6 | 0.832 |

The percentiles cover individual controller calls, including both planning and returning an existing action. Peak memory is the process working set. CPU package energy includes the simulator and concurrent CPU activity during each measurement window.

</details>

<p align="center">
  <a href="Sensa-Report.pdf"><img width="900" src="verification/first-success.png" alt="Cumulative goal attainment for 150 episodes per environment. By half of the action budget, Visual AntMaze and FourRoom each reached 150 goals, Push-T reached 129 and Cube reached 144."></a>
</p>

[Recreate the figure](verification/figure.py) · [Download all episode records](episodes.csv)

## Simulator footage

| Visual AntMaze | Push-T |
|:---:|:---:|
| [![Visual AntMaze replay showing the agent navigating toward the target view](verification/ant.webp)](verification/ant.webp) | [![Push-T replay showing the block and its target pose](verification/pusht.webp)](verification/pusht.webp) |
| **FourRoom Distractors** | **OGBench Cube** |
| [![FourRoom Distractors replay with current and goal views](verification/fourroom.webp)](verification/fourroom.webp) | [![OGBench Cube replay showing the gripper moving the cube toward the goal](verification/cube.webp)](verification/cube.webp) |

[GitHub rendered these four examples](https://github.com/sensa-jepa/sensa-visual-planning/actions/runs/51357661578) from the recorded actions for task 0, base seed 42. Each frame pairs the current observation with its target. The step counter follows the simulator. Playback speed is for display.

## Related research

How does the controller respond when the direct path is blocked? The [SenSa study on PreplayWM](https://github.com/sensa-jepa/sensa-invisible-wall) examines a cube transfer around an invisible wall and reports additional tests under changes in mass, damping and obstacle placement.

## References

- Wancong Zhang, Basile Terver, Michael Rabbat, Yann LeCun and Randall Balestriero (2026). [*H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning*](https://arxiv.org/abs/2610.06805).
- [H-JEPA, Figure 6 evaluation protocol](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/docs/RESULTS.md)
- [H-JEPA evaluation tasks, pinned release](https://huggingface.co/datasets/jepa-world-models/h-jepa/tree/cc05cb8d2aaf9aec0d5364d073c6369ff760b60b/eval_trajs)
- [Technical report and references](Sensa-Report.pdf#page=3) · [Citation metadata](CITATION.cff)

<details>
<summary>Cite this technical report</summary>

```bibtex
@misc{djigo2026sensa,
  author = {Gary Djigo},
  title = {Visual Planning with {SenSa} on Four {H-JEPA} Benchmarks},
  year = {2026},
  month = dec,
  howpublished = {Technical report},
  url = {https://github.com/sensa-jepa/sensa-visual-planning}
}
```

</details>
