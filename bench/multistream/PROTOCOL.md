# Two-stream timing experiment protocol

Fixed before the second experiment. We test the tradeoff between keeping observations recent and using a consistent pair. The public PushT task, 10 Hz source states, episode split, world-space action labels and CPU behavioral cloning model match the [first study](../training/PROTOCOL.md). The two input schedules below are synthetic. No timing fault is attributed to the source. One role assignment intentionally reverses the usual intuition that agent position arrives faster than scene measurements.

## Clocks and pair rules

Local frame t has capture time 100t ms and a decision cutoff 20 ms later. Both streams deliver frame zero after 5 ms. For later frames in episode e:

- Fast normally delivers each sample after 5 ms. Omit it when (t + 7e) modulo 29 is 0, 1 or 2. This models three lost packets every 29 ticks.
- Slow only acquires a sample when (t + e) is even. Its arrival lag in milliseconds is [5, 85, 85, 185] indexed by (floor(t / 2) + 3e) modulo 4.
- Use the same two schedules in both regimes. In **agent-fast** the fast stream carries agent position and the slow stream carries the T pose. In **object-fast** their roles swap. The environment seed plays the role of e during rollouts. The clocks depend on episode and step only.
- Poll at each decision. Only use captured observations received by the cutoff. No interpolation, predictions or ground truth from unobserved ticks are available to the policies. Carry forward past samples when needed. Do not drop rows or impose an age limit. This exposes the cost of using older data.

| Pair rule | Procedure |
| --- | --- |
| Latest | Newest eligible capture per stream. Check actual picks against [embodied-sync 0.1.3](https://pypi.org/project/embodied-sync/0.1.3/) online alignment. |
| Backoff | Start with latest. In each stream use the newest eligible sample at or before the older of the two latest captures plus 100 ms. If the resulting pair still exceeds 100 ms skew, keep the previous valid pair. |
| Window | Run RoboSnip with a 100 ms skew limit. Maximize the older capture time and then minimize span. |
| Exact | Run RoboSnip with zero skew. Select the latest shared capture. |

Check the proposed IDs for both skew limits against every feasible pair on the clock grid, in the training and rollout clocks. Frame zero guarantees at least one feasible pair at every cutoff. Report mean age per role, mean and 95th percentile oldest age, capture skew, decisions with oldest age over 220 ms, and backoff holds. These clock statistics cover complete scheduled episodes even if the simulator would terminate earlier.

## Evaluation

Each regime has 4 training rules crossed with 4 deployment rules. Also train once per seed on original simultaneous pairs and deploy on each of the 8 schedules. Use the same 22,517 training rows as in the first experiment. The pose used to normalize a target is assembled from the chosen pair. At rollout the held observations come from the current policy's own simulated trajectory. Only timestamp choices can be computed in advance. Predict eight position targets from two selected observations and execute two before replanning. Use the same 120-epoch deterministic BC recipe as in the first study.

- Use model seeds 200–204 and the same 96 unseen initial states, environment seeds 200000–200095, in every cell. This gives 45 trained models, 40 cells and 19,200 trials. A separate smoke test uses seed 300 and simulator starts 300000 and 300001. It does not select any hyperparameters or enter the results.
- The two primary contrasts are **Window for training and deployment versus Latest for training and deployment**, one in each regime. Report both. The outcome is crossing 95% goal coverage within 300 steps. Secondary metrics are mean peak coverage and steps. Include paired wins, losses and descriptive 95% intervals from 4,000 paired draws over training and environment seeds. Five training seeds limit precision. There is no multiplicity adjustment.
- Also isolate changing only the training inputs or only the deployment rule, keeping Latest on the other side. Contrast matched Backoff and Exact against Latest, compare Window with both, and switch a single clean-trained model per seed between deployment rules. Report negative results. A timing rule can be correct for the stated skew objective and still hurt the task.

[UMI](https://arxiv.org/abs/2402.10329) studies matching observation and execution latencies. [MATE](https://arxiv.org/abs/2607.17257) studies asynchronous fusion of policy components at different rates. Here the question is narrower. We use a single fixed model architecture to isolate the effect of training and serving it different pairs of recorded state variables. These 100 ms ticks cannot resolve sub-frame timing, image decoding or actual hardware lag.
