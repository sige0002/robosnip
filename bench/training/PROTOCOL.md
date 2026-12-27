# PushT timing experiment protocol

This design was fixed before running the full comparison. It tests observation selection when availability times are known. It makes no assertion about errors in the original data. Inputs are positions and object geometry in simulation. All clock offsets here are injected.

## Exposure and outcomes

- Freeze the 25,650-row [LeRobot keypoint file](https://huggingface.co/datasets/lerobot/pusht_keypoints/tree/ace8c161a68bc025c21a5f29f85b86a9a2c5e64b). Use its 206 episode boundaries. The original [PushT collector](https://github.com/real-stanford/diffusion_policy/blob/main/demo_pusht.py) stores the state before applying the command.
- Hold out every tenth episode (ID divisible by 10) for offline diagnostic errors. Exclude the final two decision rows of every episode from all arms to allow offsets up to two steps. Keep every source observation. Train on all other episodes without filtering success. At the episode end pad future action targets by repeating the last action. Never cross episode boundaries.
- Use 5 training seeds 100 through 104 and 128 environment seeds 100000 through 100127. Reuse the same seeds for all conditions. Pilot work on clean data used model seed 17 and initial states 4000 through 4031 to choose the policy size and action horizon. The validation split was available during the pilot. It is a diagnostic. The final simulation seeds were withheld.
- The primary comparison is the corrected versus raw burst trace under delayed deployment with deterministic behavioral cloning. Primary outcome is crossing 95% goal area coverage within 300 steps in [Gym PushT](https://github.com/huggingface/gym-pusht). Also report mean peak coverage, episode steps, errors in the first predicted action on held-out episodes using both the training and original observation rules, and wins and losses across matching trials. A policy can improve in one metric and regress in others.
- Display matched results for all arms on fresh and delayed deployment, plus a second model to test dependence on the policy. Use paired bootstrap intervals over both training and environment seeds for differences from raw bursts, one set of resampled indices per axis. Treat intervals as descriptive given five training seeds, dependent trials and multiple comparisons. No selection by test performance.

## Known times

Use integer nanoseconds. The following times are written in milliseconds for readability. For local frame t, capture = 100t, decision = 100t + 20. Arrival is capture + 5 except when t > 0 and (t + 5 × episode) modulo 17 is less than 4, when arrival is capture + 120. This produces delayed samples, ties with a cutoff, and arrivals out of capture order. At deployment the environment seed replaces the episode number for this schedule. Fresh deployment always uses the current state. Delayed deployment always uses the newest captured state available by the decision.

| Training arm | Selected observation for action starting at t |
| --- | --- |
| clean | t, equivalent here to capture-time-only selection |
| future | t + 1 |
| bursts | t + k, with k cycling through 0, 1, 2, 1 in seven-frame blocks, phase shifted by 3 × episode frames |
| fixed | subtract one frame from bursts, the median injected offset, floored at zero |
| stale | t − 1, floored at zero |
| arrival | last received by the cutoff, ranked by arrival time |
| corrected | newest capture among those received by the cutoff, verified against an independent scan |

The correction requires source observation IDs, a common clock and known availability. All arms use identical action labels and row counts. Synthetic delays at deployment change what can be observed, without changing action execution time.

## Policies

Both CPU policies take two consecutive selected observations. A repeated first observation initializes history. Express relative coordinates and actions in the T's local frame. Predict eight position targets and execute two before replanning. Clip actions to the simulator's 0–512 coordinate range. Use a three-hidden-layer, 256-unit ReLU network with Adam and batch size 256 in both cases.

- **BC** fits squared error on normalized position offsets for 120 epochs.
- **Flow** fits a conditional velocity field from independent Gaussian noise to the same offsets for 180 epochs. Use eight Euler steps from matched Gaussian draws at inference. This is a small sensitivity check motivated by [flow matching](https://arxiv.org/abs/2210.02747), without a vision model.

These are local models for this controlled experiment. The [Diffusion Policy paper](https://arxiv.org/abs/2303.04137) also measures coverage on PushT. Its training and evaluation protocols differ. [UMI](https://arxiv.org/abs/2402.10329) and [Delay-Aware Diffusion Policy](https://arxiv.org/abs/2512.07697) study different latency interventions. The experiment here tests offline observation reassignment. Hardware latency, image compression, online inference cost and timing estimation are outside its scope.
