# Timing comparison plan

The pilot is the first three raw DROID HDF5 paths in each of 13 labs
and each outcome folder, plus a DualArxR5a session ending in
`251110_173213_0.mcap`. We used these to check the schema, inspect clock
behavior and choose budgets. Keep these results separate from the following checks.

* In each DROID lab and outcome, sample at most three more days by taking
  the middle, three-quarter and last entries of the sorted dates. On each
  take the first two trajectory files in the first 200 listed objects.
  Deduplicate, exclude pilot URLs, report invalid files and skip no individual
  rows except explicit skip_action markers. Exclude files over 40 MB.
* Evaluate the original DROID camera selections against policy_start,
  estimated_capture, and the interval from read_end to policy_start.
  Test a counterfactual nearest-capture conversion separately. Lab and
  outcome balance is by construction. This is a convenience sample.
* Use all logged commands and four cameras plus joint state in three more
  DualArxR5a sessions (sorted files 0, 49, 99). Use command **log** time
  for a hypothetical deadline, sensor **log** time for availability and
  sensor header for capture. These choices test a replay convention only.
* Compare independent latest eligible inputs (including embodied-sync)
  followed by the same filters with joint selection. Evaluate a second
  baseline that backs up the newest streams to the oldest stream's latest
  time plus the allowed skew. Compare age on identical feasible rows and
  recovered rows separately. An existing deployment can implement the
  objective in a custom join, so check a small exact script too.
* Primary budgets are 160 ms oldest capture and 20 ms span on DROID,
  160 ms and 40 ms on the dual arm. Vary budgets and publish losses.
  These values are experimental settings, not robot requirements.
* The primary outcome is complete rows meeting both bounds. A covered row
  is useful only if the policy can tolerate its timing. Reusing a sensor
  frame is allowed. No pixel or action correctness is inferred.
