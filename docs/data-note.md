# Data note: real tier, task set v0

This note records what we measured on the 1,119 real instances (40 wells) of the pinned dataset, and the choices that follow.
Numbers come from `python -m well_bench.curation curate` and `python -m well_bench.curation baseline`.
Everything here is reproducible from the pinned commit; nothing is vendored.

## What the real files look like

- Length: 5,215 to 768,314 rows at 1 Hz, median 21,354 (about 6 hours); the 10th percentile is 10,725.
- Every real file has some sensors that are entirely NaN: the median file has 59% of its 27 sensors all-NaN (10th to 90th percentile: 33% to 85%).
- 93% of files also have at least one frozen sensor (values present but never changing); the median share is 15% (4% to 44%).
- So the median file has only 19% of its sensors live (about 5 of 27); the 10th to 90th percentile is 11% to 30%.
- The first 3,600 rows of every file have no label (NaN class and state).
- Class 0 files are labeled normal from row 3,600 onward.
- Event files in classes 1, 2, 5, 6, 7, 8 and 9 start with labeled normal operation, then a transient code (100 + class), then (sometimes) the steady event code.
- Classes 3 and 4 (375 real files) have no transient code, and their labels start mid-event: the first labeled row, at 3,600, already carries the event code.
  Their onset is therefore not labeled, and the real tier cannot ask for it.
  Those two event types appear only in the simulated and hand-drawn tiers.
- Class 9 is also affected: 43 of its 57 real files are labeled normal throughout and never show an event code, so only 14 have an onset.

## Inclusion rules (the real-instance manifest)

An instance is excluded when:

1. Its onset is unlabeled: no onset code, or labels that begin mid-event (418 files: all of classes 3 and 4, and 43 of class 9).
2. Too few live sensors: fewer than 3 live sensors in the 900 rows either side of the onset (whole file for normal files) (66 files).
3. Too little labeled normal operation before the onset (fewer than 300 rows), so that a window cannot show a clean before and after.
4. It ends before the event is established (fewer than 300 rows after the onset; 1 file).

That leaves 634 instances from 32 wells: 535 normal (8 wells) and 99 event instances.
The event instances by class are 1: 3, 2: 22, 5: 11, 6: 4, 7: 32, 8: 14 and 9: 13.
Class 1 and class 6 come from only 2 wells each, so any split by well leaves them thin.
The manifest (`curation/real_manifest.json`) lists every kept instance with the file sha256 from the pinned catalog and the measurements above.

The rules are applied to the file, but a task window is only 900 rows.
Validation therefore also checks that every built window itself has at least 3 live sensors.

## Window length and onset tolerance

Event onsets are gradual in the real data: label onset marks the first transient code, and sensors usually drift for minutes before and after it.
To size the window and tolerance we ran a plain change-point detector (`well_bench.curation.baseline`) on 297 event windows (3 random windows per kept event instance) and compared it with two no-information guesses: answering the window center, and a uniformly random time.

| tolerance | change-point baseline | center guess | random guess |
| --- | --- | --- | --- |
| 60 s | 25% | 16% | 13% |
| 90 s | 36% | 26% | 20% |
| 120 s | 40% | 34% | 26% |
| 150 s | 46% | 40% | 33% |
| 180 s | 52% | 49% | 39% |

Median baseline error is 171 s on 900 s windows.
Shorter windows made every guess look better without telling us more: at 600 s with a 120 s tolerance the center guess alone hits about half the time, and at 1,800 s the baseline does no better than random.

Decision for v0:

- Window: 900 s (15 minutes, 900 samples), with at least 90 s of labeled normal operation before the onset and 90 s after it.
- Onset tolerance: 120 s.
  It is wide enough to absorb the label-versus-signal lag we see (the baseline's median error is about 3 minutes, its best cases are inside one minute) and still leaves a blind guess near 30%, so the onset field carries information.
- The tolerance is applied only to onset; the event type must match exactly for the strict headline pass.

Honest caveat: the plain baseline recovers 40% of onsets at 120 s over the whole kept pool (6 of 14 on the dev set), not most of them.
It beats the center and random guesses at every tolerance, so the onset is recoverable from the data, but real onsets are hard.
Reaching "most" would need a tolerance of 180 s or more, where a blind guess already gets 39 to 49%.
We kept the tighter tolerance; the grader (M3) should treat it as a parameter.

## Task set v0

- Dev set: 15 tasks from 9 wells, committed in `tasks/v0/dev` with its lock, which also pins the sha256 of the manifest.
  Event types: 0: 1, 1: 1, 2: 4, 5: 2, 6: 1, 7: 4, 8: 1, 9: 1.
  Event types 3 and 4 are absent because the real tier has no labeled onset for them.
- Held-out set: built locally with `python -m well_bench.curation build-heldout`, from a private random seed and only from wells that the dev set does not use, into the git-ignored `heldout/` folder.
  The seed is never committed.
  With the curated pool it yields 22 to 30 tasks depending on the seed (up to 3 per well) rather than the 35 the plan asked for, because only 32 wells survive curation.
  A test fails if any test-split keys, or anything under `heldout/` or `plots/`, are tracked by git.
- Label plots: `python -m well_bench.curation plots` writes one figure per class into the git-ignored `plots/` folder.

## What to look at next

- Add simulated and hand-drawn tiers to the dev set; the real tier cannot carry event types 3 and 4.
- Decide whether to widen the real pool (for example by relaxing the live-sensor floor) once the grader and model runs show where the real tier is too hard.
