# well-bench

An oil-well diagnosis benchmark and RL environment built on the public 3W dataset.
Evaluation uses [Inspect AI](https://inspect.aisi.org.uk/) as the harness.

## Development

This project uses [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

Tests run offline (sockets are blocked) against synthetic fixtures.
To also check the real dataset, run `uv run pytest -m real_data`, which downloads two small pinned files into `data/raw/`.
`src/well_bench/data/catalog.json` pins every instance by commit SHA and sha256.
Regenerate it with `uv run python -m well_bench.data.build_catalog` (downloads about 1.9 GB).

## Building tasks

```sh
uv run python -m well_bench.tasks build --out tasks/ --seed 0
uv run python -m well_bench.tasks check tasks/
```

`build` downloads the pinned instances it needs, then writes `tasks.jsonl`, `answer_keys.jsonl` and `tasks.lock.json`.
The build is deterministic for a seed.
Splits are grouped by well, so no well appears in two splits, and no emitted row contains a source path or well ID.
It prints a warning for any split that comes out short of its target size or spans too few wells.
`check` verifies a manifest directory against its lock.

## Task set v0

```sh
uv run python -m well_bench.curation validate      # rebuild dev from pinned data, check lock, oracle, baseline
uv run python -m well_bench.curation build-heldout  # private held-out set into git-ignored heldout/
uv run python -m well_bench.curation plots          # label plots per class into git-ignored plots/
```

The curated real-instance manifest is `curation/real_manifest.json` (with file hashes), and the dev set is `tasks/v0/dev`.
`validate` downloads the dev instances, rebuilds the dev set byte for byte, and checks that every task passes the oracle and that a plain change-point baseline can be scored against it.
The held-out set is built from a private seed, never committed, and a test fails if test keys appear in the repo.
Measurements and the choice of window and onset tolerance are in `docs/data-note.md`, and the task wording is in `docs/task-wording.md`.

CI runs the same commands on every push to `main` and on every pull request.

## Grading

Grading is deterministic: no model, judge or randomness is involved.
A submission is exactly one JSON object, `{"event_type": 5, "onset_s": 742}` (integers only), or `{"event_type": 0, "onset_s": null}` for normal operation.
Lists, ranges, several answers, hedged text and anything else that is not one clean answer score zero.
The answer key comes from the window's label columns: the event type is the instance class, and the onset is the first transient row (or the first steady row for classes 3 and 4, which have no transient code).
Normal windows have no onset, and windows whose onset sits next to an unlabeled stretch are dropped at build time.
The rules are documented in `src/well_bench/grading/keys.py`.

Each field is scored on its own: the event type must match exactly, and the onset must be within a tolerance in seconds (30 s by default, provisional until the task set milestone measures real onsets).
The strict pass, which is the headline metric, needs both.
The RL reward is gated partial credit: half for the event type, and the other half for the onset only when the event type is right, decaying linearly with distance beyond the tolerance.
`tests/golden/grading_cases.json` holds hand-computed expectations and is locked by a hash in `tests/test_grading_golden.py`.
`tests/test_grading_cheaters.py` pins what trivial strategies (always normal, majority class, random, midpoint onset, hedged answers) may score.

## Attribution

This project builds on the public 3W dataset, published by Petróleo Brasileiro S.A. (Petrobras) at <https://github.com/petrobras/3W>.
The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We do not redistribute the dataset, and Petrobras does not endorse this project.

If you use the dataset, please cite it as requested by its official repository (<https://github.com/petrobras/3W/blob/main/CITATION.md>).

Dataset version 2.X.X:

> Vaz Vargas, R.E., de Melo Junior, A.J., de Campos Lima, C.B. et al. 3W Dataset 2.0.0: a realistic and public dataset with rare undesirable real events in oil wells. Sci Data 13, 949. https://doi.org/10.1038/s41597-026-07225-z (2026).

Dataset version 1.X.X:

> Vaz Vargas, R. E., Munaro, C. J., Marques Ciarelli, P., Gonçalves Medeiros, A., Guberfain do Amaral, B., Centurion Barrionuevo, D., Dias de Araújo, J. C., Lins Ribeiro, J., & Pierezan Magalhães, L. A realistic and public dataset with rare undesirable real events in oil wells. Journal of Petroleum Science and Engineering, 181. https://doi.org/10.1016/j.petrol.2019.106223 (2019).

See [NOTICE](NOTICE) for details.

## License

This project's own code is licensed under the [Apache License 2.0](LICENSE).
The 3W dataset is licensed separately, as described in the Attribution section.
