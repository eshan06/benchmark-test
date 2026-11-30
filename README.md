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

CI runs the same commands on every push to `main` and on every pull request.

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
