# Contributing

Use an isolated Python 3.10+ environment. The unit suite generates its own MP4s and Parquet files. It checks independent sample counts, a last-frame pixel mismatch and tampered overlays. It requires no network, token, GPU, dataset cache or robot.

```sh
python -m pip install -e '.[test]'
python -m pytest --cov=robosnip
ruff check .
ruff format --check .
```

If you change the viewer, regenerate `docs/demo.html` with `robosnip demo --out` and a new filename. Check the generated report on a narrow screen and desktop. Step across the selected frame, switch signal channels, download one row, export the CSV and inspect the issue text offline. Replace the example with the reviewed copy. Rebuild the archive with `python -m zipfile -c docs/demo.zip docs/demo.html`. Changes to the template affect verification of old HTML files.

A useful bug report gives the tool and decoder versions, a public dataset revision or synthetic fixture, exact episode and frame, command, expected behavior and observed error. Keep private data and credentials out of reports. Never include full datasets, videos or generated overlays in patches.

[Reproduce the public audits](docs/evidence.md) and [compare tools](docs/comparison.md) only when network access and the documented downloads are appropriate.


The optional manual CI run also tests a real TACO Play correction against two public pins. It reads about 16 MB of Hub response data. Normal pushes and pull requests use the offline suite.
