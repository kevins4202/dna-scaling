# Pipeline interface

Data sources, splits, filtering and DNA generation are exposed through:

```bash
python -m pipelines.data list
python -m pipelines.data show gtdb-100m
python -m pipelines.data run --dry-run gtdb-100m
```

Read the [complete data-pipeline guide](../docs/DATA_PIPELINES.md). The interface delegates to versioned experiment backends, preserving the paths and source fingerprints used by existing jobs. Importing the package performs no downloads, filtering, GPU work or training.
