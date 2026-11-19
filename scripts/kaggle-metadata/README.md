# scripts/kaggle-metadata/

Kaggle kernel + dataset metadata files consolidated from the former top-level
`kaggle/`, `kaggle_v2/`, and `dataset_upload/` directories.

Each subdirectory corresponds to one Kaggle kernel and carries its
`kernel-metadata.json` + the notebook that was pushed:

| Subdir | Kaggle kernel | Script that generates the notebook |
|---|---|---|
| `claimroute-full-eval/` | `jainp1508/claimroute-full-eval` | `scripts/kaggle_full_eval.py` |
| `claimroute-full-eval-v2/` | `jainp1508/claimroute-full-eval-v2` | `scripts/kaggle_full_eval_v2.py` |

The `dataset-upload-metadata.json` file is the metadata for pushing a new
version of the Kaggle dataset `jainp1508/claimroutesrcgate01`:

```bash
kaggle datasets version -p ./bundle -m "message" --dir-mode zip
```

To re-push a kernel:

```bash
kaggle kernels push -p scripts/kaggle-metadata/<kernel-name>/
```
