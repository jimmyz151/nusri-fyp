# AGENTS Guidelines for src/style-augmentation-master/

This directory is the vendored style-augmentation package, including pretrained checkpoints. It is a third-party dependency. Repository invariants stay in the root `AGENTS.md`.

## Leave this tree unchanged

- Do not edit, reformat, or refactor files here unless the current message is about this package.
- Do not commit new checkpoints, and do not delete `styleaug/checkpoints/`.
- Install it from this repo. Do not replace it with a PyPI package. styleaug is not published there.

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
$PY -m pip install -e src/style-augmentation-master/style-augmentation-master
```

Training code reaches this package through `src/utils/style_pipeline.py`. Change the call site there when the experiment needs a different augmentation setting.

Stop and leave the files as they are unless this message is about this package.
