# Module 4 — Test Images Directory

Place **unseen** PCB image pairs here for Module 4 evaluation (`Single_Test.py`).

## Expected file naming convention

```
test_images/
├── <id>_temp.jpg    ← template / reference PCB image
├── <id>_test.jpg    ← test / potentially defective PCB image
```

### Example
```
test_images/
├── board001_temp.jpg
├── board001_test.jpg
├── board002_temp.jpg
└── board002_test.jpg
```

## Notes
- Images must be paired — one `_temp` and one `_test` file sharing the same `<id>`.
- These images should be **separate from** the training dataset (truly unseen).
- If you have ground-truth annotations, edit `test_ground_truth.json` in the parent folder.
- Supported formats: `.jpg`, `.png`
