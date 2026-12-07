# Project Completion Checklist

## Data

- [ ] Official archive downloaded and license reviewed
- [ ] Training and test folders verified
- [ ] Image/mask pairing inspection saved
- [ ] Fixed stratified validation split created
- [ ] Official test set untouched

## Pipeline

- [ ] Automated tests pass
- [ ] One-batch CPU or GPU smoke test passes
- [ ] Input shape is `[B, 3, 640, 256]`
- [ ] Output shape is `[B, 1, 640, 256]`
- [ ] Ground-truth masks contain only 0 and 1
- [ ] Probability maps remain between 0 and 1
- [ ] Binary masks contain only 0 and 1

## Experiments

- [ ] E1 baseline trained and evaluated
- [ ] E2 imbalance package trained and evaluated
- [ ] E3 CLAHE trained and evaluated
- [ ] E4 ordinary augmentation trained and evaluated
- [ ] E5 Copy-Paste trained and evaluated
- [ ] Same split and schedule used in every experiment

## Results

- [ ] Validation threshold sweeps saved
- [ ] Official test metrics saved
- [ ] Comparison table generated
- [ ] Loss curves generated
- [ ] Precision-recall results reviewed
- [ ] Successful examples selected
- [ ] False positives examined
- [ ] False negatives examined
- [ ] No published benchmark presented as a direct reproduced baseline

