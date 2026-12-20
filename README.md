# EdgeVision AI

EdgeVision flags scratches and pits on simulated metal surfaces. Inspectors can adjust the detection threshold and see how many defects they catch and how many false alarms they generate.

## Inspection example

![EdgeVision inspection dashboard showing Sheet A at a 70% threshold](docs/inspection.png)

| Sheet A · Original simulation | Same sheet · Detections enabled |
| --- | --- |
| ![Simulated metal surface before highlighting](docs/before.png) | ![Two scratch tiles outlined in lavender and one pit tile outlined in gold](docs/after.png) |

### Test results at a 70% threshold

Across **600 synthetic test tiles**, the model flagged 350 of 400 defective tiles and missed 50. It flagged none of the 200 clean tiles.

| Precision | Recall | F1 |
| ---: | ---: | ---: |
| 100.0% | 87.5% | 0.933 |

These metrics count either defect type as a detection. The confusion matrix below shows the three-class predictions before thresholding.

![Confusion matrix with actual classes in rows and predicted classes in columns](docs/evaluation.png)

[View the evaluation data as JSON](docs/evaluation.json)

## Model performance

The classifier correctly identified **560 of 600 held-out synthetic tiles (93.3%)** across three classes.

| Class | Correct predictions | Test tiles |
| --- | ---: | ---: |
| Clean | 198 | 200 |
| Scratch | 179 | 200 |
| Pit | 183 | 200 |

The browser extracts four features from each 24 × 24 tile and runs logistic regression locally. Training used 2,400 synthetic tiles. A separate set of 450 validation tiles determined the threshold with the highest F1 score.

## Try an inspection

Open `index.html`, choose a surface and adjust the minimum score. The slider measures whether the model flags a defect of either type. The confusion matrix shows all three classes before filtering.

## Reproduce the results

Run `node test.cjs` to check the included model. To retrain, run these commands in a Python virtual environment and reload the page.

```sh
python -m pip install -r requirements.txt
python train.py
```

[Third-party notices](EdgeVision-NOTICE.txt)
