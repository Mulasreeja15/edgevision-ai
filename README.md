# EdgeVision AI

Open index.html in a browser. All data and calculations stay on your device. Run the logic tests with `node test.cjs` from this directory.

Inspect three generated metal sheets. The browser extracts four features from each 24 by 24 tile and applies a trained logistic regression classifier. Adjust the score cutoff to filter predicted defects. The table uses all predictions before filtering.

## Retrain

In a Python virtual environment, run `python -m pip install -r requirements.txt` and `python train.py`. Reload the page after training. The script regenerates model.js with the classifier and simulated samples.

## Evaluation

560 of 600 held-out synthetic tiles classified correctly. The same simulator produced training and test tiles. This measures neither factory accuracy nor Jetson performance.

Related work: [Anomalib](https://github.com/open-edge-platform/anomalib) and [steel inspection](https://github.com/BelAnas/vision-defect-detection).

## Adapted components

Threshold scoring uses 450 validation tiles for selection, then reports binary defect review metrics on the test set. A wrong defect subtype still counts as a detected defect. Ties favor the lowest cutoff.

Adapted from https://github.com/BelAnas/vision-defect-detection/blob/79461c6c2af81e061e83b015fbc015258ac22c8a/defects/metrics.py
Scoring was adapted for binary tile review instead of box overlap.

See EdgeVision-NOTICE.txt for the original MIT terms.
