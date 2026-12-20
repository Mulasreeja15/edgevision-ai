# How much does a larger detector buy?

Three epochs per pilot, 160 px, seed 42. Each run uses 1,259 training images and the last checkpoint. All test rows use the same 270 NEU-DET images. This is a single-seed pilot with a short training budget.

## Test results after three epochs

| Detector | Input px | mAP50 | Median ms | p95 ms | Parameters | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11n | 160 | 49.87% | 14.15 | 18.4 | 2,591,010 | 347.4 |
| YOLO11n reduced augmentation | 160 | 48.89% | 12.91 | 15.61 | 2,591,010 | 346.9 |
| YOLO11s | 160 | 52.97% | 29.46 | 34.37 | 9,430,114 | 380.0 |
| Faster R-CNN MobileNetV3 FPN | 160 | 29.45% | 52.54 | 73.22 | 18,980,254 | 456.3 |

The highest pilot score came from YOLO11s. The YOLO11n difference between standard and reduced augmentation was +0.98 percentage points. The reduced run disables mosaic, flips, translation, scaling and brightness variation together. It cannot isolate which transformation matters.

The YOLO runs use pretrained weights and AdamW at 0.001 with batches of 32. Faster R-CNN begins with COCO weights and a replacement prediction head. Its MobileNetV3 body is frozen. The FPN, region proposal network and detection heads train with SGD at 0.005, batches of 16 and random flips. Equal epochs give the same number of image presentations but different optimizer step counts. Full convergence and architecture superiority remain open questions.

## Resolution sweep on the nine-epoch reference

The reference is the previously selected YOLO11n trained at 160 px. Only inference size changes here. Choose by validation mAP50 on the 270 validation images.

| Detector | Input px | mAP50 | Median ms | p95 ms | Parameters | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11n reference | 128 | 60.28% | 11.41 | 14.09 | 2,591,010 | 345.9 |
| YOLO11n reference | 160 | 65.09% | 14.74 | 19.31 | 2,591,010 | 346.7 |
| YOLO11n reference | 192 | 60.76% | 16.8 | 22.0 | 2,591,010 | 349.2 |
| YOLO11n reference | 224 | 51.00% | 20.43 | 25.03 | 2,591,010 | 351.5 |

The validation winner was **160 px**. The table below shows the reference on the test split at its original size and the validation choice, with duplicates removed.

| Detector | Input px | mAP50 | Median ms | p95 ms | Parameters | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11n reference | 160 | 63.07% | 13.85 | 17.05 | 2,591,010 | 346.1 |

This test set has been examined in earlier experiments. Treat these numbers as exploratory. The browser detector remains a fixed 160 px export.

## Measurement details

- Same 101-point interpolated AP at IoU 0.50, averaged over six classes. Match by descending confidence to one unmatched same-class box per detection. Use a score floor of 0.001, final NMS IoU 0.70 and at most 100 boxes per image. The original Ultralytics validation report uses its own interpolation and preprocessing, so compare rows inside this report.
- Linux CPU, PyTorch 2.7.1, one thread, one image at a time, ten warmups. Timings include resizing and postprocessing but exclude file decoding. Peak resident memory measures the whole process, including Python, libraries and model loading.
- [Per-class results](comparison.json) follow the dataset label order of crazing, inclusion, patches, pitted surface, rolled-in scale and scratches.
- [Two photo checks](photo_check.json) run the YOLO checkpoints at 25% confidence. None correctly labeled the scratches on the external photo. The larger pilot said rolled-in scale. These examples have no annotated boxes. Python preprocessing and NMS differ from the browser demo.

## Repeat the experiment

Open [the notebook](detector_lab.ipynb) to inspect embedded results or upload it to Colab. For training use a fresh copy of the steel folder on Linux with the dependencies in requirements.txt. Verify and prepare NEU-DET as described in the [project instructions](../README.md#reproduce-the-training-run). Use a clean runs directory to avoid loading an older checkpoint.

    python -m unittest test_measure
    python transfer.py
    python trials.py small nano plain
    OMP_NUM_THREADS=2 python region.py
    python run_comparison.py
    python photo_check.py

Training requires the public pretrained weights from Ultralytics and TorchVision. The last command also requires the two credited project photos in docs. Training and timing may vary by machine.
