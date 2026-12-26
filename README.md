---
title: EdgeVision
sdk: docker
app_port: 7860
colorFrom: purple
colorTo: gray
---

# EdgeVision · Steel inspection beyond the test set

I built EdgeVision to find out whether a model could help me inspect steel surfaces and spot defects I might miss. At 25% confidence, YOLO11n drew two boxes on the brushed metal and none on the visibly scratched sheet. That made me ask which surface I would send back for a second look.

| Scratched metal | Brushed metal |
| --- | --- |
| ![Fine intersecting scratches](docs/scratch.jpg) | ![Light across brushed metal](docs/brush.jpg) |
| No boxes at 25% confidence | Pitted surface 74% · Patches 64% |

The scratches on the left are easy to see, even though the detector missed them. The brushed sheet has no verified defect labels, so the two detections on the right are still open questions.

[Open EdgeVision](https://mulasreeja15.github.io/edgevision-ai/) and scroll to **Locate defects**. Try both photos, then move the confidence slider and watch which predictions survive. Keep the original image in view during inspection.

<sub>Photos cropped and resized from Wikimedia Commons. [Scratched metal](https://commons.wikimedia.org/wiki/File:Free_scratched_metal_texture_for_layers_%282979575770%29.jpg) by Pink Sherbet Photography, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · [Brushed metal](https://commons.wikimedia.org/wiki/File:Brushed_metal.jpg) by Gordeonbleu, public domain.</sub>

## Inside the NEU-DET test set

The gallery below uses NEU-DET test images.

<img width="32%" alt="Test images" src="screen0.jpg"> <img width="32%" alt="Detected inclusions" src="screen1.jpg"> <img width="32%" alt="Confidence filter" src="screen2.jpg"> 

Test images · Detected inclusions · Confidence filter

Download [explore.html](explore.html) and open it in a browser to explore these saved results offline.

## Choosing a detector for a CPU

YOLO11s led the three-epoch pilot at 53.0% mAP50. [Compare speed, memory, augmentation and four input resolutions](steel/EXPERIMENTS.md) or [explore the results in a notebook](steel/detector_lab.ipynb).

## Inspect a steel video on CPU

[Video runner](steel/stream.py) writes an annotated MP4 and a JSON record of every frame, normalized boxes, scores and median and p95 inference times. Run from steel after exporting the detector below. Replace sample.mp4 with camera for webcam input. Only the centered square is inspected. Each frame is independent.

    python stream.py sample.mp4 --frames 300 --output inspection
    python stream.py benchmark

A 30-frame MP4 assembled from NEU-DET images took 6.8 ms median and 8.9 ms p95 per frame for detection on one local CPU thread, excluding video I/O. Camera capture and factory footage remain untested.

### Why the second pass stayed off

Of 32 settings tried on 270 validation images, a two-pass configuration scored highest on F1. Here’s how it compared with the original on 270 separate test images. Box matching uses one-to-one, same-class IoU ≥ 0.50. [Complete sweep](steel/operating.json)

| Test configuration | True positives | False positives | Missed boxes | F1 |
| --- | ---: | ---: | ---: | ---: |
| Single pass at 0.25 | 354 | 121 | 250 | 0.6562 |
| Two passes with horizontal flip at 0.30 | 351 | 145 | 253 | 0.6382 |

The extra pass produced 24 more false alarms and missed three more boxes. EdgeVision keeps the single pass. F1 measures one operating point and differs from mAP50. Future tuning needs fresh evaluation data.

## Where is the defect?

On the same 270 held-out NEU-DET images, **box mAP50 rose from 17.7% to 58.9%**. Several training settings changed together, so the gain cannot be assigned to pretraining alone.

| YOLO11n training | mAP50 | mAP50–95 | Recall |
| --- | ---: | ---: | ---: |
| From scratch · 96 px · 6 epochs | 17.7% | 6.5% | 23.4% |
| Pretrained · 160 px · 9 epochs | 58.9% | 30.6% | 54.0% |

Patches were easiest (86.9% AP50). Crazing was hardest (22.7%). A blank result cannot certify a part as defect-free. See [per-class scores](steel/transfer.json) and [validation history](steel/validation.csv).


The detector takes square JPEG or PNG images. To enable it in a fresh checkout, complete the steel data preparation below, then run these commands from the steel directory in a clean training folder. The export checks the output against PyTorch on a seeded input before writing runtime/detector.onnx. The private demo bundle already includes this file.

    python transfer.py
    python export_detector.py runs/transfer/weights/best.pt

Training starts from [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics) under AGPL-3.0. The download is checked against a pinned SHA-256 digest.

## Live browser demo

Upload a cropped steel image to run the compact ONNX classifier. The preview uses browser resizing and grayscale conversion. It always assigns a defect category. Inputs stay on the device. From the repository root, run the following with Python 3 and open http://localhost:8000. The setup script downloads hash-verified model and runtime files.

    python setup_browser.py
    python -m http.server 8000 --bind 127.0.0.1



## Steel inspection results

The convolutional-stem Vision Transformer classified **260 of 270 held-out NEU-DET images correctly (96.3%)** across six defect classes. The data contains defect images, so this test measures defect type, not clean-part rejection.

| CPU model | File size | Correct | Median inference | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| ONNX float | 411,795 bytes | 260/270 | 0.324 ms | 0.471 ms |
| ONNX dynamic INT8 projections | 237,240 bytes | 260/270 | 0.283 ms | 0.375 ms |

One CPU thread, batch size one, 20 warmups and 270 timed inferences per model. Timings exclude preprocessing. The compact model is 42.4% smaller. These are local CPU measurements.

- **Localization.** A separate YOLO11n baseline trained from scratch for six epochs at 96 px reached 0.177 mAP50 and 0.065 mAP50–95. This is a preliminary box detector. Strong classification accuracy does not imply precise localization.
- **Drift.** Brightness PSI increased from 0.063 to 1.130 when test intensity was increased by 0.15 on a 0–1 scale. The monitor uses training quantiles and reports input changes independently of labels.
- **Interpretability.** Grad-CAM uses the convolutional stem of the selected ViT checkpoint. The maps show class evidence for correctly classified samples, not predicted boxes.

| Crazing | Inclusion | Patches |
| --- | --- | --- |
| ![Crazing](maps/crazing.png) | ![Inclusion](maps/inclusion.png) | ![Patches](maps/patches.png) |
| Pitted surface | Rolled-in scale | Scratches |
| ![Pitting](maps/pitted_surface.png) | ![Scale](maps/rolled-in_scale.png) | ![Scratches](maps/scratches.png) |

[Classification matrix](steel/classification.json) · [YOLO evaluation](steel/detection.json) · [ONNX timings](steel/benchmark.json) · [Compact model](steel/compact.onnx)

## Score your own batch

Use a fresh Python 3.12 environment for the steel pipeline. Provide a folder of cropped steel images. The CLI runs the included model and emits predictions and batch brightness PSI.

```sh
cd steel
python -m pip install -r requirements.txt
python inspect_batch.py /path/to/images
```

## Reproduce the training run

Use the [NEU-DET mirror](https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection) master ZIP. The dataset is excluded from this repository. The reference archive SHA-256 is `02d5ceccc3b68d093a62851b30b6bfa61b7854c670d0195f8db863dfe7360e91`.

The converter reads JPEG and XML pairs, filters pixel duplicates and invalid boxes, then creates a seeded image split of 1,259 training, 270 validation and 270 test images. This split does not establish generalization to a new factory.

Run from the steel directory, starting with an empty data directory. The ViT trains for 16 epochs and selects the checkpoint by validation accuracy. The separate detector uses [Ultralytics](https://github.com/ultralytics/ultralytics) under its own licensing terms.

```sh
python prepare.py /path/to/archive.zip
python classify.py
python profile_data.py
python optimize.py
python test_steel.py
python detect.py
```

## Browser simulator

The interactive threshold demo below uses a separate logistic regression model and simulated surfaces. The real-image benchmark above is available as a recorded class explorer in `index.html`.

### Synthetic tile accuracy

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


## Hugging Face Spaces (prepared, not deployed)

Use a Docker Space, CPU Basic. Copy this branch into the Space repository (not Git metadata). Copy spaces/Dockerfile to Dockerfile at the Space root; existing local Docker workflows remain unchanged. No API keys required. Never upload .env, credentials, private datasets or untrusted artifacts.

Local check: `docker build -f spaces/Dockerfile -t demo-space .` then `docker run --rm -p 7860:7860 demo-space`. Open http://localhost:7860/. Test before updating the portfolio link. Evaluation results are not production measurements.

Build downloads checksum-verified ONNX assets using setup_browser.py. Test classification and recorded gallery. YOLO localization requires runtime/detector.onnx, absent from Git; reproduce/export the trusted detector using the existing steel instructions and upload that file to the Space before claiming full parity. Without it the UI reports detector unavailable.
