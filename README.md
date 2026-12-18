# CV-058: Scene text detection with MSER

**Student:** حسين خليل ابراهيم  
**Department:** Computer Engineering  
**Study:** Evening  
**Course:** COM404 Computer Vision  
**Project code:** CV-058

This project finds words in photos of shop signs and other scene text. It uses MSER to find regions that might be letters, filters them, joins the ones that line up into word boxes, and checks the boxes against labels at IoU 0.5.

## Status

The detector, the dashboard and the training code are written and run. I have only run them on generated test images. I have not downloaded ICDAR yet, so I have not trained the classifier on real data and I have no scores. This README has no results table until I have real numbers from the dataset.

## Dataset

I am using the ICDAR 2013 Robust Reading Focused Scene Text dataset (https://rrc.cvc.uab.es/?ch=2). You have to register to download it. Put the files where `data/README.md` says. The dataset itself is not in this repository, and no file over 50 MB should be committed.

My assignment names a 233-image test set. Before I report a score on all 233 images, I need to check that my package has matching word-box labels. The competition has separate localization tasks and annotation packages, so I will write down exactly which split I used.

I train on the training package only and score on the test package only. A score on images the model trained on would not mean anything.

## Setup

In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Dashboard

On Windows, double-click `Start-Dashboard.bat`. You can also run `python -m src.dashboard`. It opens http://127.0.0.1:8765/ in the browser.

- Drop in a photo of a sign, or press **Load sample** for a generated example.
- The three sliders change the MSER settings. Δ is the intensity step MSER uses to judge stability, max variation is how strict that stability test is (lower is stricter), and the grouping gap is how far apart letters can be and still join into one word.
- Teal boxes are letter-like regions, red boxes are detected words, and green boxes are ground-truth labels when there are any. A photo you upload has no labels, so you only see detections.
- Panel 02 is the baseline and panel 03 is the full method, so you can compare them on the same picture.

The server only listens on `127.0.0.1`, so images stay on this computer. The dashboard shrinks photos bigger than 1600 px before detection. The evaluator uses the full size.

## Training

MSER has nothing to train. The step I train is the one that decides whether a region looks like a letter. The first version uses limits I set by hand for aspect ratio, solidity and stroke width. The trained version replaces them with a logistic regression that reads eight numbers per region: log aspect ratio, height compared with the image, solidity, how much of its box the region fills, stroke width compared with height, how much the stroke width varies, number of holes, and outline length. It is plain numpy, so there is nothing extra to install. The saved model is a small JSON file with one weight per number.

The labels come from the dataset. A region counts as a letter if at least 80% of it sits inside a ground-truth word box and its height is 0.4 to 1.2 times the box height. It counts as not a letter if it overlaps no word box by more than 10%. Regions in between, and regions touching a `###` don't-care box, are left out of training. The training images are split by image, 80% to fit and 20% to check, so the check never uses regions from an image the model learned from.

After I download the data:

```powershell
python -m src.train_classifier --images data/icdar/train/images --annotations data/icdar/train/ground_truth --output models/char_classifier.json
```

It prints precision, recall and F-measure per region for the hand-set filters and for the trained model on the held-out 20%, and writes `models/training_report.json`. The trained model may not beat the hand-set filters. I will report both either way.

When `models/char_classifier.json` exists, the dashboard loads it and adds a fourth panel, "Trained classifier".

To check that the training code runs, I use made-up sign images:

```powershell
python -m src.smoke_test
```

It builds small generated images in a temporary folder, trains, evaluates and deletes everything. It saves nothing into `results/` or `models/`. Its numbers only show that the code works. They are not results.

## Run

Put the downloaded files in `data/icdar/train/` and `data/icdar/test/`, each with an `images` and a `ground_truth` folder, or pass your own folders to the commands below.

Check 50 images and see which labels match:

```powershell
python -m src.prepare_data --images data/icdar/test/images --annotations data/icdar/test/ground_truth --output data/manifest.csv --limit 50
```

Parameter study, on the training images, because it picks settings:

```powershell
python -m src.parameter_study --images data/icdar/train/images --annotations data/icdar/train/ground_truth --output results/parameter_study
```

Evaluation on the test images. Leave out `--model` for the two hand-filter rows, or add it for the third row:

```powershell
python -m src.evaluate --images data/icdar/test/images --annotations data/icdar/test/ground_truth --output results --model models/char_classifier.json
```

The evaluator writes `metrics.json`, `detections.csv` and `qualitative_examples.png`. The parameter study tries Δ = 3, 5, 7 and max variation = 0.15, 0.25, 0.40 and writes a CSV. These are settings to test, not results.

## Files

```text
README.md
requirements.txt
Start-Dashboard.bat
dashboard/index.html
data/README.md
demo/README.md
src/dashboard.py
src/dataset.py
src/features.py
src/classifier.py
src/train_classifier.py
src/smoke_test.py
src/make_demo.py
src/prepare_data.py
src/evaluate.py
src/parameter_study.py
models/        (created by the training command)
results/
report/report_template.md
```

## Method

The baseline runs MSER on the normal grayscale image only, so it finds light text on a dark background. The main method also runs MSER on the inverted image, which finds dark text on a light background, and then merges duplicate regions. Both methods use the same filters and the same word grouping, so the only difference is the second polarity.

OpenCV's MSER looks for both polarities in one call by default. I turn that off with `setPass2Only(True)` so the two polarities stay separate. After grouping, I drop any box that sits inside a single letter of another word, such as the hole in an "A" or a "4".

With a trained model, the aspect, solidity and stroke filters are replaced by the classifier score. The area and height limits stay. Merging, grouping and the nested-box rule are the same, so the third row differs from the second only in how regions are filtered.

The evaluator matches boxes one-to-one at IoU ≥ 0.5 and reports micro precision, recall and F-measure.

## Report and demo

The report is two A4 pages at most, 11 pt, saved as `report/report.pdf`. I fill in `report/report_template.md` only after the code has produced real metrics. It needs one results table, one figure, the failures I saw, and one limitation. At the demo I have to run the code live and explain every method choice.

`demo/README.md` explains a generated walkthrough image. It is not ICDAR data and it is not a result. `python -m src.make_demo` draws it again.

## Commits and AI use

The course asks for commits on at least four separate days, not one big upload on the last day.

AI use: the course allows AI help if it is cited. I used OpenAI ChatGPT/Codex for the first project scaffolding, code drafts and documentation. I used Anthropic's Claude to help debug the dashboard, fix the MSER polarity setting, handle large photos, write the Windows launcher, write the training code (`src/classifier.py`, `src/train_classifier.py`, `src/smoke_test.py`), and reword this README and the code comments. The course also requires me to explain every part of the code in the demo. I will update this section if I use AI for anything else.

## Results

No results yet. After I train on the ICDAR training images and evaluate on the test images, I will add the table with the baseline, the dual-polarity method and the trained method, plus one figure, here.
