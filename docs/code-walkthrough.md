# How my code works

I wrote this to prepare for the demo. It goes through the program in the order the data moves, and it ends with the questions I expect.

## The idea

A photo of a sign goes in. Boxes around the words come out. I do it in four steps: find regions that might be letters, throw away the ones that don't look like letters, join the letters that line up into words, and compare my boxes with the correct ones.

## Step 1: find regions with MSER (`src/features.py`, `_collect_regions`)

MSER stands for Maximally Stable Extremal Regions. Picture the grayscale image and a brightness threshold that moves from dark to bright. At each level, some blobs of connected pixels are above the threshold. A blob that barely changes in size over a range of levels is "stable". Letters on a sign are usually like that, because their edges are sharp.

Two settings matter:
- **Δ (delta)** is how big a step in brightness I use to judge stability. Default 5.
- **max variation** is how much a blob's size may change across that step and still count as stable. Lower is stricter. Default 0.25.

MSER finds light blobs on a dark background. To find dark text on a light background, I run it again on the inverted image. That is the "dual polarity" part. The baseline runs only the first pass, and the full method runs both. OpenCV does both polarities in one call by default, so I call `setPass2Only(True)` to keep them apart.

## Step 2: keep only letter-like regions

By default (`passes_hand_filters`), a region must have a sensible height, a width-to-height ratio between 0.08 and 1.2, a solidity of at least 0.15 (how much of its convex outline it fills), and a stroke width that is a reasonable share of its height. The stroke width comes from a distance transform: for each pixel inside the region, how far it is from the nearest background pixel. Twice the median of that is the stroke width.

Duplicates are removed next (`_deduplicate`). MSER often gives several nearly identical regions for one letter, so two boxes with an IoU of 0.9 or more count as one, and I keep the one with the better solidity (or, with a trained model, the better score).

## Step 3: group letters into words (`group_characters`)

Two letters belong together if they are close horizontally (the gap is at most 1.8 times their height), have similar heights (ratio at most 2.5), sit on about the same line, and have a similar stroke width (ratio at most 3). I connect pairs that pass with a union-find structure. Each connected set of at least two letters becomes one word box. One more rule drops a box that sits inside a single letter of another word, such as the hole in an "A".

## Step 4: score the boxes (`src/evaluate.py`)

A detected box counts as correct if its IoU with a label box is at least 0.5. IoU is the overlap area divided by the combined area of the two boxes. Each label can be matched only once (`match_counts`). Then:
- **Precision** = correct boxes / all boxes I drew.
- **Recall** = correct boxes / all label boxes.
- **F-measure** = the harmonic mean of the two.

I add up the counts over all images before dividing (micro averaging). Boxes labeled `###` are don't-care regions and are ignored.

## The training part (`src/classifier.py`, `src/train_classifier.py`)

My professor asked for training. MSER itself has nothing to learn, so I train the part that decides "letter or not". Instead of the limits I chose by hand in step 2, a logistic regression reads eight numbers about each region and gives a score between 0 and 1. A region is kept if the score is at least 0.5.

The eight numbers are: log of width over height, height compared with the image, solidity, how much of its box the region fills, stroke width over height, how much the stroke width varies, number of holes, and outline length.

How logistic regression works, in one paragraph: each number is standardized, multiplied by a weight, and added up with a bias. A sigmoid curve squeezes the total into 0 to 1. Training finds the weights that make the scores match the labels best. I use Newton's method with a small L2 penalty, and I give both classes equal total weight because non-letters outnumber letters by a lot.

Where the labels come from (`label_region`): a region is a letter if at least 80% of it sits inside a ground-truth word box and its height is 0.4 to 1.2 times the box height. It is a non-letter if it overlaps no word box by more than 10%. Anything in between is left out. 80% of the training images fit the model and 20% check it, split by image.

## Questions I expect

**Why MSER and not a neural network?** It needs no training data to run, it is fast, and I can explain every step. The weakness is that it needs clear edges and fails on blur and low contrast.

**What is the difference between the baseline and the main method?** One extra pass on the inverted image. It adds dark text on light backgrounds.

**Why is the second row better, or not?** Only the measured numbers answer this. I report them whether they look good or not.

**Why do you not test on the training images?** A model scores well on images it learned from. The test images must be unseen.

**What did you tune, and on what?** Δ and max variation, in a small grid (`src/parameter_study.py`), on the training images only.

**What does the trained model not fix?** Grouping. If letters in a word are too far apart or too different in size, the word breaks into pieces, and the filter cannot help with that.

**What are the limits?** Curved or rotated text, very small text, heavy blur, and scripts where letters connect. My grouping assumes horizontal lines of separate letters.
