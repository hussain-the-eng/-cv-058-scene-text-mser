# Dataset setup

My assignment uses the ICDAR 2013 Robust Reading Focused Scene Text dataset. The download page needs a free account. I download the image package and the word-box label package myself and keep the original files out of this repository.

I put the training package and the test package in separate folders, because I train on one and score on the other:

```text
data/icdar/train/images/
data/icdar/train/ground_truth/
data/icdar/test/images/
data/icdar/test/ground_truth/
```

The code reads common ICDAR label names such as `gt_img_1.txt` and `img_1.txt`. The numbers in a line can be separated by commas, spaces or both. It accepts boxes with four coordinates and quadrilaterals with eight coordinates, and turns the quadrilaterals into enclosing rectangles for the IoU 0.5 check. A box labeled `###` is a don't-care region and is ignored.

The course brief names a 233-image test set. I check that my package has matching labels for it before I say all 233 images were evaluated.
