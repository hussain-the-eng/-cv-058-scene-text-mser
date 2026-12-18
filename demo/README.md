# Synthetic walkthrough

`synthetic_preview.png` shows the detector on a sign I generated with OpenCV. The top line is light text on a dark panel. The bottom line is dark text on a light panel. Green boxes are the labels for the two lines, found by drawing each line of text alone. Red boxes are MSER detections.

The left side is the positive-only baseline. It finds the light text, but it takes the holes in "O" and "4" for light regions and misses the dark word. The right side uses both polarities and finds both lines.

The picture is not from ICDAR, so its numbers never go in the results. Run `python -m src.make_demo` to draw it again after a change to the detector.
