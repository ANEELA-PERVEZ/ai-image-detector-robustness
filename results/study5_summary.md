# Study 5 - low-cost fixes (detectors unchanged), same 500 test images; calibration/training on 750 separate train-split images (+1 random compressed copy each). Kaggle CPU, 27 Dec 2026.
Calibrated thresholds: D3 0.0705, D4 0.9988.
| Method | Condition | Real ok | Fake caught | Balanced | AUC |
|---|---|---|---|---|---|
| D3 baseline 0.5 | original | 98.5 | 76.0 | 87.2 | 0.937 |
| D3 A calibrated | original | 95.0 | 79.7 | 87.3 | 0.937 |
| D3 baseline | whatsapp | 99.0 | 67.0 | 83.0 | 0.908 |
| D3 A | whatsapp | 96.0 | 72.0 | 84.0 | 0.908 |
| D3 A+B | whatsapp | 96.5 | 72.3 | 84.4 | 0.908 |
| D3 baseline | screenshot+WA | 98.0 | 63.0 | 80.5 | 0.919 |
| D3 A | screenshot+WA | 97.5 | 69.3 | 83.4 | 0.919 |
| D3 A+B | screenshot+WA | 97.5 | 70.0 | 83.7 | 0.919 |
| D3 baseline | reshared 3x | 99.5 | 56.7 | 78.1 | 0.897 |
| D3 A | reshared 3x | 98.5 | 64.3 | 81.4 | 0.897 |
| D3 A+B | reshared 3x | 98.0 | 63.7 | 80.8 | 0.893 |
| D3 C head | reshared 3x | 85.0 | 62.7 | 73.8 | 0.822 |
| D4 baseline | reshared 3x | 90.0 | 76.3 | 83.2 | 0.882 |
| D4 A | reshared 3x | 95.0 | 67.0 | 81.0 | 0.882 |
| D4 B recompress | reshared 3x | 92.0 | 77.0 | 84.5 | 0.904 |
| D4 C head | reshared 3x | 77.0 | 71.0 | 74.0 | 0.815 |
| D fused head D3+D4 | reshared 3x | 84.5 | 67.3 | 75.9 | 0.843 |
| D4 baseline | original | 82.5 | 76.7 | 79.6 | 0.870 |
| D4 B | original | 85.0 | 77.7 | 81.3 | 0.855 |
| D fused | original | 83.5 | 76.0 | 79.8 | 0.880 |
Key: (A) a recalibrated threshold for D3 recovers 7.6 points of fake detection after 3 reshares (56.7 -> 64.3%) at a 1-point cost on real images, and 6.3 points for screenshot+WhatsApp; but a gap to originals (79.7%) remains. (B) recompressing inputs helps D4 a little (+1.3 bal). (C/D) small logistic heads on frozen features trained with compression augmentation did NOT help (balanced 72-81%, worse than baseline) - the 750-image training set did not generalise to the test images.
