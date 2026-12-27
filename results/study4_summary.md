# Study 4 - medical (chest X-ray): 300 real (hf-vision/chest-xray-pneumonia test) vs 300 AI-generated (chimbiwide SD2.1+DreamBooth), threshold 0.5. Kaggle CPU, 27 Dec 2026.
All images grayscale->RGB, longest side 512 px, JPEG q95 ("format_matched").
| Detector | Condition | Real ok | Fake caught | Balanced | AUC |
|---|---|---|---|---|---|
| D3 haywoodsloan | format_matched | 89.7% | 4.3% | 47.0% | 0.609 |
| D3 | whatsapp | 90.0% | 8.0% | 49.0% | 0.656 |
| D3 | reshared_3x | 93.3% | 7.7% | 50.5% | 0.706 |
| D4 Ateeqq | format_matched | 98.0% | 32.7% | 65.3% | 0.849 |
| D4 | whatsapp | 98.3% | 30.3% | 64.3% | 0.877 |
| D4 | reshared_3x | 99.3% | 24.3% | 61.8% | 0.918 |
| umm-maybe | format_matched | 99.7% | 1.0% | 50.3% | 0.748 |
| Organika sdxl | format_matched | 3.7% | 100.0% | 51.8% | 0.695 |
| dima806 | format_matched | 0.7% | 100.0% | 50.3% | 0.588 |
| prithivMLmods | format_matched | 98.3% | 4.3% | 51.3% | 0.765 |
| Smogy | format_matched | 98.7% | 11.7% | 55.2% | 0.794 |
(whatsapp / reshared rows for the last five are in the Kaggle log; all stay at ~50% balanced accuracy.)
Small logistic head on frozen D3/D4 features, 5-fold CV: 100% / 100%, AUC 1.000.
!! CAVEAT (confound, not a real result): real X-rays are rectangular (e.g. 1432x1016) while every synthetic X-ray is 512x512 square; aspect ratio survives "format matching", so the head can separate the two sources by shape/source artefacts alone. Treat the 100% as a dataset-shortcut warning, NOT detector success. Re-run (Study 4b) with square centre-crop of both classes before scoring.
Robust finding: natural-image AI detectors used as released do NOT transfer to medical images: best balanced accuracy 65% (D4), most at chance (~50%), several flag everything as fake or everything as real.
