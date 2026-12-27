# Study 4b - medical, square centre-crop to 512x512 for BOTH classes (removes aspect-ratio cue), 300 real vs 300 synthetic chest X-rays. Kaggle CPU, 27 Dec 2026.
| Detector | Condition | Real ok | Fake caught | Balanced | AUC |
|---|---|---|---|---|---|
| D3 | format_matched | 92.3% | 4.3% | 48.3% | 0.748 |
| D3 | whatsapp | 91.3% | 8.0% | 49.7% | 0.775 |
| D3 | reshared 3x | 92.0% | 7.7% | 49.8% | 0.752 |
| D4 | format_matched | 99.7% | 32.7% | 66.2% | 0.847 |
| D4 | whatsapp | 99.3% | 30.3% | 64.8% | 0.852 |
| D4 | reshared 3x | 100.0% | 24.3% | 62.2% | 0.860 |
Small logistic head on frozen features (5-fold CV): D3 100/100 AUC 1.000; D4 98.7/99.0 AUC 0.999.
Reading: removing the shape cue did not change the picture. Detectors used as released still fail (<=66% balanced). The frozen features still separate the two SOURCES almost perfectly, but with one real and one synthetic source this may reflect source/resampling fingerprints (reals downsampled from ~1400 px, fakes native 512 px; different hospital/pipeline) rather than a general "AI X-ray" signal. Claim only: frozen detector features carry strong source-specific signal; generalisation to other medical generators is untested.
