# Study 2 - 7 public detectors (1 failed to load), same 500 images (200 real / 300 fake), threshold 0.5. Colab T4, 27 Dec 2026.
| Detector | Condition | Real ok | Fake caught | Balanced | AUC |
|---|---|---|---|---|---|
| haywoodsloan/ai-image-detector-deploy (D3) | original | 98.5% | 76.0% | 87.2% | 0.937 |
| D3 | whatsapp | 99.0% | 67.0% | 83.0% | 0.908 |
| D3 | reshared_3x | 99.5% | 56.7% | 78.1% | 0.897 |
| Ateeqq/ai-vs-human-image-detector (D4) | original | 82.5% | 76.7% | 79.6% | 0.870 |
| D4 | whatsapp | 85.0% | 77.7% | 81.3% | 0.855 |
| D4 | reshared_3x | 90.0% | 76.3% | 83.2% | 0.882 |
| umm-maybe/AI-image-detector | original | 83.0% | 30.3% | 56.7% | 0.572 |
| umm-maybe | whatsapp | 91.0% | 24.7% | 57.8% | 0.615 |
| umm-maybe | reshared_3x | 91.5% | 27.3% | 59.4% | 0.634 |
| Organika/sdxl-detector | original | 76.0% | 60.3% | 68.2% | 0.726 |
| Organika | whatsapp | 60.0% | 71.0% | 65.5% | 0.684 |
| Organika | reshared_3x | 62.5% | 66.3% | 64.4% | 0.695 |
| dima806/ai_vs_real_image_detection | original | 29.0% | 92.0% | 60.5% | 0.756 |
| dima806 | whatsapp | 31.5% | 91.3% | 61.4% | 0.759 |
| dima806 | reshared_3x | 36.0% | 91.7% | 63.8% | 0.760 |
| Nahrawy/AIorNot | - | failed to load (processor config error) | | | |
| prithivMLmods/Deep-Fake-Detector-v2-Model | original | 9.5% | 99.0% | 54.2% | 0.826 |
| prithivMLmods | whatsapp | 9.5% | 99.3% | 54.4% | 0.821 |
| prithivMLmods | reshared_3x | 7.0% | 99.0% | 53.0% | 0.817 |
| Smogy/SMOGY-Ai-images-detector | original | 90.0% | 65.0% | 77.5% | 0.843 |
| Smogy | whatsapp | 77.0% | 65.3% | 71.2% | 0.772 |
| Smogy | reshared_3x | 78.0% | 62.0% | 70.0% | 0.742 |
Key: no public detector is both accurate and robust. Several look good on one class only (dima806/prithiv flag almost everything as fake: real ok 7-36%). Best balanced remains D3 on originals (87%), which drops to 78% after resharing. umm-maybe (2022) catches only ~30% of modern fakes. Note: Smogy is fine-tuned from Organika (not independent).
