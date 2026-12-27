# Study 1 - 1595 images (795 fake from 63 generators, 800 real), OpenFakeTiny core (test + train top-up, excluding study-5 calibration images). Colab T4, 27 Dec 2026.
(Note: target was 1200 fake but only 795 unique fakes available after exclusions.)
| Detector | Condition | Real ok | Fake caught [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| D3 | original | 96.5% | 71.7% [68.5-74.9] | 0.921 [0.908-0.935] |
| D3 | whatsapp_like_1600_q75 | 97.6% | 59.0% [55.6-62.5] | 0.883 [0.865-0.899] |
| D3 | reshared_3_times | 99.4% | 49.1% [45.4-52.6] | 0.871 [0.852-0.888] |
| D4 | original | 73.5% | 77.5% [74.7-80.3] | 0.832 [0.812-0.852] |
| D4 | whatsapp_like_1600_q75 | 72.9% | 78.5% [75.7-81.3] | 0.822 [0.800-0.843] |
| D4 | reshared_3_times | 78.8% | 77.1% [74.4-79.8] | 0.846 [0.826-0.866] |
## Fake caught by generator release year (original / reshared 3x)
| Released | n | D3 orig | D3 reshare | D4 orig | D4 reshare |
| before 2024 | 15 | 93% | 87% | 87% | 73% |
| 2024 | 128 | 80% | 43% | 73% | 73% |
| 2025 | 300 | 74% | 52% | 83% | 84% |
| 2026 | 324 | 65% | 47% | 73% | 72% |
| unknown | 28 | 79% | 43% | 82% | 86% |
Key line: with ~1,600 images, D3's fake-detection fell from 72% to 49% after three WhatsApp-style reshares (95% CIs do not overlap), and on original files it caught 93% of pre-2024 fakes but only 65% of 2026-generator fakes.
