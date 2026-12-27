# Study 6 - occlusion-sensitivity maps (7x7 grid, mean-colour occlusion; model-agnostic, Grad-CAM-like), D3 and D4, same 500 images. Kaggle CPU, 27 Dec 2026.
## D3: 59 fakes flip to 'real' after 3 reshares; 71 fakes always missed
- mean correlation of evidence map, original vs reshared: 0.62 (n=18 images mapped)
- share of evidence in the central 3x3 cells (centre = 18% of area): 22%
## D4: 4 fakes flip to 'real' after 3 reshares; 67 always missed
- mean correlation of evidence map, original vs reshared: 0.65 (n=16)
- share of evidence in centre: 28%
Reading: evidence is spread across the whole image (close to uniform: 22-28% vs 18% area), i.e. the detectors rely on global texture/noise traces rather than the main object; resharing changes the evidence map substantially (r~0.6), consistent with compression wiping the high-frequency traces. D3 is the fragile one (59 flips) while D4 barely flips (4).
Figures: Kaggle notebook7c03bd61bd Output (D3_*.png, D4_*.png).
