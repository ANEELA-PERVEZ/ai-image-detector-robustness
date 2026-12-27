# Study 3 – realistic social-media processing (simulations), 500 images (200 real / 300 fake, 16 generators), seed 42
Threshold 0.5. Columns: real correctly real | fake correctly fake | balanced acc | AUC
## D3 haywoodsloan/ai-image-detector-deploy
original 98.5 | 76.0 | 87.2 | 0.937
whatsapp_like_1600_q75 99.0 | 67.0 | 83.0 | 0.908
facebook_like_2048_q71 98.5 | 66.0 | 82.2 | 0.910
instagram_like_4x5_1080_q80 99.0 | 71.0 | 85.0 | 0.931
center_crop_70pct 98.5 | 76.3 | 87.4 | 0.947
downscale_50pct 93.5 | 76.0 | 84.8 | 0.909
screenshot_then_whatsapp 98.0 | 63.0 | 80.5 | 0.919
reshared_3_times 99.5 | 56.7 | 78.1 | 0.897
## D4 Ateeqq/ai-vs-human-image-detector
original 82.5 | 76.7 | 79.6 | 0.870
whatsapp_like_1600_q75 85.0 | 77.7 | 81.3 | 0.855
facebook_like_2048_q71 85.5 | 77.7 | 81.6 | 0.859
instagram_like_4x5_1080_q80 82.5 | 71.3 | 76.9 | 0.839
center_crop_70pct 86.5 | 71.0 | 78.8 | 0.845
downscale_50pct 76.0 | 76.7 | 76.3 | 0.844
screenshot_then_whatsapp 83.5 | 70.7 | 77.1 | 0.834
reshared_3_times 90.0 | 76.3 | 83.2 | 0.882
