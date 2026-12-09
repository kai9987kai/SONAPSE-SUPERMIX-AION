# Ultra-Compact Generative Intelligence Report (`AION-NANOFORGE` / `E14`)

## 1. Compact `4 -> 64 -> 320` Sign & Glyph VAE (Station Sign Foundry Protocol)
- Train pixel-mean baseline BCE: `0.5068` -> Trained VAE Holdout BCE: `0.4237`
| Decoder Storage Format | Packed Payload (B) | Gaussian MAE (/255) | Gaussian P99 (/255) | Slider-Grid Max (/255) |
| --- | ---: | ---: | ---: | ---: |
| matrix_INT4 | 11912 | 2.5783 | 10.6457 | 37.7267 |
| row_INT4 | 13440 | 1.6961 | 7.4511 | 27.1686 |
| row_INT8 | 23808 | 0.0873 | 0.3686 | 1.1826 |


## 2. Conditional SPADE / U-Net + PatchGAN Creature Sprite Generator
- Parameters: `47303` | Holdout PSNR: `21.02 dB` (`MAE = 14.859 / 255`)
- Quantised Image-Quality Audit vs FP32 Output: `{"matrix_INT4": {"image_mae_vs_fp32_255": 6.995, "image_psnr_vs_fp32_db": 27.07}, "row_INT4": {"image_mae_vs_fp32_255": 5.9145, "image_psnr_vs_fp32_db": 27.84}, "row_INT8": {"image_mae_vs_fp32_255": 0.228, "image_psnr_vs_fp32_db": 56.69}}`

## 3. Straight-Line Rectified Flow World Model & 3D `.obj` / `glTF 2.0` Asset Export
- Rectified Flow 8-step Euler test MSE: `0.163` vs persistence baseline `0.6115`.
- Exported 3D Neural Heightfield Assets: `{"gltf_bytes": 10879, "gltf_sha256": "b6bc644a414cc018dcb964000394cfb703a24e48da24bc3c3eb2e167814a8f22", "obj_bytes": 16184, "obj_sha256": "d9f4873a5908e7e4b22f18644c5db009c464e0cccc18489545de8e5f9c43a4c5", "triangles": 570, "vertices": 320}`
