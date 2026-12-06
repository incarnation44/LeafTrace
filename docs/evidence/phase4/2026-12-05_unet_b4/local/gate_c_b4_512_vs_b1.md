# LeafTrace Phase 4 Gate C report

- generated: 2026-12-05T08:14:32+00:00
- model: leaftrace_unet.onnx (`b1f84f6de539d446`)
- val cases: 20, healthy leaves: 100

| method | lesion Dice (point) | 95% CI | MAE pp | CCC |
| --- | --- | --- | --- | --- |
| unet | 0.462 | [0.3588, 0.5653] | 5.7687 | 0.8466 |
| python_rule | 0.4491 | [0.333, 0.5689] | 5.3926 | 0.8897 |
| always_zero | 0.0 | [0.0, 0.0] | 15.6678 | 0.0 |
| fixed_mean | 0.0 | [0.0, 0.0] | 13.7645 | 0.0 |
| a_star_otsu | 0.3444 | [0.2287, 0.4639] | 17.7992 | 0.2395 |

- vs baseline leaftrace_unet.onnx (`f3780374c8586f99`, Dice 0.4826): paired Dice diff -0.0206 [-0.0685, 0.0146]

- healthy FP rate: {'point': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.037} (max 0.05)
- Gate C passed: True flags=[]

- checkpoint selection: metric=real_dice best_epoch=15 real_n=5 real Dice=0.495471 devval Dice=0.89553 devval healthy FP=0.0
- manifest sha256 matches model: True
