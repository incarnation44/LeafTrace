# LeafTrace Phase 4 Gate C report

- generated: 2026-12-04T07:30:28+00:00
- model: leaftrace_unet_best_val_dice.onnx (`238b39ad4c51454b`)
- val cases: 20, healthy leaves: 100

| method | lesion Dice (point) | 95% CI | MAE pp | CCC |
| --- | --- | --- | --- | --- |
| unet | 0.4344 | [0.3372, 0.5343] | 7.2056 | 0.7296 |
| python_rule | 0.4491 | [0.333, 0.5689] | 5.3926 | 0.8897 |
| always_zero | 0.0 | [0.0, 0.0] | 15.6678 | 0.0 |
| fixed_mean | 0.0 | [0.0, 0.0] | 13.7645 | 0.0 |
| a_star_otsu | 0.3549 | [0.2389, 0.4726] | 16.5789 | 0.3119 |

- healthy FP rate: {'point': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.037} (max 0.05)
- Gate C passed: True flags=['NOT_BETTER_THAN_PYTHON_RULE']

- checkpoint selection: metric=real_dice best_epoch=14 real_n=5 real Dice=0.528127 devval Dice=0.835639 devval healthy FP=0.019608
- manifest sha256 matches model: True
