# LeafTrace Phase 4 Gate C report

- generated: 2026-12-05T08:02:15+00:00
- model: leaftrace_unet.onnx (`b216b37c5ae2446b`)
- val cases: 20, healthy leaves: 100

| method | lesion Dice (point) | 95% CI | MAE pp | CCC |
| --- | --- | --- | --- | --- |
| unet | 0.4216 | [0.3139, 0.5283] | 8.3319 | 0.6137 |
| python_rule | 0.4491 | [0.333, 0.5689] | 5.3926 | 0.8897 |
| always_zero | 0.0 | [0.0, 0.0] | 15.6678 | 0.0 |
| fixed_mean | 0.0 | [0.0, 0.0] | 13.7645 | 0.0 |
| a_star_otsu | 0.3724 | [0.2509, 0.4944] | 16.832 | 0.3158 |

- healthy FP rate: {'point': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.037} (max 0.05)
- Gate C passed: True flags=['NOT_BETTER_THAN_PYTHON_RULE']

- checkpoint selection: metric=real_dice best_epoch=40 real_n=5 real Dice=0.497975 devval Dice=0.886476 devval healthy FP=0.0
- manifest sha256 matches model: True
