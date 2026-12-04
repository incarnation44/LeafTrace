# LeafTrace Phase 4 Gate C report

- generated: 2026-12-04T05:19:53+00:00
- model: leaftrace_unet.onnx (`781c82263ffcbb72`)
- val cases: 20, healthy leaves: 100

| method | lesion Dice (point) | 95% CI | MAE pp | CCC |
| --- | --- | --- | --- | --- |
| unet | 0.3778 | [0.279, 0.4854] | 9.8845 | 0.4879 |
| python_rule | 0.4491 | [0.333, 0.5689] | 5.3926 | 0.8897 |
| always_zero | 0.0 | [0.0, 0.0] | 15.6678 | 0.0 |
| fixed_mean | 0.0 | [0.0, 0.0] | 13.7645 | 0.0 |
| a_star_otsu | 0.3664 | [0.245, 0.4879] | 17.5321 | 0.2779 |

- healthy FP rate: {'point': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.037} (max 0.05)
- Gate C passed: True flags=['NOT_BETTER_THAN_PYTHON_RULE']
