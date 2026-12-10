# LeafTrace Phase 4 Gate C report

- generated: 2026-12-10T05:49:27+00:00
- model: leaftrace_unet_last.onnx (`16c7e39e334a3276`)
- val cases: 20, healthy leaves: 100

| method | lesion Dice (point) | 95% CI | MAE pp | CCC |
| --- | --- | --- | --- | --- |
| unet | 0.6261 | [0.5298, 0.7207] | 3.5013 | 0.9572 |
| python_rule | 0.4491 | [0.333, 0.5689] | 5.3926 | 0.8897 |
| always_zero | 0.0 | [0.0, 0.0] | 15.6678 | 0.0 |
| fixed_mean | 0.0 | [0.0, 0.0] | 13.7437 | -0.0 |
| a_star_otsu | 0.4543 | [0.3174, 0.5928] | 16.7591 | 0.3426 |

- vs baseline leaftrace_unet.onnx (`508f74e1d06a190f`, Dice 0.5859): paired Dice diff 0.0402 [-0.0067, 0.0959]

- healthy FP rate: {'point': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.037} (max 0.05)
- Gate C passed: True flags=[]

- checkpoint selection: metric=real_dice best_epoch=4 real_n=5 real Dice=0.573053 devval Dice=0.805345 devval healthy FP=0.0
- manifest sha256 matches model: True
