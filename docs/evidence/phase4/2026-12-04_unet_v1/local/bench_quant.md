# LeafTrace Phase 4 FP32 vs INT8 CPU benchmark

- generated: 2026-12-04T05:21:10+00:00
- input: [1, 3, 256, 256], warmup: 10, repeats: 50

| model | size MB | P50 ms | P95 ms | mean ms |
| --- | --- | --- | --- | --- |
| fp32 (leaftrace_unet.onnx) | 13.7773 | 15.987 | 17.043 | 15.125 |
| int8 (leaftrace_unet_int8.onnx) | 3.7279 | 273.907 | 283.007 | 274.587 |
