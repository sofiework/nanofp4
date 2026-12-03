# KV cache quantization: KL vs bf16 KV

10 sequences x 16384 tokens = 163840 positions per config; Qwen3-32B NVFP4 weights, teacher-forced decode.

| metric | bf16 vs FP8 | bf16 vs NVFP4 |
|---|---|---|
| mean KL | 6.517e-03 | 4.519e-02 |
| median KL | 2.792e-04 | 3.104e-03 |
| p99 KL | 7.501e-02 | 5.912e-01 |
| max KL | 2.645e+01 | 2.449e+01 |
| top-1 agreement | 97.99% | 94.04% |

Mean KL per domain:

| domain | n | FP8 | NVFP4 |
|---|---|---|---|
| code | 4 | 5.716e-03 | 3.075e-02 |
| doc | 3 | 1.089e-02 | 8.578e-02 |
| reasoning | 3 | 3.215e-03 | 2.384e-02 |

Mean NLL of the next reference token (nats; last position excluded):

| bf16 | FP8 | NVFP4 |
|---|---|---|
| 0.7436 | 0.7483 | 0.7779 |

Per sequence (mean KL):

| sequence | domain | FP8 | NVFP4 |
|---|---|---|---|
| code_numpy_lib | code | 6.353e-03 | 4.588e-02 |
| code_transformers_gen | code | 3.827e-03 | 2.442e-02 |
| doc_moby_dick | doc | 1.065e-02 | 7.876e-02 |
| doc_pride_and_prejudice | doc | 1.029e-02 | 8.180e-02 |
| reason_logic | reasoning | 4.282e-03 | 2.793e-02 |
| code_torch_nn | code | 5.896e-03 | 3.250e-02 |
| doc_origin_of_species | doc | 1.172e-02 | 9.676e-02 |
| reason_math | reasoning | 2.415e-03 | 1.927e-02 |
| code_triton_lang | code | 6.789e-03 | 2.021e-02 |
| reason_code | reasoning | 2.947e-03 | 2.431e-02 |

![KL by position](kl_by_position.png)

Error bars: ±1 std across sequences of the per-sequence 1K-bucket mean; no lower whisker where std >= mean (log axis).
