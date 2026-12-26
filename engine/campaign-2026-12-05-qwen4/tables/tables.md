### S0-smoke

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| S0_up_n30 | 2k | 1973 | 205-244 | 15.3-15.8 | 2 | 2-4 | 95.0 | 4984.0 |

### FIT

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| FIT_up_n24 | 2k | 1973 | 371-374 | 16.8-18.0 | 2 | 0 | 85.0 | 7723.0 |
| FIT_up_n22 | 2k | 1973 | 230-355 | 18.9-19.5 | 2 | 0-3 | 97.0 | 8164.0 |
| FIT_up_n20 | 2k | 1973 | 68-86 | 13.1-14.0 | 2 | 0-8 | 94.0 | 8047.0 |

### AV-avalon

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| AV_n24_cacheoff | 2k | FAILED | watchdog Remote end closed connection without resp |  |  |  |  |  |
| AV_fit_cacheauto | 2k | 1973 | 114 | 1.7 | 1 | 27 | 100.0 | 7915.0 |
| AV_n24_cacheon | 2k | 1973 | 166 | 2.8 | 1 | 5 | 98.0 | 8159.0 |

### PROF

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| PROF_up_n24_vkperf | 2k | 1973 | 354 | 15.2 | 1 | 0 | 82.0 | 6599.0 |
| PROF_up_n40 | load | FAILED | server failed to start PROF_up_n40 |  |  |  |  |  |
| PROF_up_n40 | load | FAILED | server failed to start PROF_up_n40 |  |  |  |  |  |
| PROF_up_n24_t6 | 2k | 1973 | 370-372 | 16.1-16.2 | 2 | 0 | 92.0 | 6615.0 |
| PROF_up_n24_t16 | 2k | 1973 | 314-366 | 13.5-14.0 | 2 | 0-1 | 96.0 | 6615.0 |

### FU-fusion

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| FU_up_n24_1032 | 2k | 1973 | 174-194 | 16.5 | 2 | 5-6 | 102.0 | 7744.0 |
| FU_up_n24_1032 | 3 prompts x256 | 1517 | 159-304 | 11.6-16.3 | 3 | 0-12 | 102.0 | 7744.0 |
| FU_upf_n24_1035 | 2k | 1973 | 162-195 | 17.5-17.9 | 2 | 5-7 | 101.0 | 7795.0 |
| FU_upf_n24_1035 | 3 prompts x256 | 1517 | 172-256 | 13.4-17.2 | 3 | 0-10 | 102.0 | 7795.0 |
| FU_up_n24_1037 | 2k | 1973 | 176-193 | 16.8-17.5 | 2 | 5-6 | 102.0 | 7739.0 |
| FU_up_n24_1037 | 3 prompts x256 | 1517 | 157-312 | 15.3-17.1 | 3 | 0-9 | 102.0 | 7739.0 |
| FU_upf_n24_1040 | 2k | 1973 | 177-216 | 17.6-18.3 | 2 | 4-6 | 101.0 | 7795.0 |
| FU_upf_n24_1040 | 3 prompts x256 | 1517 | 158-291 | 16.3-18.5 | 3 | 0-9 | 102.0 | 7795.0 |

### ST-strata

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| ST_smoke_p2k | tok_p2k.txt | 0 | - | - | 2 | 9-14 | 96.0 | 7781.0 |
| ST_p2k_minp099 | tok_p2k.txt | 0 | - | - | 1 | 13 | 95.0 | 7781.0 |
| ST_d2kc_minp099 | tok_d2k_c.txt | 0 | - | - | 1 | 20 | 95.0 | 7781.0 |

### MC

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| MC_upf_n24_ub1024_c0 | 3 prompts x256 | 1517 | 175-291 | 13.8-17.8 | 2 | 0-9 | 100.0 | 7794.0 |
| MC_upf_n24_ub1024_c448 | 2k | 1973 | 92 | 13.8 | 2 | 0 | 92.0 | 7569.0 |
| MC_upf_n24_ub1024_c448 | 3 prompts x256 | 1517 | 81-89 | 13.4-13.8 | 3 | 0 | 91.0 | 7569.0 |
| MC_upf_n24_ub1024_c640 | 2k | 1973 | 92 | 14.0-14.4 | 2 | 0 | 88.0 | 7761.0 |
| MC_upf_n24_ub1024_c640 | 3 prompts x256 | 1517 | 82-90 | 13.7-14.6 | 3 | 0 | 88.0 | 7761.0 |

### UB

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| UB_upf_n24_ub512 | 2k | 1973 | 193-256 | 15.6-18.9 | 3 | 0-3 | 98.0 | 7491.0 |
| UB_upf_n24_ub512 | 8k | 7513 | 174-176 | 17.8-18.1 | 2 | 14 | 98.0 | 7496.0 |
| UB_upf_n24_ub2048 | 2k | 1973 | 277-424 | 16.5-19.1 | 3 | 0-3 | 94.0 | 7855.0 |
| UB_upf_n24_ub2048 | 8k | 7513 | 254-267 | 16.7-17.5 | 2 | 11-12 | 96.0 | 7872.0 |
| UB_upf_n24_ub1024 | 2k | 1973 | 243-346 | 15.9-19.2 | 3 | 0-3 | 98.0 | 7795.0 |
| UB_upf_n24_ub1024 | 8k | 7513 | 223-225 | 17.8 | 2 | 12 | 97.0 | 7803.0 |

### CX

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| CX_upf_c65536_n22 | 2k | FAILED | watchdog Remote end closed connection without resp |  |  |  |  |  |
| CX_upf_c65536_n22 | 3 prompts x256 | 1517 | 189-300 | 15.9-18.4 | 3 | 0-7 | 101.0 | 7519.0 |
| CX_upf_c32768_n22 | 2k | 1973 | 177-197 | 19.8-19.9 | 2 | 5-6 | 102.0 | 7204.0 |
| CX_upf_c32768_n22 | 3 prompts x256 | 1517 | 174-300 | 17.1-19.2 | 3 | 0-8 | 100.0 | 7204.0 |
| CX_upf_c32768_n21 | 2k | 1973 | 196 | 18.8-20.5 | 2 | 5 | 101.0 | 7436.0 |
| CX_upf_c32768_n21 | 3 prompts x256 | 1517 | 174-301 | 16.9-20.2 | 3 | 0-8 | 101.0 | 7436.0 |
| CX_upf_c32768_n20_ub2048 | 2k | FAILED | watchdog Remote end closed connection without resp |  |  |  |  |  |
| CX_upf_c32768_n20_ub2048 | 3 prompts x256 | 1517 | 237-396 | 17.4-20.3 | 3 | 0-6 | 101.0 | 7977.0 |
| CX_upf_c32768_n19_ub2048 | 2k | 1973 | 208-210 | 20.2-21.2 | 2 | 5 | 102.0 | 8163.0 |
| CX_upf_c32768_n19_ub2048 | 3 prompts x256 | 1517 | 207-399 | 19.1-21.4 | 3 | 0-6 | 100.0 | 8163.0 |

### SUB

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| SUB_upf_n24_nps30 | 2k | 1973 | 193-194 | 18.0-19.3 | 2 | 5 | 100.0 | 7795.0 |
| SUB_upf_n24_nps30 | 3 prompts x256 | 1517 | 47-293 | 18.1-18.5 | 3 | 0-2 | 97.0 | 7795.0 |
| SUB_upf_n24_nps300 | 3 prompts x256 | 1517 | 177-293 | 17.7 | 2 | 0-5 | 96.0 | 7794.0 |
| SUB_upf_n24_nps100 | 2k | 1973 | 176-194 | 17.3-17.5 | 2 | 5-6 | 102.0 | 7795.0 |
| SUB_upf_n24_nps100 | 3 prompts x256 | 1517 | 159-294 | 16.0-18.0 | 3 | 0-9 | 101.0 | 7795.0 |

### TH

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| TH_upf_n24_ub2048_t6 | 2k | 1973 | 215-218 | 16.9-17.1 | 2 | 5 | 102.0 | 7856.0 |
| TH_upf_n24_ub2048_t6 | 3 prompts x256 | 1517 | 212-381 | 15.1-17.5 | 3 | 0-7 | 102.0 | 7856.0 |
| TH_upf_n24_ub2048_t8 | 2k | 1973 | 241-243 | 17.8-18.3 | 2 | 4 | 101.0 | 7857.0 |
| TH_upf_n24_ub2048_t8 | 3 prompts x256 | 1517 | 51-379 | 17.7-18.0 | 3 | 0-2 | 96.0 | 7857.0 |
| TH_upf_n24_ub2048_t7 | 2k | FAILED | watchdog Remote end closed connection without resp |  |  |  |  |  |
| TH_upf_n24_ub2048_t7 | 3 prompts x256 | 1517 | 231-382 | 15.6-18.0 | 3 | 0-6 | 101.0 | 7856.0 |

### L-ladder

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| L_upf_n24_ub2048 | 2k | 1973 | 243-357 | 15.3-19.0 | 3 | 1-4 | 92.0 | 7855.0 |
| L_upf_n24_ub2048 | 8k | 7513 | 233-236 | 17.6-19.3 | 2 | 15 | 93.0 | 7872.0 |
| L_upf_n24_ub2048 | 16k | 16781 | 219-221 | 16.9-17.0 | 2 | 33-35 | 94.0 | 7908.0 |
| L_upf_n24_ub2048 | 32k | 32127 | 195 | 16.4 | 1 | 77 | 93.0 | 7968.0 |
| L_upf_n24_ub2048 | 64k | 61892 | 146 | 10.3 | 1 | 162 | 94.0 | 8086.0 |
| L_upf_n24_ub2048_c100k | 100k | 97338 | 100 | 4.3 | 1 | 264 | 95.0 | 8132.0 |
| L_upf_n24_ub2048_128k | 128k | FAILED | HTTP Error 500: Internal Server Error |  |  |  |  |  |
| L_upf_n24_ub1024_128k | 128k | 121075 | 134 | 13.7 | 1 | 376 | 93.0 | 8026.0 |
| L_up_n24_ub1024 | 2k | 1973 | 194-315 | 16.7-17.5 | 3 | 1-5 | 94.0 | 7737.0 |
| L_up_n24_ub1024 | 8k | 7513 | 180-182 | 16.1-16.4 | 2 | 20 | 96.0 | 7746.0 |
| L_up_n24_ub1024 | 16k | 16781 | 179-182 | 15.8 | 2 | 40-42 | 95.0 | 7764.0 |
| L_up_n24_ub1024 | 32k | 32127 | 139 | 16.7 | 1 | 60 | 93.0 | 7794.0 |

### SUB2

| config | prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | peak jct C | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| SUB2_upf_n24_ub2048_nps30_1302 | 2k | 1973 | 215-218 | 17.8-18.5 | 2 | 5 | 98.0 | 7855.0 |
| SUB2_upf_n24_ub2048_nps30_1302 | 3 prompts x256 | 1517 | 152-310 | 11.5-15.7 | 3 | 3-17 | 98.0 | 7855.0 |
| SUB2_upf_n24_ub2048_nps100_1304 | 2k | 1973 | 216-240 | 17.3-18.2 | 2 | 4-5 | 98.0 | 7855.0 |
| SUB2_upf_n24_ub2048_nps100_1304 | 3 prompts x256 | 1517 | 178-311 | 12.2-17.1 | 3 | 1-13 | 99.0 | 7855.0 |
| SUB2_upf_n24_ub2048_nps30_1307 | 2k | 1973 | 215-217 | 17.7-19.8 | 2 | 5 | 98.0 | 7855.0 |
| SUB2_upf_n24_ub2048_nps30_1307 | 3 prompts x256 | 1517 | 190-313 | 12.5-17.1 | 3 | 1-13 | 97.0 | 7855.0 |
| SUB2_upf_n24_ub2048_nps100_1309 | 2k | 1973 | 243-245 | 14.0-19.9 | 2 | 4-5 | 98.0 | 7855.0 |
| SUB2_upf_n24_ub2048_nps100_1309 | 3 prompts x256 | 1517 | 193-312 | 13.0-17.2 | 3 | 1-12 | 98.0 | 7855.0 |

### quality

| config | ppl prose | ppl docs | ppl code | code check |
|---|---|---|---|---|
| FUQ_upf | 5.0107 +/-0.27365 | 4.8255 +/-0.24780 | 2.0718 +/-0.07646 | 6/6 |
| FUQ_up | 5.0234 +/-0.27413 | 4.8151 +/-0.24680 | 2.0740 +/-0.07665 | 6/6 |
