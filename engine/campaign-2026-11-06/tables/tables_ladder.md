### Qwen3.6-35B IQ3_XXS, fork Vulkan, ladder

| prompt | prompt tokens | prefill tok/s | decode tok/s | reps | VRAM MiB | junction C |
|---|---|---|---|---|---|---|
| 2k | 2001 | 289 to 291 | 23.6 to 25.4 | 3 | 7544.0 | 64.0 |
| 8k | 7703 | 278 to 280 | 20.0 to 22.1 | 3 | 7544.0 | 76.0 |
| 16k | 16782 | 253 to 257 | 22.3 to 24.0 | 2 | 7544.0 | 82.0 |
| 32k | 32367 | 219 to 222 | 19.8 to 20.3 | 2 | 7544.0 | 87.0 |
| 64k | 63887 | 175 | 18.6 | 1 | 7544.0 | 90.0 |
| 128k (prior session, MTP file, same flags) | ~126000 | 130.2 | 17.01 | 1 | - | 88 |

### Flint 40B IQ3_XXS, fork Vulkan, ladder

| prompt | prompt tokens | prefill tok/s | decode tok/s | reps | VRAM MiB | junction C |
|---|---|---|---|---|---|---|
| 2k | 1904 | 232 to 240 | 17.0 to 17.7 | 3 | 7871.0 | 84.0 |
| 8k | 7377 | 211 to 212 | 16.3 to 18.1 | 3 | 7871.0 | 90.0 |
| 16k | 15649 | 192 | 16.2 to 16.8 | 2 | 7871.0 | 90.0 |
| 32k | 30433 | 163 | 16.0 to 16.6 | 2 | 7871.0 | 91.0 |
| 64k | 60301 | 122 | 16.2 | 1 | 7871.0 | 92.0 |
| 128k (prior session, MTP file, same flags) | ~126000 | 84.7 | 12.89 | 1 | - | 88 |
