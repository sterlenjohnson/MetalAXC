# RDNA1 references for the Radeon Pro 5600M (Navi 12, gfx1011)

Saved 2026-12-07 for the Qwen4 shader work (fusing the small decode ops, tuning the mat-vec kernels).
The PDFs are not committed (AMD's license forbids redistributing the ISA guide); re-download them from the links below.

| file | what | source |
|---|---|---|
| `rdna1-isa.pdf` | "RDNA 1.0" Instruction Set Architecture Reference Guide (297 pages): instructions, wave32/wave64, LDS, memory model, dot instructions | [amd.com](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna-shader-instruction-set-architecture.pdf) (redirects to docs.amd.com; direct: `https://docs.amd.com/api/khub/documents/mU0vhV4IgdmIWSgRqlt70g/content`) |
| `rdna-architecture-gpuopen.pdf` | AMD's RDNA architecture developer presentation (55 slides): workgroup processor, wave32, caches | [GPUOpen](https://gpuopen.com/download/RDNA_Architecture_public.pdf) |
| `rdna-performance-guide.txt` | GPUOpen RDNA Performance Guide, text copy (occupancy, wave32 vs wave64, LDS, barriers, memory access) | [GPUOpen](https://gpuopen.com/learn/rdna-performance-guide/) |

Not saved: AMD's RDNA whitepaper (Aug 2019); AMD hosts no direct PDF any more, only third-party copies.

This machine: 5600M = Navi 12, 40 CUs, 8 GB HBM2 at 394 GB/s, top DPM clocks 1145 MHz core / 770 MHz memory, 50 W cap.
