#ifndef SENGINE_METAL_PROBE_H
#define SENGINE_METAL_PROBE_H

// Empirical Metal/RDNA1 capability probe: device selection, driver limits,
// VRAM and host allocation ceilings. Returns 0 on success.
int sg_metal_probe(void);

#endif
