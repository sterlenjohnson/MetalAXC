#ifndef SG_PACE_H
#define SG_PACE_H
// Call after each step of a long prompt with the seconds it kept the GPU busy.
// Idles so that macOS does not cut the clocks as hard. SG_PACE=auto (default):
// 75% busy while cpu_thermal_level is 100 or more;
// SG_PACE=F (0.3..1): that busy share from SG_PACE_AFTER seconds on (default
// 60); SG_PACE=1 or 0: never.
void sg_pace(double busy_s);
#endif
