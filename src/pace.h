#ifndef SG_PACE_H
#define SG_PACE_H
// Call after each step of a long prompt with the seconds it kept the GPU busy.
// Never idles by default: a hot Mac finishes a request about 5 % sooner without pauses.
// SG_PACE=auto: 75% busy while cpu_thermal_level is above 100;
// SG_PACE=F (0.3..1): that busy share from SG_PACE_AFTER seconds on (default 60).
void sg_pace(double busy_s);
#endif
