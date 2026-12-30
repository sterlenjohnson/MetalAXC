#include "pace.h"
#include "cpu_budget.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

// macOS's own throttle state, readable without privileges; -1 when missing
static int xcpm(const char *name) {
    int v = 0;
    size_t n = sizeof(v);
    return sysctlbyname(name, &v, &n, NULL, 0) == 0 && n == sizeof(v) ? v : -1;
}

void sg_pace(double busy_s) {
    static double share = -1, after = 60, run = 0;
    static int automatic = 0, told = 0;
    if (share < 0) {
        const char *v = getenv("SG_PACE"), *a = getenv("SG_PACE_AFTER");
        automatic = v != NULL && strcmp(v, "auto") == 0;
        share = v == NULL ? 1 : automatic ? 0.75 : atof(v);
        if (share == 0) share = 1;
        if (!isfinite(share) || share < 0.3 || share > 1) { fprintf(stderr, "SG_PACE=%s: use auto, 0 or 0.3 to 1\n", v); exit(1); }
        if (a != NULL) after = atof(a);
    }
    run += busy_s;
    if (share == 1) {
        const double breath = sg_cpu_thermal_breath(busy_s);
        if (breath > 0.001) {
            if (!told) { told = 1; printf("pace: dynamic thermal breath active\n"); fflush(stdout); }
            const struct timespec t = { (time_t)breath, (long)((breath - (double)(time_t)breath) * 1e9) };
            nanosleep(&t, NULL);
        }
        return;
    }
    // Above 100 the clocks drop, with or without low power mode. macOS 26.7 shows
    // 100 from the first seconds of any GPU load, and more only after heavy CPU load.
    if (automatic ? xcpm("machdep.xcpm.cpu_thermal_level") <= 100 : run < after) return;
    if (!told) { told = 1; printf("pace: %.0f%% busy from %.0f s on\n", share * 100, run); fflush(stdout); }
    const double s = busy_s * (1 / share - 1);
    const struct timespec t = { (time_t)s, (long)((s - (double)(time_t)s) * 1e9) };
    nanosleep(&t, NULL);
}
