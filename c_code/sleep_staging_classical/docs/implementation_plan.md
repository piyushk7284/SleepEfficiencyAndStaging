# C Library for Edge-Device Sleep Stage Feature Extraction

Port the Python feature extraction pipeline to a self-contained C library. The library is called every 30 seconds with 30 s of 3-axis accelerometer + PPG data, maintains circular-buffer caches, and outputs 45 features for a pre-trained LDA classifier. Due to the 600 s max analysis window, the returned features correspond to the epoch 300 s in the past (`sleep_stage_calculation_epoch`).

## User Review Required

> [!IMPORTANT]
> **Sampling rates** — The Python code uses 25 Hz (resampled accel) and 64 Hz (raw PPG). For the edge C library, I'll assume:
> - Accelerometer: 25 Hz → 750 samples per 30 s epoch
> - PPG: 64 Hz → 1920 samples per 30 s epoch
>
> Please confirm these rates, or let me know the actual edge-device rates.

> [!IMPORTANT]
> **Butterworth filter approach** — On-device, `filtfilt` (zero-phase) is expensive. I'll implement a **direct-form II transposed IIR filter** (causal). For the edge use-case this is standard. The feature values will be slightly different from the Python `filtfilt` (zero-phase) baseline. If exact parity is needed, we can add zero-phase via time-reversal at a 2x cost.

> [!IMPORTANT]
> **FFT for HRV frequency-domain** — Features `HRV_HF`, `HRV_LF`, `HRV_TP` require power spectral density. I'll implement a simple radix-2 FFT + Welch's method (Hann window, 256-point segments). If you have an existing FFT library on the target MCU, let me know and I'll integrate it instead.

> [!IMPORTANT]
> **Math dependencies** — The library will use only `<math.h>`, `<stdlib.h>`, `<string.h>`, `<stdint.h>`, `<stdbool.h>`. No dynamic memory after init (all buffers pre-allocated at init time). Is this acceptable?

---

## Proposed Changes

All files go into `c_code/sleep_staging_classical/`.

---

### DSP Utilities

#### [NEW] [sleep_dsp.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_dsp.h)
#### [NEW] [sleep_dsp.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_dsp.c)

Shared signal processing primitives:

| Function | Python equivalent | Notes |
|---|---|---|
| `butter_sos_design()` | `scipy.signal.butter` | Compute 2nd-order section coefficients for lowpass/highpass/bandpass Butterworth |
| `iir_filter()` | `scipy.signal.filtfilt` | Direct-form II IIR forward pass (causal); option for filtfilt via reverse pass |
| `find_peaks()` | `scipy.signal.find_peaks` | Local maxima with optional `height`, `distance`, `prominence` constraints |
| `peak_widths()` | `scipy.signal.peak_widths` | Width at half-prominence for each detected peak |
| `pchip_interpolate()` | `scipy.interpolate.PchipInterpolator` | Piecewise cubic Hermite interpolation on non-uniform samples |
| `mad_outlier_mask()` | `_mad_mask()` in respiratory_features.py | Median absolute deviation outlier detection |
| `remove_outliers_nonuniform()` | `_remove_outliers_nonuniform()` | Remove outlier points from (time, value) arrays |
| `fft_real()` | — | Radix-2 real FFT for Welch PSD |
| `welch_psd()` | — | Estimate PSD via Welch's method (Hann window) |

---

### Cache Types

#### [NEW] [sleep_cache.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_cache.h)
#### [NEW] [sleep_cache.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_cache.c)

Circular-buffer caches, all with fixed max sizes:

```c
// Motion: stores per-30s-window activity counts
#define CACHE_MOTION_MAX_WINDOWS 25  // 25 × 30s = 750s coverage
typedef struct {
    float pim_fmpre[CACHE_MOTION_MAX_WINDOWS];
    float tim_fmpre[CACHE_MOTION_MAX_WINDOWS];
    float pim_fmpost[CACHE_MOTION_MAX_WINDOWS];
    float tim_fmpost[CACHE_MOTION_MAX_WINDOWS];
    int   head;     // write position
    int   count;    // filled count (0..MAX_WINDOWS)
} MotionNightCache;

// HeartRate: stores peak indices from each 30s epoch
#define CACHE_HR_MAX_PEAKS 4096
typedef struct {
    int   peak_indices[CACHE_HR_MAX_PEAKS];  // sample index within overall stream
    int   head;
    int   count;
    int   total_samples_seen;  // cumulative sample counter
    int   sampling_rate;
} HeartRateNightCache;

// Respiratory: stores peak indices, widths, times
#define CACHE_RESP_MAX_PEAKS 4096
typedef struct {
    int   peak_indices[CACHE_RESP_MAX_PEAKS];
    float peak_widths[CACHE_RESP_MAX_PEAKS];
    float peak_times[CACHE_RESP_MAX_PEAKS];
    int   head;
    int   count;
    int   total_samples_seen;
    int   sampling_rate;
} RespiratoryNightCache;
```

Functions: `*_cache_init()`, `*_cache_destroy()` (no-ops for stack-allocated, but provided for API consistency), `*_cache_push()`, `*_cache_get_window()`.

---

### Motion Features

#### [NEW] [motion_features.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/motion_features.h)
#### [NEW] [motion_features.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/motion_features.c)

| Function | Description |
|---|---|
| `compute_fmpre_fmpost()` | From 30s of acc_xyz: remove gravity (Butterworth HP 0.05 Hz, order 2), compute FMPre and FMPost |
| `garmin_zcm()` | Zero-crossing mode count |
| `time_above_threshold()` | Total time signal > threshold |
| `proportional_integration_mode()` | Trapezoidal integral of |signal| |
| `extract_motion_features()` | Main entry: processes 30s acc data → updates cache → computes 8 features for epoch-10 |

**8 output features:**
`fmpost_pim_210s`, `fmpost_pim_450s`, `fmpost_pim_570s`, `fmpre_pim_210s`, `fmpre_pim_570s`, `fmpre_pim_90s`, `fmpre_tim_450s`, `fmpre_tim_570s`

These are sums of per-30s-window values from the cache, centred on the `sleep_stage_calculation_epoch`.

---

### Heart Rate Features

#### [NEW] [heart_rate_features.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/heart_rate_features.h)
#### [NEW] [heart_rate_features.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/heart_rate_features.c)

| Function | Description |
|---|---|
| `ppg_clean_elgendi()` | 2nd-order Butterworth bandpass 0.5–8 Hz |
| `ppg_find_peaks()` | Peak detection on cleaned PPG (Elgendi-style thresholding) |
| `hrv_time_domain()` | RMSSD, pNN50, pNN20, MeanNN→Rate, Prc80→Rate80, Prc20→Rate20 |
| `hrv_frequency_domain()` | Welch PSD on NN intervals → HF, LF, TP power |
| `hrv_nonlinear()` | SD1, SD2, SD1SD2, CSI, CVI, CSI_Modified (Poincaré plot) |
| `extract_hrv_features()` | Main entry: cleans PPG → finds peaks → updates cache → computes 30 features over windows |

**30 output features** across 5 window sizes (30s, 60s, 120s, 300s, 600s):
Time-domain: `RMSSD` (30/60/120/600s), `Rate` (120/300/600s), `Rate_80` (120/300/600s), `Rate_20` (120s), `pNN20` (300s), `pNN50` (300/600s)
Frequency: `HF` (600s), `LF` (600s), `TP` (600s)
Nonlinear: `SD1` (30/60/120/600s), `SD2` (120/600s), `SD1SD2` (600s), `CSI` (300/600s), `CVI` (120/300/600s), `CSI_Modified` (600s)

---

### Respiratory Features

#### [NEW] [respiratory_features.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/respiratory_features.h)
#### [NEW] [respiratory_features.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/respiratory_features.c)

| Function | Description |
|---|---|
| `resp_preprocess_ppg()` | Butterworth HP 0.067 Hz then LP 35 Hz |
| `resp_extract_signal()` | find_peaks → peak_widths → outlier removal → PCHIP resample to 12 Hz → bandpass 0.067–1 Hz → find resp_peaks |
| `rrv_time_domain()` | MeanBB, MedianBB, SDBB, CVBB from breath-to-breath intervals |
| `extract_rrv_features()` | Main entry: preprocesses PPG → updates cache → extracts resp signal from cache window → computes 7 features |

**7 output features:**
`CVBB_120s`, `CVBB_300s`, `MeanBB_120s`, `MeanBB_300s`, `MeanBB_600s`, `MedianBB_300s`, `SDBB_120s`

---

### Top-Level API

#### [NEW] [sleep_features.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_features.h)
#### [NEW] [sleep_features.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_features.c)

```c
// 45-feature output struct
typedef struct {
    // Motion (8)
    float motion_fmpost_pim_210s;
    float motion_fmpost_pim_450s;
    float motion_fmpost_pim_570s;
    float motion_fmpre_pim_210s;
    float motion_fmpre_pim_570s;
    float motion_fmpre_pim_90s;
    float motion_fmpre_tim_450s;
    float motion_fmpre_tim_570s;
    // HR (30)
    float hr_HRV_CSI_300s;
    // ... (all 30 HR features)
    // Resp (7)
    float resp_RRV_CVBB_120s;
    // ... (all 7 resp features)
} SleepFeatures;

// Opaque engine context (holds all caches + filter states)
typedef struct SleepEngine SleepEngine;

// API
SleepEngine* sleep_engine_init(int accel_fs, int ppg_fs);
void sleep_engine_destroy(SleepEngine* engine);

// Called every 30s. Returns 0 on success, features written to *out.
// Features are for the epoch 300s in the past.
// Returns -1 if not enough data accumulated yet (< 600s).
int sleep_engine_process_epoch(
    SleepEngine* engine,
    const float* accel_xyz,  // [750 × 3] interleaved (x,y,z)
    int accel_len,           // number of samples (750)
    const float* ppg,        // [1920]
    int ppg_len,             // number of samples (1920)
    SleepFeatures* out
);
```

---

### Build

#### [NEW] [Makefile](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/Makefile)

Simple Makefile to build `libsleep_features.a` (static library) and a test executable.

---

## Verification Plan

### Automated Tests
1. **Compilation test**: `cd c_code/sleep_staging_classical && make clean && make` — must build with `-Wall -Wextra -Werror` and produce `libsleep_features.a`
2. **Unit test harness**: `make test && ./test_sleep_features` — A C test file (`test_sleep_features.c`) that:
   - Generates synthetic sinusoidal accel + PPG (matching the Python test)
   - Feeds 20+ epochs (600s) of data
   - Verifies features are non-NaN after sufficient warm-up
   - Validates known relationships (e.g. MeanBB > 0, RMSSD > 0, PIM ≥ 0)

### Manual Verification
- User should compare C output features against Python output for the same input data to validate numerical accuracy. I can provide a Python script that writes raw data to a binary file, and a C test that reads it and prints feature values for side-by-side comparison.
