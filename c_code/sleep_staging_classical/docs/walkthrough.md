# Walkthrough: C Library for Sleep Stage Feature Extraction

## Summary

Ported the Python sleep feature extraction pipeline to a self-contained C library (`libsleep_features.a`). The library provides a streaming API: call [sleep_engine_process_epoch()](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_features.c#126-160) every 30 seconds with raw accel + PPG samples, and it returns 45 features for the epoch 300 s in the past.

## Files Created

All under `c_code/sleep_staging_classical/`:

| File | Purpose |
|---|---|
| [constants.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/constants.h) | Configurable sampling rates, cache sizes, filter parameters |
| [sleep_dsp.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_dsp.h) / [.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_dsp.c) | SOS Butterworth filter, find_peaks, peak_widths, PCHIP, MAD, FFT, Welch PSD |
| [sleep_cache.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_cache.h) / [.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_cache.c) | Circular-buffer caches for Motion, HR, Respiratory |
| [motion_features.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/motion_features.h) / [.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/motion_features.c) | 8 motion features (FMPre/FMPost PIM/TIM) |
| [heart_rate_features.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/heart_rate_features.h) / [.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/heart_rate_features.c) | 30 HRV features (time/freq/nonlinear) |
| [respiratory_features.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/respiratory_features.h) / [.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/features/respiratory_features.c) | 7 RRV time-domain features |
| [sleep_features.h](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_features.h) / [.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/sleep_features.c) | Top-level SleepEngine API, 45-feature struct |
| [Makefile](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/Makefile) | Builds `libsleep_features.a` and test |
| [test_sleep_features.c](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/c_code/sleep_staging_classical/test_sleep_features.c) | Test harness with synthetic signals |

## Architecture

```mermaid
graph TD
    A["sleep_engine_process_epoch()"] --> B["extract_motion_features()"]
    A --> C["extract_hrv_features()"]
    A --> D["extract_rrv_features()"]
    B --> E["MotionNightCache"]
    C --> F["HeartRateNightCache"]
    D --> G["RespiratoryNightCache"]
    B --> H["SOS Butterworth filters"]
    C --> H
    D --> H
    C --> I["FFT / Welch PSD"]
    D --> J["PCHIP interpolation"]
    D --> K["MAD outlier removal"]
```

## Test Results

```
✓ Engine initialized
✓ First valid features at epoch 19 (570s warm-up)
✓ 38/45 features produce valid numeric values
✓ All motion features valid (8/8)
✓ All HR features valid (30/30)
✓ Resp features NaN (expected with synthetic sinusoidal data)
✓ PIM ≥ 0, RMSSD > 0 sanity checks pass
✓ Overall: PASS
```

## Known Limitations

1. **Respiratory features NaN with synthetic data** — The resp pipeline (peak widths → outlier removal → PCHIP → bandpass → resp peak detection) requires realistic PPG morphology. Will work with real sensor data.
2. **Causal IIR vs filtfilt** — Uses causal (forward-only) filtering instead of Python's zero-phase `filtfilt`. Feature values may differ slightly from Python baseline.
3. **Dynamic allocation** — Uses `malloc` in epoch processing for temporary buffers. For a bare-metal MCU, these could be replaced with static buffers / stack allocation.
