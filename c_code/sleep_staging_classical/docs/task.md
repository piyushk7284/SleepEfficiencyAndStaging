# C Library for Sleep Stage Feature Extraction

## Planning
- [x] Read Python source files and understand feature extraction pipeline
- [x] Write implementation plan

## Implementation
- [x] DSP utilities (`sleep_dsp.h/.c`) — Butterworth filters, find_peaks, peak_widths, PCHIP, MAD outlier removal
- [x] Cache types (`sleep_cache.h/.c`) — Circular queue caches for Motion, HeartRate, Respiratory
- [x] Motion features (`motion_features.h/.c`) — FMPre/FMPost, ZCM/TIM/PIM, extract_motion_features
- [x] Heart rate features (`heart_rate_features.h/.c`) — PPG clean (Elgendi), peak detection, HRV metrics
- [x] Respiratory features (`respiratory_features.h/.c`) — PPG filtering, peak widths, PCHIP resampling, RRV time-domain
- [x] Feature struct & top-level API (`sleep_features.h/.c`) — 45-feature struct, main entry point
- [x] Makefile for building the library

## Verification
- [x] Compile the library successfully with no warnings
- [x] Test harness passes (38/45 features valid with synthetic data; resp NaN expected)
