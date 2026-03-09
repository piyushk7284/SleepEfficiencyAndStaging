/**
 * @file motion_features.h
 * @brief Motion feature extraction from 3-axis accelerometer data.
 *
 * Computes FMPre (Filter then Magnitude) and FMPost (Magnitude then Filter)
 * motion signals, then derives ZCM, TIM, PIM activity counts per epoch.
 * Features for the sleep_stage_calculation_epoch are summed across cached
 * windows.
 */
#ifndef MOTION_FEATURES_H
#define MOTION_FEATURES_H

#include "../sleep_cache.h"
#include "../sleep_dsp.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Output struct for the 8 LDA motion features.
 *
 * Feature naming: motion_{signal}_{metric}_{window}s
 *   signal: fmpre or fmpost
 *   metric: pim or tim
 *   window: total window duration in seconds
 *
 * Window sizes used:
 *   90s  = (1 + 2*1) * 30 = 3 windows,  half_span = 1
 *   210s = (1 + 2*3) * 30 = 7 windows,  half_span = 3
 *   450s = (1 + 2*7) * 30 = 15 windows, half_span = 7
 *   570s = (1 + 2*9) * 30 = 19 windows, half_span = 9
 */
typedef struct {
  float fmpost_pim_210s;
  float fmpost_pim_450s;
  float fmpost_pim_570s;
  float fmpre_pim_210s;
  float fmpre_pim_570s;
  float fmpre_pim_90s;
  float fmpre_tim_450s;
  float fmpre_tim_570s;
} MotionFeatures;

/**
 * Persistent state for the motion feature extractor.
 * Holds Butterworth filter states that persist across epochs.
 */
typedef struct {
  SOSFilter gravity_hp_x;   /**< HP filter for acc_x gravity removal */
  SOSFilter gravity_hp_y;   /**< HP filter for acc_y gravity removal */
  SOSFilter gravity_hp_z;   /**< HP filter for acc_z gravity removal */
  SOSFilter gravity_hp_mag; /**< HP filter for magnitude (FMPost) */
  int initialized;
} MotionFilterState;

/**
 * Initialize motion filter state (design Butterworth filters).
 *
 * @param state  Filter state to initialize.
 * @param fs     Accelerometer sampling rate (Hz).
 * @return       0 on success.
 */
int motion_filter_state_init(MotionFilterState *state, float fs);

/**
 * Extract motion features from one 30-s epoch of accelerometer data.
 *
 * 1. Computes FMPre and FMPost signals from acc_xyz.
 * 2. Computes PIM and TIM for each signal.
 * 3. Pushes activity counts into the cache.
 * 4. Sums cached values to compute features for sleep_stage_calculation_epoch.
 *
 * @param acc_xyz       Interleaved accelerometer data [x0,y0,z0, x1,y1,z1,
 * ...]. Length = accel_samples * 3.
 * @param accel_samples Number of samples (e.g. ACCEL_EPOCH_SAMPLES).
 * @param fs            Accelerometer sampling rate (Hz).
 * @param cache         Motion night cache (updated in place).
 * @param filter_state  Persistent filter state (updated in place).
 * @param features      Output: extracted motion features.
 * @return              0 on success, -1 if not enough cached data yet.
 */
int extract_motion_features(const float *acc_xyz, int accel_samples, float fs,
                            MotionNightCache *cache,
                            MotionFilterState *filter_state,
                            MotionFeatures *features);

#ifdef __cplusplus
}
#endif

#endif /* MOTION_FEATURES_H */
