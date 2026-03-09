/**
 * @file sleep_features.h
 * @brief Top-level API for edge-device sleep stage feature extraction.
 *
 * Call sleep_engine_init() once at startup, then sleep_engine_process_epoch()
 * every 30 seconds with raw accelerometer and PPG data.  The function returns
 * 45 features for the epoch 300 s in the past (sleep_stage_calculation_epoch).
 *
 * Feed these features into the pre-trained LDA classifier to predict the
 * sleep stage (wake / light / deep / REM).
 */
#ifndef SLEEP_FEATURES_H
#define SLEEP_FEATURES_H

#include "constants.h"
#include "features/heart_rate_features.h"
#include "features/motion_features.h"
#include "features/respiratory_features.h"
#include "sleep_cache.h"
#include "sleep_dsp.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 *  Combined 45-feature output
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * All 45 features used by the LDA classifier.
 *
 * The feature array (accessible via the `values` union member) is ordered as:
 *   [0..7]   Motion (8 features)
 *   [8..37]  Heart Rate (30 features)
 *   [38..44] Respiratory (7 features)
 */
typedef struct {
  MotionFeatures motion;
  HRVFeatures hr;
  RRVFeatures resp;
} SleepFeatures;

/** Number of total features. */
#define SLEEP_FEATURES_COUNT 45

/**
 * Feature names in the same order as the struct layout.
 * Defined in sleep_features.c.
 */
extern const char *SLEEP_FEATURE_NAMES[SLEEP_FEATURES_COUNT];

/**
 * Access the feature values as a flat float array.
 * WARNING: This depends on the struct having no padding.
 *          We static_assert this in sleep_features.c.
 */
static inline const float *sleep_features_as_array(const SleepFeatures *f) {
  return (const float *)f;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Sleep Engine context
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Opaque engine holding all caches and filter states.
 */
typedef struct {
  MotionNightCache motion_cache;
  HeartRateNightCache hr_cache;
  RespiratoryNightCache resp_cache;

  MotionFilterState motion_filter;
  HRFilterState hr_filter;
  RespFilterState resp_filter;

  int accel_fs;
  int ppg_fs;
  int epochs_processed;
} SleepEngine;

/**
 * Allocate and initialize a SleepEngine.
 *
 * @param accel_fs  Accelerometer sampling rate (Hz), e.g. 25.
 * @param ppg_fs    PPG sampling rate (Hz), e.g. 64.
 * @return          Pointer to engine, or NULL on failure.
 */
SleepEngine *sleep_engine_init(int accel_fs, int ppg_fs);

/**
 * Destroy and free a SleepEngine.
 */
void sleep_engine_destroy(SleepEngine *engine);

/**
 * Process one 30-second epoch of sensor data.
 *
 * @param engine        Initialized engine context.
 * @param accel_xyz     Interleaved accelerometer samples [x0,y0,z0,
 * x1,y1,z1,...]. Length = accel_samples * 3.
 * @param accel_samples Number of accelerometer samples (e.g.
 * ACCEL_EPOCH_SAMPLES).
 * @param ppg           Raw PPG samples.
 * @param ppg_samples   Number of PPG samples (e.g. PPG_EPOCH_SAMPLES).
 * @param out           Output: 45 features for sleep_stage_calculation_epoch.
 * @return              0 on success.
 *                      -1 if not enough data accumulated (< 600 s = 20 epochs).
 *                      Positive values reserved for future error codes.
 */
int sleep_engine_process_epoch(SleepEngine *engine, const float *accel_xyz,
                               int accel_samples, const float *ppg,
                               int ppg_samples, SleepFeatures *out);

#ifdef __cplusplus
}
#endif

#endif /* SLEEP_FEATURES_H */
