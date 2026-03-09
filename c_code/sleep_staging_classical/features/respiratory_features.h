/**
 * @file respiratory_features.h
 * @brief Respiratory Rate Variability (RRV) feature extraction from PPG.
 *
 * Pipeline: HP+LP filter → PPG peak detection → peak widths → outlier removal
 *           → PCHIP resample → bandpass → resp peak detection → RRV
 * time-domain.
 */
#ifndef RESPIRATORY_FEATURES_H
#define RESPIRATORY_FEATURES_H

#include "../sleep_cache.h"
#include "../sleep_dsp.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Output struct for the 7 LDA respiratory features.
 *
 * Feature naming: resp_RRV_{metric}_{window}s
 *
 * Window sizes:
 *   120s  → half_span based on annotation_window_extensions
 *   300s
 *   600s
 */
typedef struct {
  float RRV_CVBB_120s;
  float RRV_CVBB_300s;
  float RRV_MeanBB_120s;
  float RRV_MeanBB_300s;
  float RRV_MeanBB_600s;
  float RRV_MedianBB_300s;
  float RRV_SDBB_120s;
} RRVFeatures;

/**
 * Persistent state for the respiratory feature extractor.
 */
typedef struct {
  SOSFilter ppg_hp;  /**< Highpass 0.067 Hz */
  SOSFilter ppg_lp;  /**< Lowpass 35 Hz */
  SOSFilter resp_bp; /**< Bandpass 0.067–1 Hz for resp signal at 12 Hz */
  int initialized;
} RespFilterState;

/**
 * Initialize respiratory filter state.
 */
int resp_filter_state_init(RespFilterState *state, int ppg_fs);

/**
 * Extract RRV features from one 30-s epoch of PPG.
 *
 * @param ppg           Raw PPG samples for this epoch.
 * @param ppg_samples   Number of PPG samples.
 * @param ppg_fs        PPG sampling rate (Hz).
 * @param cache         Respiratory night cache (updated in place).
 * @param filter_state  Persistent filter state (updated in place).
 * @param features      Output: 7 RRV features.
 * @return              0 on success, -1 if not enough data yet.
 */
int extract_rrv_features(const float *ppg, int ppg_samples, int ppg_fs,
                         RespiratoryNightCache *cache,
                         RespFilterState *filter_state, RRVFeatures *features);

#ifdef __cplusplus
}
#endif

#endif /* RESPIRATORY_FEATURES_H */
