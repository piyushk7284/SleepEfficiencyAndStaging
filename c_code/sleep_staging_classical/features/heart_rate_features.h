/**
 * @file heart_rate_features.h
 * @brief Heart Rate Variability (HRV) feature extraction from PPG.
 *
 * Pipeline: PPG clean (Elgendi bandpass) → peak detection → NN intervals
 *           → time/frequency/nonlinear HRV metrics.
 */
#ifndef HEART_RATE_FEATURES_H
#define HEART_RATE_FEATURES_H

#include "../sleep_cache.h"
#include "../sleep_dsp.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Output struct for the 30 LDA heart-rate features.
 *
 * Feature naming: hr_HRV_{metric}_{window}s
 *
 * Window sizes (seconds):
 *   30  = (1+2*0)*30     → half_span=0
 *   60  = (1+2*0.5)*30   → we approximate via sample ranges
 *  120  = (1+2*1.5)*30
 *  300  = (1+2*4.5)*30
 *  600  = (1+2*9.5)*30
 */
typedef struct {
  /* Time domain */
  float HRV_RMSSD_30s;
  float HRV_RMSSD_60s;
  float HRV_RMSSD_120s;
  float HRV_RMSSD_600s;

  float HRV_Rate_120s;
  float HRV_Rate_300s;
  float HRV_Rate_600s;

  float HRV_Rate_80_120s;
  float HRV_Rate_80_300s;
  float HRV_Rate_80_600s;

  float HRV_Rate_20_120s;

  float HRV_pNN20_300s;

  float HRV_pNN50_300s;
  float HRV_pNN50_600s;

  /* Frequency domain */
  float HRV_HF_600s;
  float HRV_LF_600s;
  float HRV_TP_600s;

  /* Nonlinear domain (Poincaré) */
  float HRV_SD1_30s;
  float HRV_SD1_60s;
  float HRV_SD1_120s;
  float HRV_SD1_600s;

  float HRV_SD2_120s;
  float HRV_SD2_600s;

  float HRV_SD1SD2_600s;

  float HRV_CSI_300s;
  float HRV_CSI_600s;

  float HRV_CVI_120s;
  float HRV_CVI_300s;
  float HRV_CVI_600s;

  float HRV_CSI_Modified_600s;
} HRVFeatures;

/**
 * Persistent state for the HR feature extractor.
 */
typedef struct {
  SOSFilter ppg_bandpass; /**< Bandpass 0.5–8 Hz (Elgendi) */
  int initialized;
} HRFilterState;

/**
 * Initialize HR filter state.
 */
int hr_filter_state_init(HRFilterState *state, int ppg_fs);

/**
 * Extract HRV features from one 30-s epoch of PPG.
 *
 * @param ppg           Raw PPG samples for this epoch.
 * @param ppg_samples   Number of PPG samples (e.g. PPG_EPOCH_SAMPLES).
 * @param ppg_fs        PPG sampling rate (Hz).
 * @param cache         Heart rate night cache (updated in place).
 * @param filter_state  Persistent filter state (updated in place).
 * @param features      Output: 30 HRV features.
 * @return              0 on success, -1 if not enough data yet.
 */
int extract_hrv_features(const float *ppg, int ppg_samples, int ppg_fs,
                         HeartRateNightCache *cache,
                         HRFilterState *filter_state, HRVFeatures *features);

#ifdef __cplusplus
}
#endif

#endif /* HEART_RATE_FEATURES_H */
