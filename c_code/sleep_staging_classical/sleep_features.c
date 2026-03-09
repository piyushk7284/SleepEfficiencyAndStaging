/**
 * @file sleep_features.c
 * @brief Implementation of the top-level sleep feature extraction API.
 */
#include "sleep_features.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ── Static assert: SleepFeatures must be tightly packed ── */
_Static_assert(sizeof(SleepFeatures) == SLEEP_FEATURES_COUNT * sizeof(float),
               "SleepFeatures struct has unexpected padding. "
               "Ensure all fields are float and compiler packing is correct.");

/* ═══════════════════════════════════════════════════════════════════════════
 *  Feature names (in struct layout order)
 * ═══════════════════════════════════════════════════════════════════════════
 */

const char *SLEEP_FEATURE_NAMES[SLEEP_FEATURES_COUNT] = {
    /* Motion (8) */
    "motion_fmpost_pim_210s",
    "motion_fmpost_pim_450s",
    "motion_fmpost_pim_570s",
    "motion_fmpre_pim_210s",
    "motion_fmpre_pim_570s",
    "motion_fmpre_pim_90s",
    "motion_fmpre_tim_450s",
    "motion_fmpre_tim_570s",

    /* Heart rate (30) */
    "hr_HRV_RMSSD_30s",
    "hr_HRV_RMSSD_60s",
    "hr_HRV_RMSSD_120s",
    "hr_HRV_RMSSD_600s",
    "hr_HRV_Rate_120s",
    "hr_HRV_Rate_300s",
    "hr_HRV_Rate_600s",
    "hr_HRV_Rate_80_120s",
    "hr_HRV_Rate_80_300s",
    "hr_HRV_Rate_80_600s",
    "hr_HRV_Rate_20_120s",
    "hr_HRV_pNN20_300s",
    "hr_HRV_pNN50_300s",
    "hr_HRV_pNN50_600s",
    "hr_HRV_HF_600s",
    "hr_HRV_LF_600s",
    "hr_HRV_TP_600s",
    "hr_HRV_SD1_30s",
    "hr_HRV_SD1_60s",
    "hr_HRV_SD1_120s",
    "hr_HRV_SD1_600s",
    "hr_HRV_SD2_120s",
    "hr_HRV_SD2_600s",
    "hr_HRV_SD1SD2_600s",
    "hr_HRV_CSI_300s",
    "hr_HRV_CSI_600s",
    "hr_HRV_CVI_120s",
    "hr_HRV_CVI_300s",
    "hr_HRV_CVI_600s",
    "hr_HRV_CSI_Modified_600s",

    /* Respiratory (7) */
    "resp_RRV_CVBB_120s",
    "resp_RRV_CVBB_300s",
    "resp_RRV_MeanBB_120s",
    "resp_RRV_MeanBB_300s",
    "resp_RRV_MeanBB_600s",
    "resp_RRV_MedianBB_300s",
    "resp_RRV_SDBB_120s",
};

/* ═══════════════════════════════════════════════════════════════════════════
 *  Engine lifecycle
 * ═══════════════════════════════════════════════════════════════════════════
 */

SleepEngine *sleep_engine_init(int accel_fs, int ppg_fs) {
  SleepEngine *engine = (SleepEngine *)calloc(1, sizeof(SleepEngine));
  if (!engine)
    return NULL;

  engine->accel_fs = accel_fs;
  engine->ppg_fs = ppg_fs;
  engine->epochs_processed = 0;

  /* Initialize caches */
  motion_cache_init(&engine->motion_cache);
  hr_cache_init(&engine->hr_cache, ppg_fs);
  resp_cache_init(&engine->resp_cache, ppg_fs);

  /* Initialize filter states */
  if (motion_filter_state_init(&engine->motion_filter, (float)accel_fs) != 0) {
    free(engine);
    return NULL;
  }
  if (hr_filter_state_init(&engine->hr_filter, ppg_fs) != 0) {
    free(engine);
    return NULL;
  }
  if (resp_filter_state_init(&engine->resp_filter, ppg_fs) != 0) {
    free(engine);
    return NULL;
  }

  return engine;
}

void sleep_engine_destroy(SleepEngine *engine) {
  if (!engine)
    return;

  motion_cache_destroy(&engine->motion_cache);
  hr_cache_destroy(&engine->hr_cache);
  resp_cache_destroy(&engine->resp_cache);

  free(engine);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Per-epoch processing
 * ═══════════════════════════════════════════════════════════════════════════
 */

int sleep_engine_process_epoch(SleepEngine *engine, const float *accel_xyz,
                               int accel_samples, const float *ppg,
                               int ppg_samples, SleepFeatures *out) {
  if (!engine || !out)
    return -1;

  /* Initialize output to NAN */
  float *fptr = (float *)out;
  for (int i = 0; i < SLEEP_FEATURES_COUNT; i++)
    fptr[i] = NAN;

  /* ── Extract motion features (also updates cache) ── */
  int motion_ret = extract_motion_features(
      accel_xyz, accel_samples, (float)engine->accel_fs, &engine->motion_cache,
      &engine->motion_filter, &out->motion);

  /* ── Extract HRV features (also updates cache) ── */
  int hr_ret =
      extract_hrv_features(ppg, ppg_samples, engine->ppg_fs, &engine->hr_cache,
                           &engine->hr_filter, &out->hr);

  /* ── Extract RRV features (also updates cache) ── */
  int resp_ret = extract_rrv_features(ppg, ppg_samples, engine->ppg_fs,
                                      &engine->resp_cache, &engine->resp_filter,
                                      &out->resp);

  engine->epochs_processed++;

  /* Return -1 if any feature module doesn't have enough data yet */
  if (motion_ret != 0 || hr_ret != 0 || resp_ret != 0)
    return -1;

  return 0;
}
