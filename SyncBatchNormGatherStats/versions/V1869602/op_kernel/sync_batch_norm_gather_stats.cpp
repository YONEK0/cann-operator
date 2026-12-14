#include "sync_batch_norm_gather_stats.h"

template <uint32_t schMode>
__global__ __aicore__ void sync_batch_norm_gather_stats(
    GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
    GM_ADDR mean, GM_ADDR variance, GM_ADDR batch_mean, GM_ADDR batch_invstd,
    GM_ADDR new_mean, GM_ADDR new_variance, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsTilingData);
    if constexpr (schMode == 0U) {
        NsSyncBatchNormGatherStats::RunTinyLeaf<half>(
            total_sum, total_square_sum, sample_count, mean, variance,
            batch_mean, batch_invstd, new_mean, new_variance, tiling);
    }
    if constexpr (schMode == 1U) {
        NsSyncBatchNormGatherStats::RunTinyLeaf<float>(
            total_sum, total_square_sum, sample_count, mean, variance,
            batch_mean, batch_invstd, new_mean, new_variance, tiling);
    }
    if constexpr (schMode == 2U) {
        NsSyncBatchNormGatherStats::RunTinyExactLeaf<half>(
            total_sum, total_square_sum, sample_count, mean, variance,
            batch_mean, batch_invstd, new_mean, new_variance, tiling);
    }
    if constexpr (schMode == 3U) {
        NsSyncBatchNormGatherStats::RunTinyExactLeaf<float>(
            total_sum, total_square_sum, sample_count, mean, variance,
            batch_mean, batch_invstd, new_mean, new_variance, tiling);
    }
    if constexpr (schMode == 4U) {
        NsSyncBatchNormGatherStats::RunSmallLeaf<half>(
            total_sum, total_square_sum, sample_count, mean, variance,
            batch_mean, batch_invstd, new_mean, new_variance, tiling);
    }
    if constexpr (schMode == 5U) {
        NsSyncBatchNormGatherStats::RunSmallLeaf<float>(
            total_sum, total_square_sum, sample_count, mean, variance,
            batch_mean, batch_invstd, new_mean, new_variance, tiling);
    }
    if constexpr (schMode == 6U) {
        auto const* td = reinterpret_cast<__gm__ const SyncBatchNormGatherStatsTilingData*>(tiling);
        if (td->totalNum <= 0) return;
        NsSyncBatchNormGatherStats::RunBulk<half>(
            total_sum, total_square_sum, sample_count, mean, variance,
            batch_mean, batch_invstd, new_mean, new_variance, tiling);
    }
    if constexpr (schMode == 7U) {
        auto const* td = reinterpret_cast<__gm__ const SyncBatchNormGatherStatsTilingData*>(tiling);
        if (td->totalNum <= 0) return;
        NsSyncBatchNormGatherStats::RunBulk<float>(
            total_sum, total_square_sum, sample_count, mean, variance,
            batch_mean, batch_invstd, new_mean, new_variance, tiling);
    }
}
