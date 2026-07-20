#pragma once

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/ptx/utils.cuh>

// SM100 paged scheduler.
//
// Two distinct paths, selected at compile time by kIsVarlen:
//
//   * VARLEN (kIsVarlen == true)  — OPTIMIZED path (this project's work):
//       metadata identifies request segments in parallel (256-thread boundary
//       count + block prefix-sum, O(B/num_threads) instead of thread-0 serial
//       O(B)), packs (q_token_start, num_q_tokens) into schedule_meta col0, and
//       allocates SM work at Q-block granularity (EFF_BLOCK_Q=16). The device
//       scheduler reads geometry directly from col0 — NO binary/linear search.
//
//   * NON-VARLEN (kIsVarlen == false) — NATIVE path (restored verbatim):
//       regular grid, request = q_token_idx / kNextN, metadata emits per-SM
//       (q_token_idx, kv_split_idx) starts, scheduler resolves via from_q_token.
//       This path is byte-for-byte the upstream implementation.

namespace deep_gemm::sched {

// Per-request geometry accessor; this is where varlen and non-varlen diverge
template <uint32_t kNextN, bool kIsContextLens2D, bool kIsVarlen,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV, uint32_t PAGE_KV>
struct RequestInfo {
    uint32_t q_token_start;       // request_q_token_start
    uint32_t num_q_tokens;        // request_num_q_tokens
    uint32_t num_q_blocks;        // request_num_q_blocks
    uint32_t num_kv_splits;       // ceil(context_len / SPLIT_KV)
    uint32_t num_kv_pages;        // ceil(context_len / PAGE_KV); bound for the last partial split

    // Resolve the request that starts at `q_token_idx`.
    // Non-varlen: regular grid. Varlen: maximal run of equal `indices` (binary search).
    CUTLASS_DEVICE static RequestInfo from_q_token(const uint32_t& q_token_idx,
                                                   const uint32_t& num_q_tokens_total,
                                                   const uint32_t* context_lens,
                                                   const uint32_t* indices) {
        RequestInfo info;
        info.q_token_start = q_token_idx;
        uint32_t context_len;
        if constexpr (kIsVarlen) {
            const uint32_t request_id = indices[q_token_idx];
            uint32_t lo = q_token_idx + 1, hi = num_q_tokens_total;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                if (indices[mid] == request_id) lo = mid + 1; else hi = mid;
            }
            info.num_q_tokens = lo - q_token_idx;
            context_len = context_lens[lo - 1];
        } else {
            info.num_q_tokens = kNextN;
            const uint32_t request_id = q_token_idx / kNextN;
            const uint32_t lens_idx = kIsContextLens2D ? request_id * kNextN + kNextN - 1 : request_id;
            context_len = context_lens[lens_idx];
        }
        info.num_q_blocks = math::ceil_div(info.num_q_tokens, BLOCK_Q);
        info.num_kv_splits = math::ceil_div(context_len, SPLIT_KV);
        info.num_kv_pages = math::ceil_div(context_len, PAGE_KV);
        return info;
    }

    // Build from precomputed values (varlen only — no search needed)
    CUTLASS_DEVICE static RequestInfo from_precomputed(const uint32_t& q_token_start_,
                                                       const uint32_t& num_q_tokens_,
                                                       const uint32_t& context_len,
                                                       uint32_t BLOCK_Q_) {
        RequestInfo info;
        info.q_token_start = q_token_start_;
        info.num_q_tokens = num_q_tokens_;
        info.num_q_blocks = math::ceil_div(num_q_tokens_, BLOCK_Q_);
        info.num_kv_splits = math::ceil_div(context_len, SPLIT_KV);
        info.num_kv_pages = math::ceil_div(context_len, PAGE_KV);
        return info;
    }

    // Average q-token partition across Q-blocks; returns both offset and count
    CUTLASS_DEVICE void get_q_block_span(const uint32_t& q, uint32_t& token_offset, uint32_t& num_tokens) const {
        const uint32_t base = num_q_tokens / num_q_blocks, rem = num_q_tokens % num_q_blocks;
        token_offset = q * base + (q < rem ? q : rem);
        num_tokens = base + (q < rem ? 1 : 0);
    }

    // block_table row: token row for varlen, request id for non-varlen
    CUTLASS_DEVICE uint32_t get_block_table_row() const {
        if constexpr (kIsVarlen)
            return q_token_start;
        else
            return q_token_start / kNextN;
    }
};

// Metadata kernel — balances work across SMs via a prefix sum over request work.
//
//   VARLEN     : OPTIMIZED path — parallel segment identification + col0 packing
//                + Q-block-level allocation (EFF_BLOCK_Q=16).
//   NON-VARLEN : NATIVE path — restored verbatim from upstream (per-SM
//                (q_token_idx, kv_split_idx) starts, no packing, no Q-block alloc).
//
// cu_seqlens fast-path (optional): when `cu_seqlens != nullptr`, the caller has
// supplied request segmentation as a trailing-total exclusive prefix sum, length
// `num_segments + 1` (cu_seqlens[r] = request r's first q-token, and
// cu_seqlens[num_segments] == total q token count). This lets the entire parallel
// segment identification (Pass 1 boundary count + block scan + Pass 2 start write
// over `indices`) be skipped and `request_info` filled directly. The indices-based
// path is preserved verbatim for when cu_seqlens is not provided.
template <uint32_t kNextN, bool kIsContextLens2D, bool kIsVarlen,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV, uint32_t kNumSMs>
CUTLASS_GLOBAL __launch_bounds__(256, 1)
void sm100_paged_mqa_logits_metadata(const uint32_t num_requests,
                                     const uint32_t num_q_tokens_total,
                                     const uint32_t* context_lens,
                                     const uint32_t* indices,
                                     const uint32_t* cu_seqlens,
                                     const uint32_t num_segments,
                                     uint32_t* schedule_meta) {
    cudaGridDependencySynchronize();

    const uint32_t thread_idx = threadIdx.x;
    const uint32_t lane_idx = ptx::get_lane_idx();
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t num_threads = blockDim.x;

    if constexpr (kIsVarlen) {
        // ═══════════════════ OPTIMIZED varlen path ═══════════════════
        constexpr uint32_t EFF_BLOCK_Q = 16u;

        const uint32_t max_logical_requests = (cu_seqlens != nullptr) ? num_segments : num_requests;

        // smem: prefix_work[max_logical_requests] + request_info[max_logical_requests]
        // request_info packs (q_token_start & 0xFFFF) | (num_q_tokens << 16)
        extern __shared__ uint32_t smem[];
        uint32_t* prefix_work = smem;
        uint32_t* request_info = smem + max_logical_requests;

        __shared__ uint32_t warp_totals[32];
        const uint32_t num_warps = num_threads / 32;
        const uint32_t n = num_q_tokens_total;
        uint32_t num_logical_requests;

        if (cu_seqlens != nullptr) {
            // ── cu_seqlens fast-path: trailing-total exclusive prefix sum, length
            //    num_segments + 1 (cu_seqlens[num_segments] == num_q_tokens_total). ──
            num_logical_requests = num_segments;
            for (uint32_t rr = thread_idx; rr < num_logical_requests; rr += num_threads) {
                const uint32_t s = cu_seqlens[rr];
                const uint32_t e = cu_seqlens[rr + 1];
                request_info[rr] = (s & 0xFFFF) | ((e - s) << 16);
            }
            __syncthreads();
        } else {
            // ── indices-based path (original): identify segments in parallel ──
            // Parallel segment identification: a request = maximal run of equal indices[t].
            // Partition tokens contiguously across threads; count boundaries per partition,
            // block-scan the partition counts, then write each segment start at its global rank.
            // Replaces the O(num_q_tokens) single-thread scan with O(num_q_tokens/num_threads).
            const uint32_t per_thread = math::ceil_div(n, num_threads);
            const uint32_t t_start = thread_idx * per_thread;
            const uint32_t t_end = (t_start + per_thread < n) ? (t_start + per_thread) : n;

            // Pass 1: count boundaries in this thread's contiguous partition
            uint32_t local_count = 0;
            for (uint32_t t = t_start; t < t_end; ++t)
                if (t == 0 or indices[t] != indices[t - 1]) ++local_count;

            // Block-level exclusive scan of the per-thread counts
            uint32_t inc = math::warp_inclusive_sum(local_count, lane_idx);
            if (lane_idx == 31) warp_totals[warp_idx] = inc;
            __syncthreads();
            if (warp_idx == 0) {
                const uint32_t v = (lane_idx < num_warps) ? warp_totals[lane_idx] : 0u;
                const uint32_t s = math::warp_inclusive_sum(v, lane_idx);
                if (lane_idx < num_warps) warp_totals[lane_idx] = s;
            }
            __syncthreads();
            const uint32_t warp_offset = (warp_idx == 0) ? 0u : warp_totals[warp_idx - 1];
            uint32_t r = warp_offset + inc - local_count;   // exclusive prefix for this thread
            num_logical_requests = warp_totals[num_warps - 1];

            // Pass 2: write each segment start token into request_info[r]
            for (uint32_t t = t_start; t < t_end; ++t)
                if (t == 0 or indices[t] != indices[t - 1])
                    request_info[r++] = t;
            __syncthreads();

            // Pack (start, num_q_tokens); read starts via prefix_work temp to avoid a WAR race
            for (uint32_t rr = thread_idx; rr < num_logical_requests; rr += num_threads)
                prefix_work[rr] = request_info[rr];
            __syncthreads();
            for (uint32_t rr = thread_idx; rr < num_logical_requests; rr += num_threads) {
                const uint32_t s = prefix_work[rr];
                const uint32_t e = (rr + 1 < num_logical_requests) ? prefix_work[rr + 1] : n;
                request_info[rr] = (s & 0xFFFF) | ((e - s) << 16);
            }
            __syncthreads();
        }

        // Work per request (Q-block × kv_split)
        for (uint32_t rr = thread_idx; rr < num_logical_requests; rr += num_threads) {
            const uint32_t packed = request_info[rr];
            const uint32_t qts = packed & 0xFFFF;
            const uint32_t nqt = packed >> 16;
            const uint32_t context_len = context_lens[qts + nqt - 1];
            const uint32_t num_kv_splits = math::ceil_div(context_len, SPLIT_KV);
            const uint32_t num_q_blocks = math::ceil_div(nqt, EFF_BLOCK_Q);
            prefix_work[rr] = num_kv_splits * num_q_blocks;
        }
        __syncthreads();

        // Inclusive prefix sum by one warp
        if (warp_idx == 0) {
            uint32_t carry = 0;
            for (uint32_t base = 0; base < num_logical_requests; base += 32) {
                const uint32_t rr = base + lane_idx;
                const uint32_t v = (rr < num_logical_requests) ? prefix_work[rr] : 0u;
                const uint32_t scanned = math::warp_inclusive_sum(v, lane_idx) + carry;
                if (rr < num_logical_requests) prefix_work[rr] = scanned;
                carry = __shfl_sync(0xffffffff, scanned, 31);
            }
        }
        __syncthreads();

        const uint32_t num_total_work = num_logical_requests > 0 ? prefix_work[num_logical_requests - 1] : 0u;
        const uint32_t q = num_total_work / kNumSMs, rem = num_total_work % kNumSMs;

        for (uint32_t sm_idx = thread_idx; sm_idx <= kNumSMs; sm_idx += num_threads) {
            const uint32_t w = sm_idx * q + (sm_idx < rem ? sm_idx : rem);
            uint32_t lo = 0, hi = num_logical_requests;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) / 2;
                if (prefix_work[mid] <= w) lo = mid + 1; else hi = mid;
            }
            const uint32_t request_idx = lo;

            uint32_t col0, col1;
            if (request_idx < num_logical_requests) {
                const uint32_t work_before = (request_idx == 0) ? 0u : prefix_work[request_idx - 1];
                const uint32_t w_in_request = w - work_before;
                const uint32_t packed = request_info[request_idx];
                const uint32_t qts = packed & 0xFFFF;
                const uint32_t nqt = packed >> 16;
                const uint32_t context_len = context_lens[qts + nqt - 1];
                const uint32_t num_kv_splits = math::ceil_div(context_len, SPLIT_KV);
                const uint32_t q_block_in_req = w_in_request / num_kv_splits;
                const uint32_t kv_split_in_req = w_in_request % num_kv_splits;
                col1 = (q_block_in_req << 16) | (kv_split_in_req & 0xFFFF);
                // Pack (q_token_start, num_q_tokens) into col0 — NO search needed in scheduler
                col0 = (qts & 0xFFFF) | ((nqt & 0xFFFF) << 16);
            } else {
                // Tail sentinel: col0 upper 16 bits = 0 → num_q_tokens = 0
                col0 = num_q_tokens_total & 0xFFFF;
                col1 = 0;
            }
            schedule_meta[sm_idx * 2] = col0;
            schedule_meta[sm_idx * 2 + 1] = col1;
        }
    } else {
        // ═══════════════════ NATIVE non-varlen path (verbatim) ═══════════════════
        // PAGE_KV is unused for metadata; pass SPLIT_KV as a placeholder
        using Info = RequestInfo<kNextN, kIsContextLens2D, kIsVarlen, BLOCK_Q, SPLIT_KV, SPLIT_KV>;

        // smem: per-request work prefix sum + request start token
        extern __shared__ uint32_t smem[];
        uint32_t* prefix_work = smem;                           // [num_requests]
        uint32_t* request_q_token_start = smem + num_requests;  // [num_requests]

        const uint32_t num_logical_requests = num_requests;
        for (uint32_t r = thread_idx; r < num_logical_requests; r += num_threads)
            request_q_token_start[r] = r * kNextN;
        __syncthreads();

        // Work per request before prefix sum
        for (uint32_t r = thread_idx; r < num_logical_requests; r += num_threads) {
            const auto info = Info::from_q_token(request_q_token_start[r],
                                                 num_q_tokens_total, context_lens, indices);
            prefix_work[r] = info.num_kv_splits * info.num_q_tokens;
        }
        __syncthreads();

        // Inclusive prefix sum by one warp
        if (warp_idx == 0) {
            uint32_t carry = 0;
            for (uint32_t base = 0; base < num_logical_requests; base += 32) {
                const uint32_t r = base + lane_idx;
                const uint32_t v = (r < num_logical_requests) ? prefix_work[r] : 0u;
                const uint32_t scanned = math::warp_inclusive_sum(v, lane_idx) + carry;
                if (r < num_logical_requests)
                    prefix_work[r] = scanned;
                carry = __shfl_sync(0xffffffff, scanned, 31);
            }
        }
        __syncthreads();

        const uint32_t num_total_work = num_logical_requests > 0 ? prefix_work[num_logical_requests - 1] : 0u;

        // Each thread emits one SM start; remainder is assigned to earlier SMs
        const uint32_t q = num_total_work / kNumSMs, rem = num_total_work % kNumSMs;
        for (uint32_t sm_idx = thread_idx; sm_idx <= kNumSMs; sm_idx += num_threads) {
            const uint32_t w = sm_idx * q + (sm_idx < rem ? sm_idx : rem);
            // First request whose prefix_work owns work unit `w`
            uint32_t lo = 0, hi = num_logical_requests;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) / 2;
                if (prefix_work[mid] <= w) lo = mid + 1; else hi = mid;
            }
            const uint32_t request_idx = lo;
            uint32_t q_token_idx, kv_split_idx;
            if (request_idx < num_logical_requests) {
                const uint32_t work_before = (request_idx == 0) ? 0u : prefix_work[request_idx - 1];
                const uint32_t w_in_request = w - work_before;
                const auto info = Info::from_q_token(request_q_token_start[request_idx],
                                                     num_q_tokens_total, context_lens, indices);
                // Align SM starts to request/split boundaries
                q_token_idx = info.q_token_start;
                kv_split_idx = w_in_request / info.num_q_tokens;
            } else {
                // Tail sentinel: one-past-the-end
                q_token_idx = num_q_tokens_total;
                kv_split_idx = 0;
            }
            schedule_meta[sm_idx * 2] = q_token_idx;
            schedule_meta[sm_idx * 2 + 1] = kv_split_idx;
        }
    }
}

// Device scheduler. Two compile-time paths keyed on kIsVarlen:
//   * VARLEN     — OPTIMIZED: reads packed (q_token_start, num_q_tokens) from col0,
//                  Q-block-level allocation, NO device-side search.
//   * NON-VARLEN — NATIVE: resolves geometry via from_q_token, walks Q-block/chunk/
//                  request order exactly as upstream.
template <bool kHasIndices> struct SM100IndicesStorage { const uint32_t* indices; };
template <> struct SM100IndicesStorage<false> {};
template <bool kHasCuSeqlens> struct SM100CuSeqlensStorage { const uint32_t* cu_seqlens; uint32_t num_segments; };
template <> struct SM100CuSeqlensStorage<false> {};

template <uint32_t kNextN, bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumHeads, uint32_t SPLIT_KV, uint32_t PAGE_KV, uint32_t kSplitsPerChunk>
struct SM100PagedMQALogitsScheduler : SM100IndicesStorage<kIsVarlen>, SM100CuSeqlensStorage<kIsVarlen> {
    static constexpr bool kIsPaged = true;
    static constexpr bool kHasPartialBlock = true;
    static constexpr uint32_t kPageKV = PAGE_KV;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;

    // Only the varlen path packs col0 and allocates at Q-block granularity.
    static constexpr bool kPackedCol0 = kIsVarlen;
    static constexpr bool kUseQBlockAlloc = kIsVarlen;
    static constexpr uint32_t EFF_BLOCK_Q = 16u;
    static constexpr uint32_t kBlockRatio = EFF_BLOCK_Q / BLOCK_Q;

    using Info = RequestInfo<kNextN, kIsContextLens2D, kIsVarlen, BLOCK_Q, SPLIT_KV, PAGE_KV>;

    const uint32_t* context_lens;
    const uint32_t* block_table;
    uint32_t block_table_stride;
    uint32_t num_q_tokens_total;

    Info cur;
    uint32_t cur_kv_split_base;
    uint32_t cur_q_block_in_request;
    uint32_t end_q_token_idx, end_kv_split_idx;
    uint32_t start_q_block_in_request;   // varlen only
    uint32_t end_q_block_in_request;     // varlen only
    bool done;

    uint32_t cur_block_table_row;
    uint32_t cur_q_block_token_base;
    uint32_t cur_num_block_tokens;
    uint32_t cur_request_num_kv_pages;

    CUTLASS_DEVICE const uint32_t* get_indices() const {
        if constexpr (kIsVarlen) return this->indices;
        return nullptr;
    }

    CUTLASS_DEVICE const uint32_t* get_cu_seqlens() const {
        if constexpr (kIsVarlen) return this->cu_seqlens;
        return nullptr;
    }

    CUTLASS_DEVICE uint32_t get_num_segments() const {
        if constexpr (kIsVarlen) return this->num_segments;
        return 0;
    }

    // Build Info from precomputed packed values — varlen only, O(1), NO search
    CUTLASS_DEVICE Info build_info(uint32_t qts, uint32_t nqt) const {
        const uint32_t cl = context_lens[qts + nqt - 1];
        return Info::from_precomputed(qts, nqt, cl, BLOCK_Q);
    }

    // cu_seqlens here is the trailing-total exclusive prefix sum (length num_segments + 1;
    // cu[r] = request r's first q-token, cu[num_segments] = num_q_tokens_total). Mirrors the
    // metadata kernel's fast-path semantics.
    CUTLASS_DEVICE Info build_info_from_cu_seqlens(uint32_t qts) const {
        const uint32_t* cu = get_cu_seqlens();
        const uint32_t num_segments = get_num_segments();
        uint32_t lo = 0, hi = num_segments;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (cu[mid] <= qts) lo = mid + 1; else hi = mid;
        }
        // lo is the first segment whose start > qts; the owning segment is lo - 1.
        const uint32_t seg = lo - 1;
        const uint32_t start = cu[seg];
        const uint32_t end = cu[seg + 1];
        return build_info(start, end - start);
    }

    CUTLASS_DEVICE bool end_in_cur_request() const {
        return cur.q_token_start == end_q_token_idx;
    }

    CUTLASS_DEVICE uint32_t get_cur_kv_split_upper() const {
        if constexpr (kUseQBlockAlloc) {
            if (end_in_cur_request() && cur_q_block_in_request >= end_q_block_in_request)
                return end_kv_split_idx;
            return cur.num_kv_splits;
        } else {
            return end_in_cur_request() ? end_kv_split_idx : cur.num_kv_splits;
        }
    }

    CUTLASS_DEVICE uint32_t get_cur_q_block_upper() const {
        if constexpr (kUseQBlockAlloc) {
            if (end_in_cur_request()) {
                if (end_kv_split_idx == 0) return end_q_block_in_request;
                const uint32_t upper = end_q_block_in_request + 1;
                return (upper < cur.num_q_blocks) ? upper : cur.num_q_blocks;
            }
            return cur.num_q_blocks;
        } else {
            return cur.num_q_blocks;
        }
    }

    CUTLASS_DEVICE SM100PagedMQALogitsScheduler(const uint32_t& sm_idx,
                                                const uint32_t* context_lens,
                                                const uint32_t* schedule_meta,
                                                const uint32_t* indices,
                                                const uint32_t* cu_seqlens,
                                                const uint32_t& num_segments,
                                                const uint32_t* block_table,
                                                const uint32_t& block_table_stride,
                                                const uint32_t& num_q_tokens_total) {
        this->context_lens = context_lens;
        this->block_table = block_table;
        this->block_table_stride = block_table_stride;
        this->num_q_tokens_total = num_q_tokens_total;
        if constexpr (kIsVarlen) {
            this->indices = indices;
            this->cu_seqlens = cu_seqlens;
            this->num_segments = num_segments;
        }

        const uint32_t start_field0 = schedule_meta[sm_idx * 2];
        const uint32_t start_field1 = schedule_meta[sm_idx * 2 + 1];
        const uint32_t end_field0 = schedule_meta[(sm_idx + 1) * 2];
        const uint32_t end_field1 = schedule_meta[(sm_idx + 1) * 2 + 1];

        if constexpr (kUseQBlockAlloc) {
            // ── OPTIMIZED varlen ──
            start_q_block_in_request = (start_field1 >> 16) * kBlockRatio;
            cur_kv_split_base = start_field1 & 0xFFFF;
            end_q_block_in_request = (end_field1 >> 16) * kBlockRatio;
            end_kv_split_idx = end_field1 & 0xFFFF;
            cur_q_block_in_request = start_q_block_in_request;

            // read (q_token_start, num_q_tokens) from packed col0 — NO search
            const uint32_t start_qts = start_field0 & 0xFFFF;
            const uint32_t start_nqt = start_field0 >> 16;
            end_q_token_idx = end_field0 & 0xFFFF;
            done = (start_nqt == 0) or
                   (start_qts == end_q_token_idx and
                    start_q_block_in_request >= end_q_block_in_request and
                    cur_kv_split_base >= end_kv_split_idx);
            if (not done)
                cur = build_info(start_qts, start_nqt);
        } else {
            // ── NATIVE non-varlen (verbatim) ──
            cur_kv_split_base = start_field1;
            end_kv_split_idx = end_field1;
            start_q_block_in_request = 0;
            end_q_block_in_request = 0;
            cur_q_block_in_request = 0;
            end_q_token_idx = end_field0;
            done = (start_field0 >= num_q_tokens_total) or
                   (start_field0 == end_q_token_idx and start_field1 >= end_kv_split_idx);
            if (not done)
                cur = Info::from_q_token(start_field0, num_q_tokens_total, context_lens, get_indices());
        }

        cur_block_table_row = 0;
        cur_q_block_token_base = 0;
        cur_num_block_tokens = 1;
        cur_request_num_kv_pages = 0;
    }

    CUTLASS_DEVICE bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_split_base, uint32_t& num_kv_splits) {
        q_block_idx = 0;
        if (done) return false;

        const uint32_t upper = get_cur_kv_split_upper();
        cur_block_table_row = cur.get_block_table_row();
        uint32_t q_block_token_offset, q_block_num_tokens;
        cur.get_q_block_span(cur_q_block_in_request, q_block_token_offset, q_block_num_tokens);
        cur_q_block_token_base = cur.q_token_start + q_block_token_offset;
        cur_num_block_tokens = q_block_num_tokens;
        cur_request_num_kv_pages = cur.num_kv_pages;
        kv_split_base = cur_kv_split_base;
        const uint32_t remaining = upper - cur_kv_split_base;
        num_kv_splits = (cur.num_q_blocks == 1) ? remaining
                                               : (remaining < kSplitsPerChunk ? remaining : kSplitsPerChunk);

        if constexpr (kUseQBlockAlloc) {
            // ── OPTIMIZED varlen: chunk-outer within Q-block, then Q-block, then request ──
            cur_kv_split_base += num_kv_splits;
            if (cur_kv_split_base >= upper) {
                cur_kv_split_base = 0;
                ++cur_q_block_in_request;
                if (cur_q_block_in_request >= get_cur_q_block_upper()) {
                    if (end_in_cur_request()) {
                        done = true;
                    } else {
                        const uint32_t next_q_token = cur.q_token_start + cur.num_q_tokens;
                        if (next_q_token >= num_q_tokens_total) {
                            done = true;
                        } else {
                            cur = get_cu_seqlens() != nullptr ?
                                build_info_from_cu_seqlens(next_q_token) :
                                Info::from_q_token(next_q_token, num_q_tokens_total, context_lens, get_indices());
                            cur_q_block_in_request = 0;
                            cur_kv_split_base = 0;
                            start_q_block_in_request = 0;
                            if (end_in_cur_request() && end_kv_split_idx == 0 && end_q_block_in_request == 0)
                                done = true;
                        }
                    }
                }
            }
        } else {
            // ── NATIVE non-varlen: Q-block inner, chunk, request order (verbatim) ──
            ++cur_q_block_in_request;
            if (cur_q_block_in_request == cur.num_q_blocks) {
                cur_q_block_in_request = 0;
                cur_kv_split_base += num_kv_splits;
                if (cur_kv_split_base >= upper) {
                    if (cur.q_token_start == end_q_token_idx) {
                        done = true;
                    } else {
                        const uint32_t next_q_token = cur.q_token_start + cur.num_q_tokens;
                        cur_kv_split_base = 0;
                        if (next_q_token >= num_q_tokens_total)
                            done = true;
                        else {
                            cur = Info::from_q_token(next_q_token, num_q_tokens_total, context_lens, get_indices());
                            if (cur.q_token_start == end_q_token_idx and end_kv_split_idx == 0)
                                done = true;
                        }
                    }
                }
            }
        }
        return true;
    }

    CUTLASS_DEVICE uint32_t get_num_block_tokens(const uint32_t&) const { return cur_num_block_tokens; }
    CUTLASS_DEVICE uint32_t get_q_tma_token_base(const uint32_t&) const { return cur_q_block_token_base; }
    CUTLASS_DEVICE static uint32_t get_kv_tma_offset(const uint32_t& kv_split_base, const uint32_t& kv_split_idx) {
        return (kv_split_base + kv_split_idx) * SPLIT_KV;
    }
    CUTLASS_DEVICE uint32_t get_kv_page_coord_by_page_offset(const uint32_t& page_offset) const {
        if (page_offset >= cur_request_num_kv_pages) return 0;
        const auto bt_offset = cur_block_table_row * static_cast<uint64_t>(block_table_stride);
        return block_table[bt_offset + page_offset];
    }
    CUTLASS_DEVICE uint32_t get_logits_row(const uint32_t&, const uint32_t& token_idx) const {
        return cur_q_block_token_base + token_idx;
    }
    CUTLASS_DEVICE uint32_t get_logits_col(const uint32_t& kv_split_base, const uint32_t& kv_split_idx,
                                           const uint32_t& math_thread_idx) const {
        return (kv_split_base + kv_split_idx) * SPLIT_KV + math_thread_idx;
    }
};

} // namespace deep_gemm::sched
