#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sched.h>
#endif

namespace extensa::ops {

struct CpuTopologyPlan {
    std::vector<uint32_t> physical_cpus;  // Preferred physical fast cores (hybrid P+E or non-hybrid 1-per-core)
    std::vector<uint32_t> all_cpus;       // physical_cpus followed by remaining logical CPUs (for explicit overrides)
    uint32_t default_threads{1};
};

// Parse a Linux sysfs CPU list string (e.g. "0-5", "0,8", "0,2-5,8\n") into logical CPU IDs.
std::vector<uint32_t> parse_cpu_list_string(const std::string& text);

// Select one logical CPU per physical core from `candidates`, preserving candidate order
// (so P-cores remain ahead of E-cores on Intel hybrid CPUs). `siblings_by_cpu[c]` holds the
// parsed thread_siblings_list for logical CPU `c` (empty/out-of-range treats `c` as its own core).
std::vector<uint32_t> select_one_per_physical_core(const std::vector<uint32_t>& candidates,
                                                   const std::vector<std::vector<uint32_t>>& siblings_by_cpu);

// Build worker pinning order and default thread count from CPU topology inputs.
CpuTopologyPlan build_cpu_topology_plan(uint32_t hw,
                                        const std::vector<uint32_t>& p_cores,
                                        const std::vector<uint32_t>& e_cores,
                                        const std::vector<std::vector<uint32_t>>& siblings_by_cpu);

// Discover live host CPU topology via Linux sysfs.
CpuTopologyPlan discover_cpu_topology();

struct CpuStageProfile {
    uint64_t calls{0};
    double x_quant_ms{0.0};
    double stage5_ms{0.0};
    double inter_quant_ms{0.0};
    double stage6_ms{0.0};
};

// High-throughput multi-threaded AVX2/FMA CPU NVFP4 routed expert engine.
// Runs cold VRAM-missed experts directly out of DDR5 host RAM in parallel with GPU VRAM hits,
// returning only an 8 KB FP32 partial output vector instead of transferring 1.7 MB/expert over PCIe.
class CpuNvfp4Pool {
public:
    CpuNvfp4Pool() = default;
    ~CpuNvfp4Pool();

    CpuNvfp4Pool(const CpuNvfp4Pool&) = delete;
    CpuNvfp4Pool& operator=(const CpuNvfp4Pool&) = delete;

    // num_threads == 0 selects the discovered physical-core default (hybrid P+E or non-hybrid 1-per-core).
    void init(uint32_t num_threads = 0);
    void shutdown();

    // Compute weighted sum of `num_experts` NVFP4 experts on CPU:
    //   out_f32[r] = sum_{k=0..num_experts-1} weights[k] * (down_k[r] @ (silu(gate_k @ x) * (up_k @ x)))
    // Uses exact E2M1 x 2 int8 table + q8_16 activations (lossless per empirical KLD benchmarks).
    void run_experts(const uint8_t* const* host_slots,
                     const float* weights,
                     uint32_t num_experts,
                     const float* x_f32,
                     float* out_f32,
                     uint32_t hidden_size,
                     uint32_t inter_size,
                     uint64_t gate_data_off,
                     uint64_t gate_scale_off,
                     uint64_t up_data_off,
                     uint64_t up_scale_off,
                     uint64_t down_data_off,
                     uint64_t down_scale_off,
                     uint64_t meta_off,
                     float gate_softcap = 0.0f,
                     float up_softcap = 0.0f);

    // Grouped batched execution for prefill: loads ONE expert's weights ONCE from DDR5 RAM
    // and accumulates weighted outputs for all `n_tok` tokens routed to that expert!
    void run_single_expert_batched(const uint8_t* host_slot,
                                   const float* const* x_ptrs,
                                   const float* weights,
                                   float* const* out_ptrs,
                                   uint32_t n_tok,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t gate_data_off,
                                   uint64_t gate_scale_off,
                                   uint64_t up_data_off,
                                   uint64_t up_scale_off,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off,
                                   float gate_softcap = 0.0f,
                                   float up_softcap = 0.0f);

    // Single-barrier grouped layer misses for prefill (B<=32) & DFlash2 verification (B<=8):
    // Quantizes x_batch[batch, hidden] ONCE, runs ALL unique missed experts in just 2 barriers total,
    // unpacking each NVFP4 weight row ONCE across all tokens routed to that expert!
    void run_grouped_misses(const uint8_t* const* unique_slots,
                            const uint32_t* unique_off,
                            const uint32_t* unique_cnt,
                            uint32_t num_unique,
                            const uint32_t* pair_tok,
                            const float* pair_w,
                            const float* x_batch,
                            float* out_batch,
                            uint32_t batch,
                            uint32_t hidden_size,
                            uint32_t inter_size,
                            uint64_t gate_data_off,
                            uint64_t gate_scale_off,
                            uint64_t up_data_off,
                            uint64_t up_scale_off,
                            uint64_t down_data_off,
                            uint64_t down_scale_off,
                            uint64_t meta_off,
                            CpuStageProfile* prof = nullptr,
                            float gate_softcap = 0.0f,
                            float up_softcap = 0.0f);

    uint32_t num_threads() const { return num_threads_; }

private:
    struct Job {
        const uint8_t* const* host_slots{nullptr};
        const float* weights{nullptr};
        const float* x_batch_f32{nullptr};
        float* out_f32{nullptr};
        const uint8_t* single_slot{nullptr};
        float* const* batch_out_ptrs{nullptr};
        const uint32_t* unique_off{nullptr};
        const uint32_t* unique_cnt{nullptr};
        const uint32_t* pair_tok{nullptr};
        const float* pair_w{nullptr};
        uint32_t batch_toks{0};
        uint32_t num_experts{0};
        uint32_t hidden_size{0};
        uint32_t inter_size{0};
        uint64_t gate_data_off{0};
        uint64_t gate_scale_off{0};
        uint64_t up_data_off{0};
        uint64_t up_scale_off{0};
        uint64_t down_data_off{0};
        uint64_t down_scale_off{0};
        uint64_t meta_off{0};
        float gate_softcap{0.0f};
        float up_softcap{0.0f};
        int stage{0};  // 1=decode g+u, 2=decode down, 3=single g+u, 4=single down, 5=grouped g+u, 6=grouped down
    };

    void worker_loop(uint32_t tid);
    void run_stage_slice(uint32_t tid, const Job& job);
    void dispatch_stage(int stage);

    uint32_t num_threads_{0};
    std::vector<uint32_t> worker_cpus_;
    std::vector<std::thread> workers_;
#ifndef _WIN32
    cpu_set_t saved_caller_affinity_{};
    bool has_saved_affinity_{false};
#endif

    // Stage 5A: Pad all hot atomics to separate 64B cache lines (zero cross-core false sharing!)
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<uint32_t> done_count_{0};
    alignas(64) std::atomic<uint32_t> sleeping_{0};
    alignas(64) std::atomic<uint32_t> next_work_{0};
    alignas(64) std::atomic<uint32_t> next_xq_{0};
    alignas(64) std::atomic<uint32_t> xq_done_{0};
    alignas(64) std::atomic<uint32_t> phase5_done_{0};
    alignas(64) std::atomic<uint32_t> next_work6_{0};
    std::mutex cv_mu_;
    std::condition_variable cv_;

    Job cur_job_{};

    // Quantized activation buffers (pre-split even/odd nibbles per 16-element group for zero-shuffle AVX-VNNI)
    static constexpr uint32_t kMaxGroups = 256;  // up to 4096 hidden
    static constexpr uint32_t kMaxExperts = 8;
    static constexpr uint32_t kMaxBatchTok = 64;
    static constexpr uint32_t kMaxGroupedPairs = 512;
    alignas(64) int8_t x_q8_even_[kMaxBatchTok * kMaxGroups * 8]{};
    alignas(64) int8_t x_q8_odd_[kMaxBatchTok * kMaxGroups * 8]{};
    alignas(64) int32_t x_bias12_[kMaxBatchTok * kMaxGroups]{};
    alignas(64) float x_scales_[kMaxBatchTok * kMaxGroups]{};

    std::vector<float> inter_f32_;
    std::vector<int8_t> inter_q8_even_;
    std::vector<int8_t> inter_q8_odd_;
    std::vector<int32_t> inter_bias12_;
    std::vector<float> inter_scales_;
};

}  // namespace extensa::ops
