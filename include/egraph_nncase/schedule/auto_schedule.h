#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace enn::schedule {

struct ScheduleHardwareConfig {
    double peak_flops_gflops = 12000.0;
    double memory_bandwidth_gb_per_s = 300.0;
    double kernel_launch_overhead_ms = 0.002;
    double dtype_bytes = 4.0;
    double shared_memory_bytes_per_block = 64.0 * 1024.0;
    int sm_count = 80;
    int target_blocks_per_sm = 4;
    int register_tile_threshold = 1024;
    int max_register_tile = 4096;
};

struct ScheduleProblem {
    std::string id;
    int global_m = 0;
    int global_n = 0;
    int global_k = 0;
    int local_m = 0;
    int local_n = 0;
    int local_k = 0;
    int num_devices = 1;
};

struct ScheduleCostBreakdown {
    double arithmetic_intensity = 0.0;
    double memory_bytes = 0.0;
    std::size_t block_count = 0;
    double compute_time_ms = 0.0;
    double memory_time_ms = 0.0;
    double roofline_time_ms = 0.0;
    double occupancy_penalty = 1.0;
    double register_penalty = 1.0;
    double edge_penalty = 1.0;
    double launch_overhead_ms = 0.0;
    double total_time_ms = 0.0;
    bool memory_bound = false;
};

struct ScheduleCandidate {
    int problem_m = 0;
    int problem_n = 0;
    int problem_k = 0;
    int tile_m = 0;
    int tile_n = 0;
    int tile_k = 0;
    double total_cost = 0.0;
    ScheduleCostBreakdown cost_breakdown;
    std::string rationale;
};

class AutoSchedule {
public:
    AutoSchedule();
    explicit AutoSchedule(ScheduleHardwareConfig hardware);

    const ScheduleHardwareConfig& hardware() const { return hardware_; }

    std::vector<ScheduleCandidate> EnumerateMatMul(const ScheduleProblem& problem) const;
    std::vector<ScheduleCandidate> EnumerateMatMul(int m, int n, int k) const;
    ScheduleCandidate SearchMatMul(const ScheduleProblem& problem) const;
    ScheduleCandidate SearchMatMul(int m, int n, int k) const;
    std::string ToDebugString(const ScheduleCandidate& candidate) const;

private:
    ScheduleHardwareConfig hardware_;
};

} // namespace enn::schedule
