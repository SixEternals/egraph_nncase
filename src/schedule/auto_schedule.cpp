#include "egraph_nncase/schedule/auto_schedule.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace enn::schedule {

namespace {

double PositiveOrFallback(const double value, const double fallback) {
    return value > 0.0 ? value : fallback;
}

int PositiveOrFallback(const int value, const int fallback) {
    return value > 0 ? value : fallback;
}

int CeilDiv(const int value, const int divisor) {
    return (value + divisor - 1) / divisor;
}

ScheduleProblem MakeLegacyProblem(const int m, const int n, const int k) {
    ScheduleProblem problem;
    problem.id = "matmul";
    problem.global_m = m;
    problem.global_n = n;
    problem.global_k = k;
    problem.local_m = m;
    problem.local_n = n;
    problem.local_k = k;
    problem.num_devices = 1;
    return problem;
}

void AppendUniqueTile(std::vector<int>& values, const int candidate, const int limit) {
    if (candidate <= 0 || candidate > limit) {
        return;
    }
    if (std::find(values.begin(), values.end(), candidate) == values.end()) {
        values.push_back(candidate);
    }
}

std::vector<int> GenerateAxisTiles(const int extent, const std::vector<int>& base_tiles) {
    std::vector<int> values;
    values.reserve(base_tiles.size() + 2);
    for (const int tile : base_tiles) {
        AppendUniqueTile(values, tile, extent);
    }
    AppendUniqueTile(values, extent, extent);
    if (values.empty() && extent > 0) {
        values.push_back(extent);
    }
    std::sort(values.begin(), values.end());
    return values;
}

bool IsCandidatePruned(const ScheduleProblem& problem,
                       const ScheduleCandidate& candidate,
                       const ScheduleHardwareConfig& hardware) {
    if (problem.local_m <= 0 || problem.local_n <= 0 || problem.local_k <= 0) {
        return true;
    }
    if (candidate.tile_m <= 0 || candidate.tile_n <= 0 || candidate.tile_k <= 0) {
        return true;
    }
    if (candidate.tile_m > problem.local_m || candidate.tile_n > problem.local_n || candidate.tile_k > problem.local_k) {
        return true;
    }

    const double dtype_bytes = PositiveOrFallback(hardware.dtype_bytes, 4.0);
    const double shared_memory_limit = PositiveOrFallback(hardware.shared_memory_bytes_per_block, 64.0 * 1024.0);
    const int max_register_tile = PositiveOrFallback(hardware.max_register_tile, 4096);

    const double shared_memory_bytes =
        (static_cast<double>(candidate.tile_m) * candidate.tile_k + static_cast<double>(candidate.tile_k) * candidate.tile_n) *
        dtype_bytes;
    if (shared_memory_bytes > shared_memory_limit) {
        return true;
    }
    if (candidate.tile_m * candidate.tile_n > max_register_tile) {
        return true;
    }
    return false;
}

ScheduleCandidate ScoreCandidate(const ScheduleCandidate& seed,
                                 const ScheduleProblem& problem,
                                 const ScheduleHardwareConfig& hardware) {
    ScheduleCandidate candidate = seed;
    if (problem.local_m <= 0 || problem.local_n <= 0 || problem.local_k <= 0 || candidate.tile_m <= 0 ||
        candidate.tile_n <= 0 || candidate.tile_k <= 0) {
        candidate.total_cost = std::numeric_limits<double>::infinity();
        candidate.rationale = "invalid-matmul-shape";
        return candidate;
    }
    candidate.problem_m = problem.local_m;
    candidate.problem_n = problem.local_n;
    candidate.problem_k = problem.local_k;

    const double dtype_bytes = PositiveOrFallback(hardware.dtype_bytes, 4.0);
    const double peak_flops = PositiveOrFallback(hardware.peak_flops_gflops, 12000.0);
    const double memory_bandwidth = PositiveOrFallback(hardware.memory_bandwidth_gb_per_s, 300.0);
    const double launch_overhead_ms = PositiveOrFallback(hardware.kernel_launch_overhead_ms, 0.002);
    const int sm_count = PositiveOrFallback(hardware.sm_count, 80);
    const int target_blocks_per_sm = PositiveOrFallback(hardware.target_blocks_per_sm, 4);
    const int register_tile_threshold = PositiveOrFallback(hardware.register_tile_threshold, 1024);

    const int tile_count_m = CeilDiv(problem.local_m, candidate.tile_m);
    const int tile_count_n = CeilDiv(problem.local_n, candidate.tile_n);
    const int tile_count_k = CeilDiv(problem.local_k, candidate.tile_k);
    const std::size_t block_count = static_cast<std::size_t>(tile_count_m) * static_cast<std::size_t>(tile_count_n);

    const double tile_a_bytes = static_cast<double>(candidate.tile_m) * candidate.tile_k * dtype_bytes;
    const double tile_b_bytes = static_cast<double>(candidate.tile_k) * candidate.tile_n * dtype_bytes;
    const double tile_c_bytes = static_cast<double>(candidate.tile_m) * candidate.tile_n * dtype_bytes;

    const double memory_bytes =
        static_cast<double>(block_count) * (static_cast<double>(tile_count_k) * (tile_a_bytes + tile_b_bytes) + tile_c_bytes);
    const double flops =
        2.0 * static_cast<double>(problem.local_m) * static_cast<double>(problem.local_n) * static_cast<double>(problem.local_k);
    const double compute_time_ms = flops / (peak_flops * 1.0e9) * 1.0e3;
    const double memory_time_ms = memory_bytes / (memory_bandwidth * 1.0e9) * 1.0e3;
    const double roofline_time_ms = std::max(compute_time_ms, memory_time_ms);
    const double arithmetic_intensity = memory_bytes > 0.0 ? flops / memory_bytes : 0.0;

    const double target_blocks = static_cast<double>(sm_count) * static_cast<double>(target_blocks_per_sm);
    const double occupancy_penalty =
        block_count == 0 ? 1.0 : std::max(1.0, std::sqrt(target_blocks / static_cast<double>(block_count)));

    const double register_tile = static_cast<double>(candidate.tile_m) * static_cast<double>(candidate.tile_n);
    double register_penalty = 1.0;
    if (register_tile > static_cast<double>(register_tile_threshold)) {
        register_penalty +=
            ((register_tile - static_cast<double>(register_tile_threshold)) / static_cast<double>(register_tile_threshold)) * 0.15;
    }

    double edge_penalty = 1.0;
    if (problem.local_m % candidate.tile_m != 0) {
        edge_penalty += 0.03;
    }
    if (problem.local_n % candidate.tile_n != 0) {
        edge_penalty += 0.03;
    }
    if (problem.local_k % candidate.tile_k != 0) {
        edge_penalty += 0.02;
    }

    candidate.cost_breakdown.arithmetic_intensity = arithmetic_intensity;
    candidate.cost_breakdown.memory_bytes = memory_bytes;
    candidate.cost_breakdown.block_count = block_count;
    candidate.cost_breakdown.compute_time_ms = compute_time_ms;
    candidate.cost_breakdown.memory_time_ms = memory_time_ms;
    candidate.cost_breakdown.roofline_time_ms = roofline_time_ms;
    candidate.cost_breakdown.occupancy_penalty = occupancy_penalty;
    candidate.cost_breakdown.register_penalty = register_penalty;
    candidate.cost_breakdown.edge_penalty = edge_penalty;
    candidate.cost_breakdown.launch_overhead_ms = static_cast<double>(block_count) * launch_overhead_ms;
    candidate.cost_breakdown.total_time_ms =
        roofline_time_ms * occupancy_penalty * register_penalty * edge_penalty + candidate.cost_breakdown.launch_overhead_ms;
    candidate.cost_breakdown.memory_bound = memory_time_ms >= compute_time_ms;
    candidate.total_cost = candidate.cost_breakdown.total_time_ms;
    candidate.rationale = candidate.cost_breakdown.memory_bound ? "memory-bound" : "compute-bound";
    return candidate;
}

} // namespace

AutoSchedule::AutoSchedule() = default;

AutoSchedule::AutoSchedule(ScheduleHardwareConfig hardware) : hardware_(hardware) {}

std::vector<ScheduleCandidate> AutoSchedule::EnumerateMatMul(const ScheduleProblem& problem) const {
    if (problem.local_m <= 0 || problem.local_n <= 0 || problem.local_k <= 0) {
        return {};
    }

    const std::vector<int> tile_m_values = GenerateAxisTiles(problem.local_m, {8, 16, 32, 64});
    const std::vector<int> tile_n_values = GenerateAxisTiles(problem.local_n, {8, 16, 32, 64});
    const std::vector<int> tile_k_values = GenerateAxisTiles(problem.local_k, {8, 16, 32});

    std::vector<ScheduleCandidate> candidates;
    candidates.reserve(tile_m_values.size() * tile_n_values.size() * tile_k_values.size());
    for (const int tile_m : tile_m_values) {
        for (const int tile_n : tile_n_values) {
            for (const int tile_k : tile_k_values) {
                ScheduleCandidate seed;
                seed.tile_m = tile_m;
                seed.tile_n = tile_n;
                seed.tile_k = tile_k;
                if (IsCandidatePruned(problem, seed, hardware_)) {
                    continue;
                }
                candidates.push_back(ScoreCandidate(seed, problem, hardware_));
            }
        }
    }

    return candidates;
}

std::vector<ScheduleCandidate> AutoSchedule::EnumerateMatMul(int m, int n, int k) const {
    return EnumerateMatMul(MakeLegacyProblem(m, n, k));
}

ScheduleCandidate AutoSchedule::SearchMatMul(const ScheduleProblem& problem) const {
    const auto candidates = EnumerateMatMul(problem);
    ScheduleCandidate best;
    best.problem_m = problem.local_m;
    best.problem_n = problem.local_n;
    best.problem_k = problem.local_k;
    best.total_cost = std::numeric_limits<double>::infinity();
    best.rationale = "no-legal-schedule-candidate";
    for (const auto& candidate : candidates) {
        if (candidate.total_cost < best.total_cost) {
            best = candidate;
        }
    }
    return best;
}

ScheduleCandidate AutoSchedule::SearchMatMul(int m, int n, int k) const {
    return SearchMatMul(MakeLegacyProblem(m, n, k));
}

std::string AutoSchedule::ToDebugString(const ScheduleCandidate& candidate) const {
    std::ostringstream os;
    os << "local=" << candidate.problem_m << "x" << candidate.problem_n << "x" << candidate.problem_k
       << ", tile=" << candidate.tile_m << "x" << candidate.tile_n << "x" << candidate.tile_k
       << ", ai=" << candidate.cost_breakdown.arithmetic_intensity
       << ", blocks=" << candidate.cost_breakdown.block_count
       << ", compute_ms=" << candidate.cost_breakdown.compute_time_ms
       << ", memory_ms=" << candidate.cost_breakdown.memory_time_ms
       << ", roofline_ms=" << candidate.cost_breakdown.roofline_time_ms
       << ", occupancy_penalty=" << candidate.cost_breakdown.occupancy_penalty
       << ", register_penalty=" << candidate.cost_breakdown.register_penalty
       << ", bound=" << (candidate.cost_breakdown.memory_bound ? "memory" : "compute")
       << ", total=" << candidate.total_cost;
    return os.str();
}

} // namespace enn::schedule
