#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "egraph_nncase/common/types.h"
#include "egraph_nncase/ir/logical_ir.h"

namespace enn::egraph {

enum class EquivalenceDomain {
    Semantic,
    Layout,
    Distribution
};

std::string ToString(EquivalenceDomain domain);

using EquivalenceDomainMask = std::uint32_t;

constexpr EquivalenceDomainMask DomainBit(const EquivalenceDomain domain) {
    return static_cast<EquivalenceDomainMask>(1U << static_cast<std::uint32_t>(domain));
}

struct ENode {
    OpKind op = OpKind::Input;
    std::vector<int> children;
    std::string label;
    EquivalenceDomain domain = EquivalenceDomain::Semantic;
    ir::LogicalTensor output_tensor;
    LayoutKind layout = LayoutKind::Flat;
    SbpKind sbp = SbpKind::None;
    int tile_m = 0;
    int tile_n = 0;
    int tile_k = 0;
    std::vector<std::int64_t> target_shape;
    int shard_axis = -1;
    int shard_parts = 0;
    int shard_id = -1;
    int pack_axis = -1;
    int pack_parts = 0;
    int unpack_axis = -1;
    int unpack_parts = 0;
    int unpack_index = 0;
    LayoutKind reshard_from_layout = LayoutKind::Any;
    LayoutKind reshard_to_layout = LayoutKind::Any;
    int block_rows = 0;
    int block_cols = 0;
    int tuple_index = 0;

    bool operator==(const ENode& rhs) const;
};

struct ENodeHash {
    std::size_t operator()(const ENode& node) const noexcept;
};

struct EClass {
    struct Metadata {
        std::unordered_map<std::string, std::string> attributes;
        EquivalenceDomainMask domain_mask = DomainBit(EquivalenceDomain::Semantic);
    };

    int id = -1;
    std::vector<ENode> nodes;
    Metadata metadata;
};

struct MergePolicy {
    bool allow_cross_domain_merge = false;
    bool allow_semantic_layout_bridge = true;
    bool allow_semantic_distribution_bridge = false;
    bool allow_layout_distribution_bridge = false;
};

struct MergeResult {
    bool success = false;
    bool changed = false;
    int canonical_id = -1;
    int absorbed_id = -1;
    std::string error_message;
};

struct RebuildOptions {
    int max_rounds = 10;
    bool normalize_children = true;
    bool enable_global_dedup = true;
    bool incremental = false;
    bool run_invariant_check = false;
};

struct RebuildResult {
    bool success = false;
    bool changed = false;
    int rounds = 0;
    int merges = 0;
    int deduped_nodes = 0;
    int merge_rejections = 0;
    std::string error_message;
};

class EGraphEngine {
public:
    using NodeCanonicalizer = std::function<void(ENode&)>;

    int ImportFromLogical(const ir::LogicalGraph& graph);
    int AddENode(const ENode& node);
    void AddAlternative(int eclass_id, const ENode& node);

    MergeResult MergeEx(int a, int b);
    void Merge(int a, int b);

    RebuildResult RebuildEx(const RebuildOptions& options = {});
    void Rebuild();

    void SetMergePolicy(MergePolicy policy) { merge_policy_ = policy; }
    const MergePolicy& merge_policy() const { return merge_policy_; }
    std::size_t merge_rejection_count() const { return merge_rejection_count_; }
    const std::vector<std::string>& merge_rejection_reasons() const { return merge_rejection_reasons_; }
    const std::string& last_merge_rejection_reason() const { return last_merge_rejection_reason_; }

    void RegisterCanonicalizer(OpKind op, NodeCanonicalizer canonicalizer);
    bool SetEClassMetadata(int eclass_id, std::string key, std::string value);
    const EClass::Metadata* TryGetEClassMetadata(int eclass_id) const;

    void MarkDirty(int eclass_id);
    std::size_t dirty_class_count() const { return dirty_classes_.size(); }

    int Find(int id) const;
    int root() const { return root_; }
    bool SetRootChecked(int id);
    std::vector<int> RootClassIds() const;
    const EClass& GetClassById(int id) const { return classes_.at(static_cast<std::size_t>(id)); }

    std::size_t eclass_count() const;
    std::size_t enode_count() const;
    std::string DebugString() const;

private:
    static EquivalenceDomain InferDomainFromOp(OpKind op);
    static EquivalenceDomainMask DomainMaskForNode(const ENode& node);
    static bool IsSingleDomainMask(EquivalenceDomainMask domain_mask);
    void RefreshEClassDomainMask(int eclass_id);
    bool IsMergeAllowed(EquivalenceDomainMask lhs, EquivalenceDomainMask rhs, std::string* reason) const;
    void RecordMergeReject(std::string reason);
    bool CheckInvariants(std::string* error_message) const;
    void NormalizeNode(ENode& node, bool normalize_children = true) const;
    void MergeMetadata(EClass& dst, const EClass& src);
    int FindMutable(int id);
    std::vector<int> BuildRebuildWorklist(const RebuildOptions& options);
    void ReindexMemo(bool normalize_children);

    std::vector<EClass> classes_;
    std::vector<int> parent_;
    std::unordered_map<ENode, int, ENodeHash> memo_;
    std::unordered_map<int, std::vector<NodeCanonicalizer>> canonicalizers_;
    std::unordered_set<int> dirty_classes_;
    MergePolicy merge_policy_;
    std::size_t merge_rejection_count_ = 0;
    std::string last_merge_rejection_reason_;
    std::vector<std::string> merge_rejection_reasons_;
    int root_ = -1;
};

} // namespace enn::egraph
