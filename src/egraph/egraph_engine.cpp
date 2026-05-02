#include "egraph_nncase/egraph/egraph_engine.h"

#include <algorithm>
#include <functional>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace {

inline void HashCombine(std::size_t& seed, std::size_t value) {
    seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6U) + (seed >> 2U);
}

} // namespace

namespace enn::egraph {

std::string ToString(const EquivalenceDomain domain) {
    switch (domain) {
    case EquivalenceDomain::Semantic:
        return "semantic";
    case EquivalenceDomain::Layout:
        return "layout";
    case EquivalenceDomain::Distribution:
        return "distribution";
    }
    return "unknown-domain";
}

bool ENode::operator==(const ENode& rhs) const {
    return op == rhs.op && children == rhs.children && label == rhs.label && domain == rhs.domain &&
           output_tensor.shape == rhs.output_tensor.shape && output_tensor.dtype == rhs.output_tensor.dtype &&
           layout == rhs.layout && sbp == rhs.sbp && tile_m == rhs.tile_m && tile_n == rhs.tile_n && tile_k == rhs.tile_k &&
           target_shape == rhs.target_shape && shard_axis == rhs.shard_axis && shard_parts == rhs.shard_parts &&
           shard_id == rhs.shard_id && pack_axis == rhs.pack_axis && pack_parts == rhs.pack_parts &&
           unpack_axis == rhs.unpack_axis && unpack_parts == rhs.unpack_parts && unpack_index == rhs.unpack_index &&
           reshard_from_layout == rhs.reshard_from_layout && reshard_to_layout == rhs.reshard_to_layout;
}

std::size_t ENodeHash::operator()(const ENode& node) const noexcept {
    std::size_t seed = static_cast<std::size_t>(node.op);
    HashCombine(seed, static_cast<std::size_t>(node.domain));
    HashCombine(seed, static_cast<std::size_t>(node.layout));
    HashCombine(seed, static_cast<std::size_t>(node.sbp));
    HashCombine(seed, static_cast<std::size_t>(node.output_tensor.dtype));
    HashCombine(seed, std::hash<std::string>{}(node.label));
    HashCombine(seed, std::hash<int>{}(node.tile_m));
    HashCombine(seed, std::hash<int>{}(node.tile_n));
    HashCombine(seed, std::hash<int>{}(node.tile_k));
    HashCombine(seed, std::hash<int>{}(node.shard_axis));
    HashCombine(seed, std::hash<int>{}(node.shard_parts));
    HashCombine(seed, std::hash<int>{}(node.shard_id));
    HashCombine(seed, std::hash<int>{}(node.pack_axis));
    HashCombine(seed, std::hash<int>{}(node.pack_parts));
    HashCombine(seed, std::hash<int>{}(node.unpack_axis));
    HashCombine(seed, std::hash<int>{}(node.unpack_parts));
    HashCombine(seed, std::hash<int>{}(node.unpack_index));
    HashCombine(seed, static_cast<std::size_t>(node.reshard_from_layout));
    HashCombine(seed, static_cast<std::size_t>(node.reshard_to_layout));
    for (const std::int64_t dim : node.output_tensor.shape) {
        HashCombine(seed, std::hash<std::int64_t>{}(dim));
    }
    for (const std::int64_t dim : node.target_shape) {
        HashCombine(seed, std::hash<std::int64_t>{}(dim));
    }
    for (const int child : node.children) {
        HashCombine(seed, std::hash<int>{}(child));
    }
    return seed;
}

EquivalenceDomain EGraphEngine::InferDomainFromOp(const OpKind op) {
    switch (op) {
    case OpKind::Pack:
    case OpKind::Unpack:
        return EquivalenceDomain::Layout;
    case OpKind::Shard:
    case OpKind::Reshard:
        return EquivalenceDomain::Distribution;
    case OpKind::Input:
    case OpKind::MatMul:
    case OpKind::Exp:
    case OpKind::Add:
    case OpKind::Transpose:
    case OpKind::Reshape:
        return EquivalenceDomain::Semantic;
    }
    return EquivalenceDomain::Semantic;
}

EquivalenceDomainMask EGraphEngine::DomainMaskForNode(const ENode& node) {
    return DomainBit(node.domain);
}

bool EGraphEngine::IsSingleDomainMask(const EquivalenceDomainMask domain_mask) {
    return domain_mask != 0 && (domain_mask & (domain_mask - 1U)) == 0;
}

void EGraphEngine::RefreshEClassDomainMask(const int eclass_id) {
    const int root = FindMutable(eclass_id);
    if (root < 0) {
        return;
    }
    auto& eclass = classes_.at(static_cast<std::size_t>(root));
    EquivalenceDomainMask mask = 0;
    for (const auto& node : eclass.nodes) {
        mask |= DomainMaskForNode(node);
    }
    if (mask == 0) {
        mask = DomainBit(EquivalenceDomain::Semantic);
    }
    eclass.metadata.domain_mask = mask;
}

bool EGraphEngine::IsMergeAllowed(const EquivalenceDomainMask lhs,
                                  const EquivalenceDomainMask rhs,
                                  std::string* reason) const {
    if (lhs == rhs) {
        return true;
    }
    if (merge_policy_.allow_cross_domain_merge) {
        return true;
    }

    const auto semantic = DomainBit(EquivalenceDomain::Semantic);
    const auto layout = DomainBit(EquivalenceDomain::Layout);
    const auto distribution = DomainBit(EquivalenceDomain::Distribution);
    const auto only_semantic_layout = (lhs | rhs) == (semantic | layout);
    const auto has_distribution = ((lhs | rhs) & distribution) != 0;

    if (only_semantic_layout && merge_policy_.allow_semantic_layout_bridge) {
        return true;
    }
    if (has_distribution && ((lhs | rhs) == (semantic | distribution)) && merge_policy_.allow_semantic_distribution_bridge) {
        return true;
    }
    if (has_distribution && ((lhs | rhs) == (layout | distribution)) && merge_policy_.allow_layout_distribution_bridge) {
        return true;
    }

    if (reason != nullptr) {
        *reason = "merge rejected: incompatible equivalence domains lhs_mask=" + std::to_string(lhs) +
                  " rhs_mask=" + std::to_string(rhs);
    }
    return false;
}

void EGraphEngine::RecordMergeReject(std::string reason) {
    ++merge_rejection_count_;
    last_merge_rejection_reason_ = reason;
    merge_rejection_reasons_.push_back(std::move(reason));
    constexpr std::size_t kMaxReasons = 64;
    if (merge_rejection_reasons_.size() > kMaxReasons) {
        merge_rejection_reasons_.erase(merge_rejection_reasons_.begin());
    }
}

void EGraphEngine::NormalizeNode(ENode& node, const bool normalize_children) const {
    if (normalize_children) {
        for (int& child : node.children) {
            child = Find(child);
        }
    }

    const auto canon_it = canonicalizers_.find(static_cast<int>(node.op));
    if (canon_it != canonicalizers_.end()) {
        for (const auto& canonicalizer : canon_it->second) {
            canonicalizer(node);
        }
    }
}

int EGraphEngine::FindMutable(int id) {
    if (id < 0 || id >= static_cast<int>(parent_.size())) {
        return -1;
    }
    int root = id;
    while (parent_[root] != root) {
        root = parent_[root];
    }
    while (parent_[id] != id) {
        const int next = parent_[id];
        parent_[id] = root;
        id = next;
    }
    return root;
}

int EGraphEngine::Find(int id) const {
    if (id < 0 || id >= static_cast<int>(parent_.size())) {
        return -1;
    }
    int root = id;
    while (parent_[root] != root) {
        root = parent_[root];
    }
    return root;
}

bool EGraphEngine::SetRootChecked(const int id) {
    const int canonical = FindMutable(id);
    if (canonical < 0) {
        return false;
    }
    root_ = canonical;
    return true;
}

int EGraphEngine::AddENode(const ENode& raw_node) {
    ENode node = raw_node;
    if (node.domain == EquivalenceDomain::Semantic &&
        (node.op == OpKind::Pack || node.op == OpKind::Unpack || node.op == OpKind::Shard || node.op == OpKind::Reshard)) {
        node.domain = InferDomainFromOp(node.op);
    }
    NormalizeNode(node, true);

    const auto memo_it = memo_.find(node);
    if (memo_it != memo_.end()) {
        return FindMutable(memo_it->second);
    }

    const int class_id = static_cast<int>(classes_.size());
    EClass eclass;
    eclass.id = class_id;
    eclass.nodes = {node};
    eclass.metadata.domain_mask = DomainMaskForNode(node);
    classes_.push_back(std::move(eclass));
    parent_.push_back(class_id);
    memo_[node] = class_id;
    MarkDirty(class_id);
    return class_id;
}

void EGraphEngine::AddAlternative(int eclass_id, const ENode& raw_node) {
    const int root = FindMutable(eclass_id);
    if (root < 0) {
        return;
    }

    ENode node = raw_node;
    if (node.domain == EquivalenceDomain::Semantic &&
        (node.op == OpKind::Pack || node.op == OpKind::Unpack || node.op == OpKind::Shard || node.op == OpKind::Reshard)) {
        node.domain = InferDomainFromOp(node.op);
    }
    NormalizeNode(node, true);

    const auto memo_it = memo_.find(node);
    if (memo_it != memo_.end()) {
        (void)MergeEx(root, memo_it->second);
        return;
    }

    auto& eclass = classes_.at(static_cast<std::size_t>(root));
    const auto node_mask = DomainMaskForNode(node);
    std::string reject_reason;
    if (!IsMergeAllowed(eclass.metadata.domain_mask, node_mask, &reject_reason)) {
        RecordMergeReject("add-alternative rejected for eclass " + std::to_string(root) + ": " + reject_reason);
        return;
    }

    auto& nodes = eclass.nodes;
    if (std::find(nodes.begin(), nodes.end(), node) == nodes.end()) {
        nodes.push_back(node);
        eclass.metadata.domain_mask |= node_mask;
        MarkDirty(root);
    }
    memo_[node] = root;
}

void EGraphEngine::MergeMetadata(EClass& dst, const EClass& src) {
    for (const auto& [key, value] : src.metadata.attributes) {
        dst.metadata.attributes.try_emplace(key, value);
    }
    dst.metadata.domain_mask |= src.metadata.domain_mask;
}

MergeResult EGraphEngine::MergeEx(int a, int b) {
    MergeResult result;
    int ra = FindMutable(a);
    int rb = FindMutable(b);
    if (ra < 0 || rb < 0 || ra == rb) {
        result.success = (ra >= 0 && rb >= 0);
        result.changed = false;
        result.canonical_id = (ra >= 0) ? ra : rb;
        result.absorbed_id = -1;
        if (ra < 0 || rb < 0) {
            result.error_message = "invalid eclass id";
        }
        return result;
    }

    const auto mask_a = classes_.at(static_cast<std::size_t>(ra)).metadata.domain_mask;
    const auto mask_b = classes_.at(static_cast<std::size_t>(rb)).metadata.domain_mask;
    std::string reject_reason;
    if (!IsMergeAllowed(mask_a, mask_b, &reject_reason)) {
        RecordMergeReject(reject_reason);
        result.success = false;
        result.changed = false;
        result.canonical_id = ra;
        result.absorbed_id = rb;
        result.error_message = reject_reason;
        return result;
    }

    auto& class_a = classes_.at(static_cast<std::size_t>(ra));
    auto& class_b = classes_.at(static_cast<std::size_t>(rb));
    if (class_a.nodes.size() < class_b.nodes.size()) {
        std::swap(ra, rb);
    }

    parent_[rb] = ra;
    auto& dst = classes_.at(static_cast<std::size_t>(ra)).nodes;
    auto& src = classes_.at(static_cast<std::size_t>(rb)).nodes;
    dst.insert(dst.end(), src.begin(), src.end());
    src.clear();
    MergeMetadata(classes_.at(static_cast<std::size_t>(ra)), classes_.at(static_cast<std::size_t>(rb)));
    RefreshEClassDomainMask(ra);
    if (root_ == rb) {
        root_ = ra;
    }

    MarkDirty(ra);
    result.success = true;
    result.changed = true;
    result.canonical_id = ra;
    result.absorbed_id = rb;
    return result;
}

void EGraphEngine::Merge(const int a, const int b) {
    (void)MergeEx(a, b);
}

std::vector<int> EGraphEngine::BuildRebuildWorklist(const RebuildOptions& options) {
    std::vector<int> class_ids;

    if (options.incremental && !dirty_classes_.empty()) {
        class_ids.reserve(dirty_classes_.size());
        for (const int class_id : dirty_classes_) {
            const int root = FindMutable(class_id);
            if (root >= 0) {
                class_ids.push_back(root);
            }
        }
        std::sort(class_ids.begin(), class_ids.end());
        class_ids.erase(std::unique(class_ids.begin(), class_ids.end()), class_ids.end());

        // Global dedup needs a full pass to maintain whole-graph congruence closure.
        if (options.enable_global_dedup) {
            class_ids.clear();
        }
    }

    if (class_ids.empty()) {
        class_ids.reserve(classes_.size());
        for (int class_id = 0; class_id < static_cast<int>(classes_.size()); ++class_id) {
            class_ids.push_back(class_id);
        }
    }
    return class_ids;
}

void EGraphEngine::ReindexMemo(const bool normalize_children) {
    memo_.clear();
    for (int class_id = 0; class_id < static_cast<int>(classes_.size()); ++class_id) {
        if (FindMutable(class_id) != class_id) {
            continue;
        }
        const auto& nodes = classes_.at(static_cast<std::size_t>(class_id)).nodes;
        for (ENode node : nodes) {
            NormalizeNode(node, normalize_children);
            if (memo_.find(node) == memo_.end()) {
                memo_[std::move(node)] = class_id;
            }
        }
    }
}

bool EGraphEngine::CheckInvariants(std::string* error_message) const {
    for (int class_id = 0; class_id < static_cast<int>(classes_.size()); ++class_id) {
        const int root = Find(class_id);
        if (root < 0 || root >= static_cast<int>(classes_.size())) {
            if (error_message != nullptr) {
                *error_message = "invalid parent/find root for class " + std::to_string(class_id);
            }
            return false;
        }
        if (Find(root) != root) {
            if (error_message != nullptr) {
                *error_message = "find(root) must be root, got class " + std::to_string(class_id);
            }
            return false;
        }
    }

    for (int class_id = 0; class_id < static_cast<int>(classes_.size()); ++class_id) {
        if (Find(class_id) != class_id) {
            continue;
        }
        const auto& eclass = classes_.at(static_cast<std::size_t>(class_id));
        EquivalenceDomainMask recomputed_mask = 0;
        for (const auto& node : eclass.nodes) {
            recomputed_mask |= DomainMaskForNode(node);
            for (const int child : node.children) {
                if (Find(child) < 0) {
                    if (error_message != nullptr) {
                        *error_message = "invalid child class id in eclass " + std::to_string(class_id);
                    }
                    return false;
                }
            }
        }
        if (recomputed_mask == 0) {
            recomputed_mask = DomainBit(EquivalenceDomain::Semantic);
        }
        if (eclass.metadata.domain_mask != recomputed_mask) {
            if (error_message != nullptr) {
                *error_message = "domain mask mismatch in eclass " + std::to_string(class_id);
            }
            return false;
        }
        if (!merge_policy_.allow_cross_domain_merge && !IsSingleDomainMask(recomputed_mask)) {
            const auto semantic = DomainBit(EquivalenceDomain::Semantic);
            const auto layout = DomainBit(EquivalenceDomain::Layout);
            const auto distribution = DomainBit(EquivalenceDomain::Distribution);
            const bool semantic_layout_only =
                recomputed_mask == (semantic | layout) && merge_policy_.allow_semantic_layout_bridge;
            const bool semantic_distribution_only =
                recomputed_mask == (semantic | distribution) && merge_policy_.allow_semantic_distribution_bridge;
            const bool layout_distribution_only =
                recomputed_mask == (layout | distribution) && merge_policy_.allow_layout_distribution_bridge;
            if (!(semantic_layout_only || semantic_distribution_only || layout_distribution_only)) {
                if (error_message != nullptr) {
                    *error_message = "illegal mixed-domain eclass " + std::to_string(class_id);
                }
                return false;
            }
        }
    }

    for (const auto& [node, class_id] : memo_) {
        const int root = Find(class_id);
        if (root < 0) {
            if (error_message != nullptr) {
                *error_message = "memo points to invalid class id";
            }
            return false;
        }
        const auto& nodes = classes_.at(static_cast<std::size_t>(root)).nodes;
        if (std::find(nodes.begin(), nodes.end(), node) == nodes.end()) {
            if (error_message != nullptr) {
                *error_message = "memo entry cannot be found in target eclass";
            }
            return false;
        }
    }

    return true;
}

RebuildResult EGraphEngine::RebuildEx(const RebuildOptions& options) {
    RebuildResult result;
    if (options.max_rounds <= 0) {
        result.error_message = "max_rounds must be > 0";
        return result;
    }

    bool changed = false;
    int rounds = 0;
    do {
        changed = false;
        memo_.clear();
        const std::vector<int> worklist = BuildRebuildWorklist(options);
        for (const int class_id : worklist) {
            if (FindMutable(class_id) != class_id) {
                continue;
            }

            auto& nodes = classes_.at(static_cast<std::size_t>(class_id)).nodes;
            std::vector<ENode> normalized;
            normalized.reserve(nodes.size());
            std::unordered_set<ENode, ENodeHash> local_seen;

            for (ENode node : nodes) {
                NormalizeNode(node, options.normalize_children);
                if (!local_seen.insert(node).second) {
                    ++result.deduped_nodes;
                    continue;
                }

                if (options.enable_global_dedup) {
                    const auto memo_it = memo_.find(node);
                    if (memo_it != memo_.end()) {
                        const int other = FindMutable(memo_it->second);
                        if (other != class_id) {
                            const auto merge = MergeEx(class_id, other);
                            if (merge.changed) {
                                changed = true;
                                ++result.merges;
                            }
                            continue;
                        }
                    }
                }
                memo_[node] = class_id;
                normalized.push_back(std::move(node));
            }
            classes_.at(static_cast<std::size_t>(class_id)).nodes = std::move(normalized);
            RefreshEClassDomainMask(class_id);
        }
        ++rounds;
    } while (changed && rounds < options.max_rounds);
    result.rounds = rounds;

    if (root_ >= 0) {
        root_ = FindMutable(root_);
    }

    if (options.incremental && !options.enable_global_dedup) {
        ReindexMemo(options.normalize_children);
    }

    result.success = true;
    result.changed = (result.merges > 0 || result.deduped_nodes > 0);
    result.merge_rejections = static_cast<int>(merge_rejection_count_);
    if (options.run_invariant_check) {
        std::string invariant_error;
        if (!CheckInvariants(&invariant_error)) {
            result.success = false;
            result.error_message = "invariant check failed: " + invariant_error;
        }
    }
    dirty_classes_.clear();
    return result;
}

void EGraphEngine::Rebuild() {
    (void)RebuildEx();
}

void EGraphEngine::RegisterCanonicalizer(const OpKind op, NodeCanonicalizer canonicalizer) {
    canonicalizers_[static_cast<int>(op)].push_back(std::move(canonicalizer));
}

bool EGraphEngine::SetEClassMetadata(const int eclass_id, std::string key, std::string value) {
    const int root = FindMutable(eclass_id);
    if (root < 0) {
        return false;
    }
    classes_.at(static_cast<std::size_t>(root)).metadata.attributes[std::move(key)] = std::move(value);
    MarkDirty(root);
    return true;
}

const EClass::Metadata* EGraphEngine::TryGetEClassMetadata(const int eclass_id) const {
    const int root = Find(eclass_id);
    if (root < 0) {
        return nullptr;
    }
    return &classes_.at(static_cast<std::size_t>(root)).metadata;
}

void EGraphEngine::MarkDirty(const int eclass_id) {
    const int root = FindMutable(eclass_id);
    if (root >= 0) {
        dirty_classes_.insert(root);
    }
}

int EGraphEngine::ImportFromLogical(const ir::LogicalGraph& graph) {
    classes_.clear();
    parent_.clear();
    memo_.clear();
    dirty_classes_.clear();
    merge_rejection_count_ = 0;
    last_merge_rejection_reason_.clear();
    merge_rejection_reasons_.clear();
    root_ = -1;

    if (graph.size() == 0 || graph.root() < 0) {
        return -1;
    }

    std::vector<int> cache(graph.size(), -1);
    std::function<int(int)> lower_node = [&](int logical_id) -> int {
        if (cache.at(static_cast<std::size_t>(logical_id)) >= 0) {
            return cache.at(static_cast<std::size_t>(logical_id));
        }

        const auto& node = graph.node(logical_id);
        std::vector<int> children;
        children.reserve(node.inputs.size());
        for (const int in : node.inputs) {
            children.push_back(lower_node(in));
        }

        ENode enode;
        enode.op = node.op;
        enode.children = std::move(children);
        enode.label = node.name;
        enode.domain = InferDomainFromOp(node.op);
        enode.output_tensor = node.output_tensor;
        enode.layout = node.layout;
        enode.sbp = node.sbp;
        enode.tile_m = node.tile_m;
        enode.tile_n = node.tile_n;
        enode.tile_k = node.tile_k;
        enode.target_shape = node.target_shape;
        enode.shard_axis = node.shard_axis;
        enode.shard_parts = node.shard_parts;
        enode.shard_id = node.shard_id;
        enode.pack_axis = node.pack_axis;
        enode.pack_parts = node.pack_parts;
        enode.unpack_axis = node.unpack_axis;
        enode.unpack_parts = node.unpack_parts;
        enode.unpack_index = node.unpack_index;
        enode.reshard_from_layout = node.reshard_from_layout;
        enode.reshard_to_layout = node.reshard_to_layout;

        const int eclass = AddENode(enode);
        cache.at(static_cast<std::size_t>(logical_id)) = eclass;
        return eclass;
    };

    root_ = lower_node(graph.root());
    (void)RebuildEx();
    return root_;
}

std::vector<int> EGraphEngine::RootClassIds() const {
    std::vector<int> ids;
    ids.reserve(classes_.size());
    for (int class_id = 0; class_id < static_cast<int>(classes_.size()); ++class_id) {
        if (Find(class_id) == class_id && !classes_.at(static_cast<std::size_t>(class_id)).nodes.empty()) {
            ids.push_back(class_id);
        }
    }
    return ids;
}

std::size_t EGraphEngine::eclass_count() const {
    return RootClassIds().size();
}

std::size_t EGraphEngine::enode_count() const {
    std::size_t total = 0;
    for (const int class_id : RootClassIds()) {
        total += classes_.at(static_cast<std::size_t>(class_id)).nodes.size();
    }
    return total;
}

std::string EGraphEngine::DebugString() const {
    std::ostringstream os;
    os << "EGraphEngine(eclasses=" << eclass_count() << ", enodes=" << enode_count() << ", root=" << root_
       << ", merge_rejections=" << merge_rejection_count_ << ")";
    return os.str();
}

} // namespace enn::egraph
