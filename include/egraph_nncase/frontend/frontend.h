#pragma once

#include <string>
#include <vector>

#include "egraph_nncase/ir/logical_ir.h"

namespace enn::frontend {

enum class FrontendCaseKind {
    AttentionLikeSeed,
    TransposeStress,
    BinaryUnaryTranspose,
    LayoutConflict,
    AttentionLikeLayoutConflict
};

struct FrontendCaseEntry {
    FrontendCaseKind kind = FrontendCaseKind::AttentionLikeSeed;
    std::string name;
};

class Frontend {
public:
    ir::LogicalGraph BuildAttentionLikeSeedGraph() const;
    ir::LogicalGraph BuildTransposeStressGraph() const;
    ir::LogicalGraph BuildBinaryUnaryTransposeGraph() const;
    ir::LogicalGraph BuildLayoutConflictGraph() const;
    ir::LogicalGraph BuildAttentionLikeLayoutConflictGraph() const;

    ir::LogicalGraph BuildCase(FrontendCaseKind kind) const;
    std::vector<FrontendCaseEntry> ListCases() const;
};

} // namespace enn::frontend
