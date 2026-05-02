#pragma once

#include <memory>
#include <string>
#include <vector>

#include "egraph_nncase/ir/logical_ir.h"

namespace enn::rewrite {

struct RewriteMatch {
    bool matched = false;
    std::vector<int> matched_nodes;
    std::vector<int> replacement_nodes;
};

class IRewriteRule {
public:
    virtual ~IRewriteRule() = default;
    virtual std::string Name() const = 0;
    virtual RewriteMatch Match(const ir::LogicalGraph& graph, int node_id) const = 0;
};

class DataflowRewriteEngine {
public:
    DataflowRewriteEngine() = default;

    void AddRule(std::unique_ptr<IRewriteRule> rule);

    int Run(ir::LogicalGraph* graph);

    const std::vector<std::string>& Diagnostics() const { return diagnostics_; }

private:
    bool ApplyRule(const IRewriteRule& rule, ir::LogicalGraph* graph, int node_id);

    std::vector<std::unique_ptr<IRewriteRule>> rules_;
    std::vector<std::string> diagnostics_;
};

// Built-in rules
std::unique_ptr<IRewriteRule> MakeFoldTwoTransposesRule();

} // namespace enn::rewrite
