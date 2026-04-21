#pragma once

#include <string>
#include <unordered_map>

#include "egraph_nncase/egraph/egraph_engine.h"

namespace enn::visualize {

class DotExporter {
public:
    bool WriteEGraph(const egraph::EGraphEngine& egraph,
                     const std::string& path,
                     const std::unordered_map<int, int>* selected = nullptr) const;
};

} // namespace enn::visualize
