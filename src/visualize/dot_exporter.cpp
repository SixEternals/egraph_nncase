#include "egraph_nncase/visualize/dot_exporter.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace enn::visualize {

namespace {

std::string ShapeToString(const std::vector<std::int64_t>& shape) {
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << shape[i];
    }
    os << "]";
    return os.str();
}

std::string DomainMaskToString(const egraph::EquivalenceDomainMask mask) {
    std::ostringstream os;
    bool first = true;
    const auto append = [&](const char* name) {
        if (!first) {
            os << "|";
        }
        os << name;
        first = false;
    };
    if ((mask & egraph::DomainBit(egraph::EquivalenceDomain::Semantic)) != 0) {
        append("semantic");
    }
    if ((mask & egraph::DomainBit(egraph::EquivalenceDomain::Layout)) != 0) {
        append("layout");
    }
    if ((mask & egraph::DomainBit(egraph::EquivalenceDomain::Distribution)) != 0) {
        append("distribution");
    }
    if (first) {
        return "none";
    }
    return os.str();
}

} // namespace

bool DotExporter::WriteEGraph(const egraph::EGraphEngine& egraph,
                              const std::string& path,
                              const std::unordered_map<int, int>* selected) const {
    std::filesystem::path out_path(path);
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream out(path);
    if (!out.is_open()) {
        return false;
    }

    out << "digraph EGraph {\n";
    out << "  rankdir=LR;\n";
    out << "  node [shape=record];\n";
    out << "  label=\"merge_rejections=" << egraph.merge_rejection_count() << "\";\n";

    for (const int class_id : egraph.RootClassIds()) {
        const auto& eclass = egraph.GetClassById(class_id);
        out << "  subgraph cluster_" << class_id << " {\n";
        out << "    label=\"EClass " << class_id << "\\ndomain=" << DomainMaskToString(eclass.metadata.domain_mask)
            << "\";\n";
        out << "    color=gray;\n";
        out << "    class_" << class_id << " [label=\"EClass " << class_id << "\", shape=box];\n";

        for (int node_idx = 0; node_idx < static_cast<int>(eclass.nodes.size()); ++node_idx) {
            const auto& node = eclass.nodes.at(static_cast<std::size_t>(node_idx));
            const std::string node_name = "c" + std::to_string(class_id) + "_n" + std::to_string(node_idx);
            std::ostringstream label;
            label << ToString(node.op) << "\\nlayout=" << ToString(node.layout);
            label << "\\ndomain=" << ToString(node.domain);
            if (!node.label.empty()) {
                label << "\\nname=" << node.label;
            }
            if (node.sbp != SbpKind::None) {
                label << "\\nsbp=" << ToString(node.sbp);
            }
            if (node.tile_m > 0) {
                label << "\\ntile=" << node.tile_m << "x" << node.tile_n << "x" << node.tile_k;
            }
            if (!node.output_tensor.shape.empty() || node.output_tensor.dtype != DTypeKind::Unknown) {
                label << "\\ntensor=" << ShapeToString(node.output_tensor.shape) << ":" << ToString(node.output_tensor.dtype);
            }
            if (node.op == OpKind::Reshape && !node.target_shape.empty()) {
                label << "\\ntarget=" << ShapeToString(node.target_shape);
            } else if (node.op == OpKind::Shard) {
                label << "\\nshard=(" << node.shard_axis << "," << node.shard_parts << ")";
            } else if (node.op == OpKind::Reshard) {
                label << "\\nreshard=" << ToString(node.reshard_from_layout) << "->" << ToString(node.reshard_to_layout);
            }
            out << "    " << node_name << " [label=\"" << label.str() << "\"";
            if (selected != nullptr) {
                const auto selected_it = selected->find(class_id);
                if (selected_it != selected->end() && selected_it->second == node_idx) {
                    out << ", style=filled, fillcolor=lightgreen";
                }
            }
            out << "];\n";

            for (const int child : node.children) {
                out << "    " << node_name << " -> class_" << egraph.Find(child) << ";\n";
            }
        }
        out << "  }\n";
    }

    out << "}\n";
    return true;
}

} // namespace enn::visualize
