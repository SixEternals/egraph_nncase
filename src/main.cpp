#include <cstring>
#include <iostream>

#include "egraph_nncase/frontend/mlir_importer.h"
#include "egraph_nncase/pipeline.h"

int main(int argc, char* argv[]) {
    if (argc >= 2 && std::strcmp(argv[1], "--mlir") == 0 && argc >= 3) {
        enn::frontend::MlirImporter importer;
        enn::frontend::MlirImportOptions options;
        options.source_path = argv[2];
        auto result = importer.Import(options);
        if (!result.success) {
            std::cerr << "mlir import failed:\n";
            for (auto& d : result.diagnostics) std::cerr << "  " << d << "\n";
            return 1;
        }
        std::cout << "mlir imported: " << result.graph.size() << " nodes\n";
        return 0;
    }
    const enn::CompilerPipeline pipeline;
    return pipeline.Run() ? 0 : 1;
}
