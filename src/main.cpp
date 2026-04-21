#include "egraph_nncase/pipeline.h"

int main() {
    const enn::CompilerPipeline pipeline;
    return pipeline.Run() ? 0 : 1;
}
