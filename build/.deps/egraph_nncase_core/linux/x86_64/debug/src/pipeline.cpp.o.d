{
    depfiles_format = "gcc",
    values = {
        "/usr/bin/g++",
        {
            "-m64",
            "-g",
            "-O0",
            "-std=c++20",
            "-I/root/llvm-project/llvm/include",
            "-I/root/llvm-project/mlir/include",
            "-I/root/llvm-project/build/include",
            "-Iinclude"
        }
    },
    files = {
        "src/pipeline.cpp"
    },
    depfiles = "pipeline.o: src/pipeline.cpp include/egraph_nncase/pipeline.h  include/egraph_nncase/ir/ir_validator.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/common/types.h  include/egraph_nncase/runtime/cpu_executor.h  include/egraph_nncase/lowering/lowering_pipeline.h  include/egraph_nncase/egraph/egraph_engine.h  include/egraph_nncase/cost/cost_model.h  include/egraph_nncase/distribution/auto_distribution.h  include/egraph_nncase/extract/extractor.h  include/egraph_nncase/frontend/frontend.h  include/egraph_nncase/rewrite/rewrite_engine.h  include/egraph_nncase/schedule/auto_schedule.h  include/egraph_nncase/visualize/dot_exporter.h\
"
}