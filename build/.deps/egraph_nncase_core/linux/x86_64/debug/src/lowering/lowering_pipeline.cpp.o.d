{
    files = {
        "src/lowering/lowering_pipeline.cpp"
    },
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
    depfiles_format = "gcc",
    depfiles = "lowering_pipeline.o: src/lowering/lowering_pipeline.cpp  include/egraph_nncase/lowering/lowering_pipeline.h  include/egraph_nncase/egraph/egraph_engine.h  include/egraph_nncase/common/types.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/mlir/mlir_bridge.h  include/egraph_nncase/runtime/cpu_executor.h\
"
}