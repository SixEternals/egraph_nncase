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
        "src/runtime/cpu_executor.cpp"
    },
    depfiles = "cpu_executor.o: src/runtime/cpu_executor.cpp  include/egraph_nncase/runtime/cpu_executor.h  include/egraph_nncase/common/types.h  include/egraph_nncase/lowering/lowering_pipeline.h  include/egraph_nncase/egraph/egraph_engine.h  include/egraph_nncase/ir/logical_ir.h\
"
}