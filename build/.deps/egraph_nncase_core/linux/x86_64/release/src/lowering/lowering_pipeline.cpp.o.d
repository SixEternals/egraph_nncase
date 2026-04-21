{
    values = {
        "/usr/bin/g++",
        {
            "-m64",
            "-fvisibility=hidden",
            "-fvisibility-inlines-hidden",
            "-O3",
            "-std=c++20",
            "-I/root/llvm-project/llvm/include",
            "-I/root/llvm-project/mlir/include",
            "-Iinclude",
            "-DNDEBUG"
        }
    },
    files = {
        "src/lowering/lowering_pipeline.cpp"
    },
    depfiles_format = "gcc",
    depfiles = "lowering_pipeline.o: src/lowering/lowering_pipeline.cpp  include/egraph_nncase/lowering/lowering_pipeline.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/common/types.h\
"
}