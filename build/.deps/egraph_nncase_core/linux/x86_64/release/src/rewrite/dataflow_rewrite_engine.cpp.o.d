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
            "-I/root/llvm-project/build/include",
            "-Iinclude",
            "-fno-rtti",
            "-DNDEBUG"
        }
    },
    depfiles_format = "gcc",
    files = {
        "src/rewrite/dataflow_rewrite_engine.cpp"
    },
    depfiles = "dataflow_rewrite_engine.o: src/rewrite/dataflow_rewrite_engine.cpp  include/egraph_nncase/rewrite/dataflow_rewrite_engine.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/common/types.h\
"
}