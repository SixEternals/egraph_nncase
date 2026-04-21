{
    depfiles = "rewrite_engine.o: src/rewrite/rewrite_engine.cpp  include/egraph_nncase/rewrite/rewrite_engine.h  include/egraph_nncase/egraph/egraph_engine.h  include/egraph_nncase/common/types.h  include/egraph_nncase/ir/logical_ir.h\
",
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
        "src/rewrite/rewrite_engine.cpp"
    },
    depfiles_format = "gcc"
}