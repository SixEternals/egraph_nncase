{
    depfiles = "rewrite_engine.o: src/rewrite/rewrite_engine.cpp  include/egraph_nncase/rewrite/rewrite_engine.h  include/egraph_nncase/egraph/egraph_engine.h  include/egraph_nncase/common/types.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/ir/shape_inference.h\
",
    files = {
        "src/rewrite/rewrite_engine.cpp"
    },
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
    }
}