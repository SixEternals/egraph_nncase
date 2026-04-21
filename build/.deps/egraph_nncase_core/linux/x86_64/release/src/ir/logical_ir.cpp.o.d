{
    depfiles = "logical_ir.o: src/ir/logical_ir.cpp include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/common/types.h\
",
    files = {
        "src/ir/logical_ir.cpp"
    },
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
    depfiles_format = "gcc"
}