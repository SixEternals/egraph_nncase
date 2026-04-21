{
    depfiles = "types.o: src/common/types.cpp include/egraph_nncase/common/types.h\
",
    files = {
        "src/common/types.cpp"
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