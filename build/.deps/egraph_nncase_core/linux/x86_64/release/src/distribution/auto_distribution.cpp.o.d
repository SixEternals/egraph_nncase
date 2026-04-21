{
    depfiles = "build/.objs/egraph_nncase_core/linux/x86_64/release/src/distribution/auto_distribution.cpp.o:  src/distribution/auto_distribution.cpp  include/egraph_nncase/distribution/auto_distribution.h  include/egraph_nncase/common/types.h\
",
    files = {
        "src/distribution/auto_distribution.cpp"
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