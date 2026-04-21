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
        "src/main.cpp"
    },
    depfiles = "main.o: src/main.cpp include/egraph_nncase/pipeline.h  include/egraph_nncase/ir/ir_validator.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/common/types.h\
",
    depfiles_format = "gcc"
}