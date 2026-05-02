{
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
    files = {
        "src/extract/extractor.cpp"
    },
    depfiles = "extractor.o: src/extract/extractor.cpp  include/egraph_nncase/extract/extractor.h  include/egraph_nncase/cost/cost_model.h  include/egraph_nncase/egraph/egraph_engine.h  include/egraph_nncase/common/types.h  include/egraph_nncase/ir/logical_ir.h\
"
}