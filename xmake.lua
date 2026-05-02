set_project("egraph_nncase")
set_version("0.1.0")
set_languages("cxx20")
add_cxxflags("-fno-rtti")

add_rules("mode.debug", "mode.release")

option("llvm_project_root")
    set_default("/root/llvm-project")
    set_showmenu(true)
    set_description("Path to llvm-project source tree")
option_end()

option("llvm_build_dir")
    set_default("")
    set_showmenu(true)
    set_description("Path to llvm-project build dir (default: $llvm_project_root/build)")
option_end()

local llvm_root = get_config("llvm_project_root")
if llvm_root then
    local llvm_build = get_config("llvm_build_dir")
    if llvm_build == "" then llvm_build = path.join(llvm_root, "build") end
    local llvm_include = path.join(llvm_root, "llvm", "include")
    local mlir_include = path.join(llvm_root, "mlir", "include")
    local llvm_build_include = path.join(llvm_build, "include")
    local llvm_build_lib = path.join(llvm_build, "lib")
    if os.isdir(llvm_include) then
        add_includedirs(llvm_include, {public = true})
    end
    if os.isdir(mlir_include) then
        add_includedirs(mlir_include, {public = true})
    end
    if os.isdir(llvm_build_include) then
        add_includedirs(llvm_build_include, {public = true})
    end
    if os.isdir(llvm_build_lib) then
        add_linkdirs(llvm_build_lib, {public = true})
        add_rpathdirs(llvm_build_lib, {public = true})
        add_links(
            -- Single LLVM shared library (all LLVM symbols in one .so)
            "LLVM",
            -- MLIR dialect libs (first copy — forward pass)
            "MLIRLinalgDialect",
            "MLIRArithDialect",
            "MLIRAffineDialect",
            "MLIRComplexDialect",
            "MLIRTensorDialect",
            "MLIRSCFDialect",
            "MLIRMathDialect",
            "MLIRMemRefDialect",
            "MLIRParser",
            "MLIRAsmParser",
            "MLIRBytecodeReader",
            "MLIRFuncDialect",
            "MLIRIR",
            "MLIRSupport",
            "MLIRFunctionInterfaces",
            "MLIRCallInterfaces",
            "MLIRControlFlowInterfaces",
            "MLIRInferTypeOpInterface",
            "MLIRSideEffectInterfaces",
            -- MLIR dialect libs (second copy — resolves circular deps)
            "MLIRLinalgDialect",
            "MLIRArithDialect",
            "MLIRAffineDialect",
            "MLIRComplexDialect",
            "MLIRTensorDialect",
            "MLIRSCFDialect",
            "MLIRMathDialect",
            "MLIRMemRefDialect",
            "MLIRParser",
            "MLIRAsmParser",
            "MLIRBytecodeReader",
            "MLIRFuncDialect",
            "MLIRIR",
            "MLIRSupport",
            "MLIRFunctionInterfaces",
            "MLIRCallInterfaces",
            "MLIRControlFlowInterfaces",
            "MLIRInferTypeOpInterface",
            "MLIRSideEffectInterfaces",
            {public = true}
        )
        add_syslinks("rt", "dl", "m", "z", "xml2", {public = true})
    end
end

target("egraph_nncase_core")
    set_kind("static")
    add_includedirs("include", {public = true})
    add_headerfiles("include/(**.h)")
    add_files(
        "src/common/types.cpp",
        "src/pipeline.cpp",
        "src/frontend/frontend.cpp",
        "src/frontend/mlir_importer.cpp",
        "src/ir/logical_ir.cpp",
        "src/ir/shape_inference.cpp",
        "src/ir/ir_validator.cpp",
        "src/egraph/egraph_engine.cpp",
        "src/rewrite/rewrite_engine.cpp",
        "src/rewrite/dataflow_rewrite_engine.cpp",
        "src/cost/cost_model.cpp",
        "src/extract/extractor.cpp",
        "src/lowering/lowering_pipeline.cpp",
        "src/mlir/mlir_bridge.cpp",
        "src/mlir/nn_dialect.cpp",
        "src/mlir/nn_passes.cpp",
        "src/mlir/nn_backend.cpp",
        "src/runtime/cpu_executor.cpp",
        "src/distribution/auto_distribution.cpp",
        "src/schedule/auto_schedule.cpp",
        "src/visualize/dot_exporter.cpp"
    )

target("egraph_nncase")
    set_kind("binary")
    add_deps("egraph_nncase_core")
    add_files("src/main.cpp")

target("egraph_nncase_tests")
    set_kind("binary")
    add_deps("egraph_nncase_core")
    add_files("tests/test_main.cpp")
