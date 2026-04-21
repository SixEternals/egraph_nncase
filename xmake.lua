set_project("egraph_nncase")
set_version("0.1.0")
set_languages("cxx20")

add_rules("mode.debug", "mode.release")

option("llvm_project_root")
    set_default("/root/llvm-project")
    set_showmenu(true)
    set_description("Path to llvm-project source tree")
option_end()

local llvm_root = get_config("llvm_project_root")
if llvm_root then
    local llvm_include = path.join(llvm_root, "llvm", "include")
    local mlir_include = path.join(llvm_root, "mlir", "include")
    if os.isdir(llvm_include) then
        add_includedirs(llvm_include, {public = true})
    end
    if os.isdir(mlir_include) then
        add_includedirs(mlir_include, {public = true})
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
        "src/ir/logical_ir.cpp",
        "src/ir/ir_validator.cpp",
        "src/egraph/egraph_engine.cpp",
        "src/rewrite/rewrite_engine.cpp",
        "src/cost/cost_model.cpp",
        "src/extract/extractor.cpp",
        "src/lowering/lowering_pipeline.cpp",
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
