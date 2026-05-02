#!/bin/bash
set -e

# ============================================================
# rebuild_and_test.sh
# 1. Create NEW build dir, build LLVM/MLIR as single LLVM.so + static MLIR
# 2. Link egraph_nncase against LLVM.so + MLIR .a files
# 3. Run tests
# Time: ~1-2 hours
# ============================================================

LLVM_SRC="/root/llvm-project/llvm"
LLVM_BUILD="/root/llvm-project/build-dylib"   # <-- NEW directory, won't touch old build
PROJ="/root/code1/cpp/egraph_nncase"

echo "=== Step 1/3: Configure LLVM/MLIR in NEW build dir: $LLVM_BUILD ==="
mkdir -p "$LLVM_BUILD"
cd "$LLVM_BUILD"
cmake "$LLVM_SRC" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_BUILD_LLVM_DYLIB=ON \
    -DLLVM_LINK_LLVM_DYLIB=ON \
    -DLLVM_TARGETS_TO_BUILD="X86" \
    -DLLVM_ENABLE_PROJECTS="mlir" \
    -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_CXX_FLAGS="-fno-rtti"

echo "=== Step 2/3: Build LLVM+MLIR (j2, ~1-2 hours) ==="
cmake --build . -j2

echo "=== Step 3/3: Build egraph_nncase & run tests ==="
cd "$PROJ"
xmake f -c -y --root --llvm_project_root=/root/llvm-project --llvm_build_dir="$LLVM_BUILD"
xmake build --root egraph_nncase_tests
"$PROJ/build/linux/x86_64/release/egraph_nncase_tests"
echo ""
echo "DONE. All tests should show [PASS] above."
