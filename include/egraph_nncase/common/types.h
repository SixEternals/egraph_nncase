#pragma once

#include <cstddef>
#include <string>

namespace enn {

enum class OpKind {
    Input,
    MatMul,
    Exp,
    Add,
    Transpose,
    Reshape,
    Shard,
    Reshard,
    Pack,
    Unpack,
    TupleGet
};

enum class LayoutKind {
    Any,
    Flat,
    Blocked
};

enum class SbpKind {
    None,
    Split,
    Broadcast,
    Partial
};

enum class DTypeKind {
    Unknown,
    Float16,
    Float32,
    Int32,
    Int64
};

std::string ToString(OpKind kind);
std::string ToString(LayoutKind kind);
std::string ToString(SbpKind kind);
std::string ToString(DTypeKind kind);
std::size_t ByteWidth(DTypeKind kind);

} // namespace enn
