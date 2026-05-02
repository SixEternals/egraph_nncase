#include "egraph_nncase/common/types.h"

namespace enn {

std::string ToString(OpKind kind) {
    switch (kind) {
    case OpKind::Input:
        return "Input";
    case OpKind::MatMul:
        return "MatMul";
    case OpKind::Exp:
        return "Exp";
    case OpKind::Add:
        return "Add";
    case OpKind::Transpose:
        return "Transpose";
    case OpKind::Reshape:
        return "Reshape";
    case OpKind::Shard:
        return "Shard";
    case OpKind::Reshard:
        return "Reshard";
    case OpKind::Pack:
        return "Pack";
    case OpKind::Unpack:
        return "Unpack";
    case OpKind::TupleGet:
        return "TupleGet";
    }
    return "UnknownOp";
}

std::string ToString(LayoutKind kind) {
    switch (kind) {
    case LayoutKind::Any:
        return "any";
    case LayoutKind::Flat:
        return "flat";
    case LayoutKind::Blocked:
        return "blocked";
    }
    return "unknown-layout";
}

std::string ToString(SbpKind kind) {
    switch (kind) {
    case SbpKind::None:
        return "none";
    case SbpKind::Split:
        return "split";
    case SbpKind::Broadcast:
        return "broadcast";
    case SbpKind::Partial:
        return "partial";
    }
    return "unknown-sbp";
}

std::string ToString(DTypeKind kind) {
    switch (kind) {
    case DTypeKind::Unknown:
        return "unknown";
    case DTypeKind::Float16:
        return "f16";
    case DTypeKind::Float32:
        return "f32";
    case DTypeKind::Int32:
        return "i32";
    case DTypeKind::Int64:
        return "i64";
    }
    return "unknown-dtype";
}

std::size_t ByteWidth(DTypeKind kind) {
    switch (kind) {
    case DTypeKind::Float16:
        return 2;
    case DTypeKind::Float32:
    case DTypeKind::Int32:
        return 4;
    case DTypeKind::Int64:
        return 8;
    case DTypeKind::Unknown:
        break;
    }
    return 0;
}

} // namespace enn
