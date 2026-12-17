#pragma once

#include <cstdint>
#include <type_traits>

namespace lumen {

enum class DType { f32, f16, bf16, i32 };

// Keep the encodings distinct even though both store 16 bits. Arithmetic
// requires an explicit conversion, just as it does in the GGUF reader.
struct Float16 {
    std::uint16_t bits;
};
struct BFloat16 {
    std::uint16_t bits;
};

template <typename T>
concept TensorElement =
    !std::is_volatile_v<T> && (std::is_same_v<std::remove_const_t<T>, float> ||
                               std::is_same_v<std::remove_const_t<T>, Float16> ||
                               std::is_same_v<std::remove_const_t<T>, BFloat16> ||
                               std::is_same_v<std::remove_const_t<T>, std::int32_t>);

template <TensorElement T> constexpr auto dtype_of() noexcept -> DType {
    using Value = std::remove_const_t<T>;
    if constexpr (std::is_same_v<Value, float>)
        return DType::f32;
    if constexpr (std::is_same_v<Value, Float16>)
        return DType::f16;
    if constexpr (std::is_same_v<Value, BFloat16>)
        return DType::bf16;
    return DType::i32;
}

static_assert(sizeof(float) == 4 && sizeof(Float16) == 2 && sizeof(BFloat16) == 2);
} // namespace lumen
