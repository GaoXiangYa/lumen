#include <lumen/weight_reader.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <stdexcept>
#include <string>

namespace lumen {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little,
              "WeightReader requires a little-endian CPU");

namespace {
auto expand_bf16(std::uint16_t bits) -> float {
    return std::bit_cast<float>(std::uint32_t{bits} << 16);
}

auto expand_f16(std::uint16_t bits) -> float {
    const auto sign = (bits & 0x8000U) << 16;
    const auto exponent = (bits >> 10) & 0x1FU;
    const auto fraction = bits & 0x3FFU;
    if (exponent == 0) {
        // Every binary16 subnormal is an exact multiple of 2^-24 in binary32.
        const float magnitude = static_cast<float>(fraction) * 0x1p-24F;
        return sign ? -magnitude : magnitude;
    }
    // Rebase normal exponents from 15 to 127. Preserve infinities and NaN payloads.
    const auto biased = exponent == 31 ? 255U : exponent + (127U - 15U);
    return std::bit_cast<float>(sign | (biased << 23) | (fraction << 13));
}
} // namespace

auto WeightReader::supports(ggufpp::tensor_type type) noexcept -> bool {
    using enum ggufpp::tensor_type;
    return type == f32 || type == bf16 || type == f16;
}

void WeightReader::check_encoding(const ggufpp::tensor_info& tensor) {
    if (!supports(tensor.type)) {
        throw std::runtime_error(tensor.name + ": expected bf16, f16 or f32, got " +
                                 std::string{ggufpp::layout_of(tensor.type)->name});
    }
}

auto WeightReader::lookup(std::string_view name) const -> const ggufpp::tensor_info& {
    const auto* tensor = document().find_tensor(name);
    if (!tensor) {
        throw std::runtime_error("missing tensor: " + std::string{name});
    }
    check_encoding(*tensor);
    return *tensor;
}

auto WeightReader::load(std::string_view name) -> std::vector<float> {
    const auto count = lookup(name).element_count;
    if (count > std::vector<float>{}.max_size()) {
        throw std::length_error("weight tensor too large: " + std::string{name});
    }
    std::vector<float> result(static_cast<std::size_t>(count));
    read(name, 0, result);
    return result;
}

auto WeightReader::checked_slice(std::string_view name, std::uint64_t first,
                                 std::size_t count) const -> const ggufpp::tensor_info& {
    const auto& tensor = lookup(name);
    if (first > tensor.element_count || count > tensor.element_count - first) {
        throw std::out_of_range(tensor.name + ": weight slice exceeds tensor bounds");
    }
    return tensor;
}

void WeightReader::read_half(std::string_view name, std::uint64_t first,
                             std::span<std::uint16_t> destination) {
    const auto& tensor = checked_slice(name, first, destination.size());
    if (tensor.type != ggufpp::tensor_type::bf16 && tensor.type != ggufpp::tensor_type::f16) {
        throw std::invalid_argument(tensor.name + ": expected a 16-bit floating-point tensor");
    }
    const auto index = static_cast<std::size_t>(&tensor - document().tensors().data());
    file_.read_tensor(index, first * sizeof(std::uint16_t), std::as_writable_bytes(destination));
}

void WeightReader::read(std::string_view name, std::uint64_t first, std::span<float> destination) {
    const auto& tensor = checked_slice(name, first, destination.size());
    const auto index = static_cast<std::size_t>(&tensor - document().tensors().data());
    if (tensor.type == ggufpp::tensor_type::f32) {
        file_.read_tensor(index, first * sizeof(float), std::as_writable_bytes(destination));
        return;
    }

    // Decode in bounded chunks so the embedding table needs no second full-size copy.
    std::array<std::uint16_t, 16384> block;
    while (!destination.empty()) {
        const auto count = std::min(block.size(), destination.size());
        auto encoded = std::span{block}.first(count);
        file_.read_tensor(index, first * sizeof(std::uint16_t), std::as_writable_bytes(encoded));
        if (tensor.type == ggufpp::tensor_type::bf16) {
            std::ranges::transform(encoded, destination.begin(), expand_bf16);
        } else {
            std::ranges::transform(encoded, destination.begin(), expand_f16);
        }
        first += count;
        destination = destination.subspan(count);
    }
}

} // namespace lumen
