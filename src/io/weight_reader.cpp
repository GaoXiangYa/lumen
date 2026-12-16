#include "weight_reader.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <stdexcept>
#include <string>

namespace lumen {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little, "M1 requires a little-endian CPU");

auto WeightReader::lookup(std::string_view name) const -> const ggufpp::tensor_info& {
    const auto* tensor = document().find_tensor(name);
    if (!tensor) {
        throw std::runtime_error("missing tensor: " + std::string{name});
    }
    if (tensor->type != ggufpp::tensor_type::f32 && tensor->type != ggufpp::tensor_type::bf16) {
        throw std::runtime_error(tensor->name + ": expected bf16 or f32, got " +
                                 std::string{ggufpp::layout_of(tensor->type)->name});
    }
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

void WeightReader::read(std::string_view name, std::uint64_t first, std::span<float> destination) {
    const auto& tensor = lookup(name);
    if (first > tensor.element_count || destination.size() > tensor.element_count - first) {
        throw std::out_of_range(tensor.name + ": weight slice exceeds tensor bounds");
    }
    const auto index = static_cast<std::size_t>(&tensor - document().tensors().data());
    if (tensor.type == ggufpp::tensor_type::f32) {
        file_.read_tensor(index, first * sizeof(float), std::as_writable_bytes(destination));
        return;
    }

    // BF16 is the upper half of an IEEE 754 float. Restore the low 16 bits as zero
    // in bounded chunks so a large embedding table needs no second full-size copy.
    std::array<std::uint16_t, 16384> block;
    while (!destination.empty()) {
        const auto count = std::min(block.size(), destination.size());
        auto encoded = std::span{block}.first(count);
        file_.read_tensor(index, first * sizeof(std::uint16_t), std::as_writable_bytes(encoded));
        std::ranges::transform(encoded, destination.begin(), [](std::uint16_t bits) {
            return std::bit_cast<float>(std::uint32_t{bits} << 16);
        });
        first += count;
        destination = destination.subspan(count);
    }
}

} // namespace lumen
