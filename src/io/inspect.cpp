#include <lumen/inspect.hpp>

#include "models/qwen35/model.hpp"
#include <ggufpp/file.hpp>

#include <algorithm>
#include <iomanip>
#include <map>
#include <ostream>
#include <sstream>

namespace lumen {
namespace {

auto format_bytes(std::uint64_t bytes) -> std::string {
    if (bytes < 1024 * 1024) {
        return std::to_string(bytes) + " bytes";
    }
    std::ostringstream text;
    text << bytes << " bytes (" << std::fixed << std::setprecision(2)
         << static_cast<double>(bytes) / (1024 * 1024) << " MiB)";
    return text.str();
}

void print_directory(const ggufpp::Document& doc, bool list_tensors, std::ostream& out) {
    std::uint64_t bytes = 0;
    std::map<ggufpp::tensor_type, std::size_t> counts;
    for (const auto& tensor : doc.tensors()) {
        bytes += tensor.byte_size;
        ++counts[tensor.type];
    }
    out << "Tensors: " << doc.tensors().size() << " (" << format_bytes(bytes)
        << " excluding padding)\n";
    for (const auto& [type, count] : counts) {
        out << "  " << ggufpp::layout_of(type)->name << ": " << count;
        if (type != ggufpp::tensor_type::bf16 && type != ggufpp::tensor_type::f32) {
            out << " (inspection only, CPU requires BF16/F32)";
        }
        out << '\n';
    }
    if (list_tensors) {
        out << "\nTensor directory (GGUF order, absolute byte offsets)\n";
        for (const auto& tensor : doc.tensors()) {
            out << tensor.name << ' ' << qwen35::format_shape(tensor.dimensions) << ' '
                << ggufpp::layout_of(tensor.type)->name << " | " << tensor.byte_size << " bytes @ "
                << tensor.file_offset << '\n';
        }
    }
}

} // namespace

void inspect(const std::filesystem::path& path, const InspectOptions& options, std::ostream& out) {
    const auto file = ggufpp::File::open(path);
    const auto& doc = file.document();
    const auto config = qwen35::read_config(doc);
    const auto context = options.context.value_or(std::min(config.max_context, 4096U));
    const auto budget = qwen35::estimate_state(config, context);
    const auto full = static_cast<std::size_t>(
        std::ranges::count(config.layers, qwen35::LayerKind::full_attention));

    out << "GGUF v" << doc.version() << " | qwen35 | " << doc.file_size() << " bytes\n";
    if (const auto* entry = doc.find_metadata("general.name")) {
        if (const auto* name = entry->get_if<std::string>()) {
            out << "Model: " << *name << '\n';
        }
    }
    out << "Layers: " << config.layers.size() << " (" << config.layers.size() - full
        << " DeltaNet, " << full << " full attention)\n";
    if (config.mtp_layers) {
        out << "Skipped MTP blocks: " << config.mtp_layers << '\n';
    }
    out << "Hidden: " << config.hidden << " | FFN: " << config.intermediate
        << " | vocabulary: " << config.vocab << " | max context: " << config.max_context << '\n'
        << "Full attention: Q/KV heads " << config.query_heads << '/' << config.kv_heads
        << " | head dim " << config.head_dim << " | RoPE dim " << config.rotary_dim << '\n'
        << "DeltaNet: K/V heads " << config.key_heads << '/' << config.value_heads
        << " | state dim " << config.state_dim << " | conv kernel " << config.conv_kernel << '\n'
        << "Output weights: "
        << (doc.find_tensor("output.weight") ? "independent" : "tied to token_embd.weight")
        << "\n\nEstimated state per request (" << context << " positions)\n"
        << "  KV (16-bit): " << budget.kv_per_token << " bytes/token, "
        << format_bytes(budget.kv_per_token * context) << '\n'
        << "  Recurrent (FP32): " << format_bytes(budget.recurrent) << '\n'
        << "  Convolution (FP32): " << format_bytes(budget.convolution) << '\n'
        << "  Total: " << format_bytes(budget.total) << "\n\n";

    print_directory(doc, options.list_tensors, out);
    qwen35::validate_weights(doc, config);
    out << "Required tensor shapes: OK (payload not checked)\n";
}

} // namespace lumen
