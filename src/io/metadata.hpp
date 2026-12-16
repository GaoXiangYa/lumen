#pragma once

#include <ggufpp/document.hpp>

#include <stdexcept>
#include <string>
#include <string_view>

namespace lumen {

template <class T> auto metadata(const ggufpp::Document& doc, std::string_view key) -> const T& {
    const auto* entry = doc.find_metadata(key);
    if (!entry) {
        throw std::runtime_error("missing metadata: " + std::string{key});
    }
    const auto* value = entry->get_if<T>();
    if (!value) {
        throw std::runtime_error("wrong metadata type: " + std::string{key});
    }
    return *value;
}

template <class T>
auto metadata_array(const ggufpp::Document& doc, std::string_view key) -> const std::vector<T>& {
    const auto* values = metadata<ggufpp::MetadataArray>(doc, key).get_if<T>();
    if (!values) {
        throw std::runtime_error("wrong array element type: " + std::string{key});
    }
    return *values;
}

} // namespace lumen
