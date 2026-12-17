#pragma once

#include "core/tensor.hpp"

#include <functional>
#include <type_traits>

namespace lumen::cpu {

// A scalar operation defines the arithmetic. The two views provide the
// addressing, including zero strides, so only the output needs storage.
template <TensorElement A, TensorElement B, typename Binary>
[[nodiscard]] auto broadcast_binary(TensorView<A> lhs, TensorView<B> rhs, Binary op) {
    using Result = std::remove_cvref_t<std::invoke_result_t<Binary&, const A&, const B&>>;
    const auto shape = broadcast_shape(lhs.shape(), rhs.shape());
    const auto x = lhs.broadcast_to(shape);
    const auto y = rhs.broadcast_to(shape);
    Tensor<Result> result{shape};
    auto output = result.view().span();
    if (x.is_contiguous() && y.is_contiguous()) {
        std::ranges::transform(x.span(), y.span(), output.begin(), op);
    } else {
        for (std::size_t i = 0; i < output.size(); ++i) {
            output[i] = std::invoke(op, x.flat(i), y.flat(i));
        }
    }
    return result;
}

} // namespace lumen::cpu
