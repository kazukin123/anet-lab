

#include "anet/tensor_util.hpp"
#include <algorithm>
#include <cstring>
#include <functional>
#include <iostream>
#include <charconv>
#include <limits>
#include "anet/common.hpp"

namespace anet {

    void TensorDict::CopyBatchItem(int64_t batch_index, const TensorDict& single_dict, std::string_view context)
    {
        // 両方の辞書は名前順。過不足は値の違いより先に全件報告する。
        const auto& source = single_dict.dict_;
        if (dict_.size() != source.size() || !std::equal(dict_.begin(), dict_.end(), source.begin(),
            [](const auto& a, const auto& b) { return a.first == b.first; })) {
            std::ostringstream missing, extra;
            for (const auto& [key, value] : dict_) if (!source.contains(key)) missing << " " << key;
            for (const auto& [key, value] : source) if (!dict_.contains(key)) extra << " " << key;
            ANET_SYSTEM_ERROR("Env observation does not match the BatchEnv spec: env='" << context
                << "' missing:" << missing.str() << " extra:" << extra.str());
        }

        auto input = source.begin();
        for (const auto& [key, dest] : dict_) {
            const auto& value = (input++)->second;
            if (dest.dim() == 0 || batch_index < 0 || batch_index >= dest.size(0))
                ANET_SYSTEM_ERROR("Invalid BatchEnv row=" << batch_index << " env='" << context << "' key=" << key);
            const auto shape = dest.sizes().slice(1);
            if (!value.defined() || value.layout() != torch::kStrided)
                ANET_SYSTEM_ERROR("Env observation does not match the BatchEnv spec: env='" << context
                    << "' key=" << key << " expected shape=" << shape << " dtype=" << dest.scalar_type()
                    << " actual " << (value.defined() ? "sparse" : "undefined"));
            if (value.sizes() != shape || value.scalar_type() != dest.scalar_type())
                ANET_SYSTEM_ERROR("Env observation does not match the BatchEnv spec: env='" << context
                    << "' key=" << key << " expected shape=" << shape << " dtype=" << dest.scalar_type()
                    << " actual shape=" << value.sizes() << " dtype=" << value.scalar_type());
        }

        // 検査した行だけを書き、ほかの worker と書き込み位置を共有しない。
        input = source.begin();
        for (auto& [key, dest] : dict_) {
            const auto& value = (input++)->second;
            if (dest.is_cpu() && value.is_cpu() && dest.is_contiguous() && value.is_contiguous()
                && !value.is_conj() && !value.is_neg()) {
                const auto bytes = value.nbytes();
                if (bytes) std::memmove(static_cast<unsigned char*>(dest.mutable_data_ptr()) + batch_index * bytes,
                    value.const_data_ptr(), bytes);
            } else {
                dest[batch_index].copy_(value);
            }
        }
    }

    // ======================================================
    // デバイス指定
    // ======================================================

    torch::Device ParseDevice(const std::string& spec, const std::string& key)
    {
        if (key.empty()) {
            ANET_SYSTEM_ERROR("ParseDevice requires a non-empty configuration key.");
        }
        const auto value = ToLower(TrimCopy(spec));
        if (value == "cpu") return torch::Device(torch::kCPU);
        if (value == "cuda") return torch::Device(torch::kCUDA);
        if (value == "auto") {
            return torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
        }
        if (value.starts_with("cuda:")) {
            const auto digits = std::string_view(value).substr(5);
            int index = 0;
            const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), index);
            if (!digits.empty() && error == std::errc{} && end == digits.data() + digits.size()
                && index >= 0 && index <= std::numeric_limits<c10::DeviceIndex>::max()) {
                return torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(index));
            }
        }
        ANET_SYSTEM_ERROR("Invalid " << key << "='" << spec
            << "'. Expected auto, cpu, cuda, or cuda:<non-negative integer>.");
        return torch::Device(torch::kCPU); // ANET_SYSTEM_ERROR は必ず例外を送出する。
    }


    // ======================================================
    // テンソルの表示
    // ======================================================

    std::string ToDefString(const torch::Tensor& t)
    {
        std::ostringstream oss;
        oss << "(" << t.device() << " " << t.dtype() << ") " << t.sizes();
        return oss.str();
    }

    std::string ToString(const torch::Tensor& t, int precision)
    {
        std::ostringstream oss;
        if (t.defined()) {
            oss.precision(precision);
            oss << "(" << t.device() << " " << t.dtype() << ") " << t.sizes() << " -> \n";
            printTensorAsNestedBrackets(t, oss); //oss << "\n";
            //printTensorAsRows(t, oss);
        } else {
            oss << "undefined";
        }
        return oss.str();
    }

    void printTensorAsRows(const torch::Tensor& t, std::ostream& os)
    {
        auto sizes = t.sizes();
        int dim = sizes.size();

        std::vector<int64_t> idx(dim, 0);

        std::function<void(int)> rec = [&](int d) {
            if (d == dim) {
                // TensorIndex に変換
                std::vector<at::indexing::TensorIndex> tidx;
                tidx.reserve(dim);
                for (auto v : idx) tidx.push_back(v);

                float v = t.index(tidx).item<float>();

                os << "\n[";
                for (int i = 0; i < dim; i++) {
                    os << idx[i];
                    if (i + 1 < dim) os << ",";
                }
                os << "] = " << v;
                return;
            }

            for (int64_t i = 0; i < sizes[d]; i++) {
                idx[d] = i;
                rec(d + 1);
            }
            };

        rec(0);
    }

    float tensorValueAt(const torch::Tensor& t, const std::vector<int64_t>& idx)
    {
        std::vector<at::indexing::TensorIndex> tidx;
        tidx.reserve(idx.size());
        for (auto v : idx) {
            tidx.push_back(v);  // int64_t → TensorIndex に変換
        }
        return t.index(tidx).item<float>();
    }

    void printTensorAsNestedBrackets(const torch::Tensor& t, std::ostream& os)
    {
        auto sizes = t.sizes();
        int dim = sizes.size();

        if (dim == 0) {
            // スカラー
            os << "[] = " << t.item<float>();
            return;
        }

        std::vector<int64_t> idx(dim, 0);

        std::function<void(int)> rec = [&](int d) {
            // 最後の次元（行として展開する次元）
            if (d == dim - 1) {
                // 行ラベル
                os << "\n[";
                if (dim == 1) {
                    os << ":";   // 1D のときは [:] みたいにしておく
                }
                else {
                    for (int i = 0; i < dim - 1; i++) {
                        os << idx[i];
                        if (i + 1 < dim - 1) os << ",";
                    }
                }
                os << "] ";

                // 最後の次元を横に並べる
                for (int64_t j = 0; j < sizes[dim - 1]; j++) {
                    idx[dim - 1] = j;
                    float v = tensorValueAt(t, idx);
                    os << v;
                    if (j + 1 < sizes[dim - 1]) os << " ";
                }
                os;
                return;
            }

            // 再帰的に前の次元を回す
            for (int64_t i = 0; i < sizes[d]; i++) {
                idx[d] = i;
                rec(d + 1);
                // ブロックごとに空行を入れたいならここで入れる
                // if (dim >= 3 && d == dim - 2 && i + 1 < sizes[d]) os << "\n";
            }
            };

        rec(0);
    }

}


// ======================================================
// TensorDict の必須キー
// ======================================================

torch::Tensor anet::GetOrFail(const anet::TensorDict& dict, const std::string& key, const std::string& msg)
{
    auto opt = dict.Get(key);
    if (!opt.has_value()) {
        ANET_SYSTEM_ERROR("expected key '" << key << "' in TensorDict, but it was not found. " << msg);
        return torch::Tensor(); // 到達不可
    }
    return *opt;
}
