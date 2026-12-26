// json_util.cpp

#include "anet/json_util.hpp"

#include <cmath>

using namespace anet;

json anet::round_numbers(const json& j, int precision)
{
    if (j.is_number_float()) {
        double val = j.get<double>();
        double scale = std::pow(10.0, precision);
        return std::round(val * scale) / scale;
    } else if (j.is_object()) {
        json res = json::object();
        for (auto& [k, v] : j.items()) res[k] = round_numbers(v, precision);
        return res;
    } else if (j.is_array()) {
        json arr = json::array();
        for (auto& v : j) arr.push_back(round_numbers(v, precision));
        return arr;
    }
    return j;
}
