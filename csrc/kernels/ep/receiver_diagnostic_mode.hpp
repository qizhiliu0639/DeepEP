// 档2模式只影响reference JIT，模式flag属于JIT缓存身份。
// Separate counter-only/timed diagnostic compilation without changing production flags.
#pragma once
#include <stdexcept>
#include <string_view>
namespace deep_ep {
inline const char* receiver_diagnostic_flag(const char* mode) {
    if(!mode || std::string_view(mode)=="counts") return "-DDEEPEP_EP16_RECEIVER_TIMED=0";
    if(std::string_view(mode)=="timed") return "-DDEEPEP_EP16_RECEIVER_TIMED=1";
    throw std::invalid_argument("DEEPEP_EP16_RECEIVER_DIAGNOSTIC must be counts or timed");
}
}
