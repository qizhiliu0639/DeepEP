// Diagnostic-only, Session-owned one-shot launch permission. No device resources.
#pragma once
#include <optional>
#include <stdexcept>
namespace deepep {
class PrereadyState {
public:
    bool has() const { return mode_.has_value(); }
    void arm(bool prefill) {
        if(has()) throw std::runtime_error("Previous preready fixture was not dispatched");
        mode_=prefill;
    }
    bool consume() {
        if(!has()) throw std::runtime_error("Preready diagnostic needs a fresh fixture before every dispatch");
        const bool result=*mode_;
        reset();
        return result;
    }
    void reset() { mode_.reset(); }
private:
    std::optional<bool> mode_;
};
}
