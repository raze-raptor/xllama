// Minimal shim so the D3D12 report/knob code links without pulling in
// path_utils.cpp -> trained_model.cpp (device-training) chain. The worker reads
// optional tuning knob files (rope/bias) from its own LocalState; if absent, the
// D3D12 backend uses its defaults.
#include <winrt/Windows.Storage.h>
#include <string>
#include "xllama/utf8_utils.h"

namespace xllama {
std::string resolve_local_path(const std::string & filename) {
    auto p = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
    std::wstring w = std::wstring(p.c_str()) + L"\\" + utf8_to_wstring(filename);
    return wstring_to_utf8(w);
}
} // namespace xllama
