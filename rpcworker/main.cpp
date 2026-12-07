// xboxai-rpc-worker: minimal headless UWP host for the pinned GGML RPC server (stage 1: CPU device).
// Reuses llama.cpp's ggml-rpc transport and CPU backend unchanged. Config: LocalState\rpcworker.cfg
//   endpoint=192.168.0.141:50052
//   budget_mb=1024        -> GGML_RPC_MEM_BUDGET_MB (experimental budget patch)
//   allow=192.168.0.43    -> GGML_RPC_ALLOW (experimental allowlist patch)
//   threads=6
// Log: LocalState\rpcworker.log. Stop: terminate the app (Device Portal / DevLink); the OS closes the socket.
// ponytail: no in-process stop flag yet; termination is the stop path. Add ggml_backend_rpc_start_server_ex(stop) for suspend handling.
#include <windows.h>
#include <winrt/Windows.ApplicationModel.Core.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Storage.h>
#include <winrt/Windows.System.h>
#include <winrt/Windows.UI.Core.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <thread>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-rpc.h"

using namespace winrt;
using namespace Windows::ApplicationModel::Core;
using namespace Windows::UI::Core;

static std::map<std::string, std::string> read_cfg(const std::wstring & path) {
    std::map<std::string, std::string> kv = {
        {"endpoint", "192.168.0.141:50052"}, {"budget_mb", "1024"}, {"allow", ""}, {"threads", "6"}};
    std::ifstream f(path);
    for (std::string line; std::getline(f, line);) {
        auto eq = line.find('=');
        if (eq == std::string::npos || line[0] == '#') continue;
        auto v = line.substr(eq + 1);
        while (!v.empty() && (v.back() == '\r' || v.back() == ' ')) v.pop_back();
        kv[line.substr(0, eq)] = v;
    }
    return kv;
}

struct View : implements<View, IFrameworkView> {
    void Initialize(CoreApplicationView const &) {}
    void Load(hstring const &) {}
    void Uninitialize() {}
    void SetWindow(CoreWindow const &) {}

    void Run() {
        std::wstring dir = Windows::Storage::ApplicationData::Current().LocalFolder().Path().c_str();
        FILE * f = nullptr;
        _wfreopen_s(&f, (dir + L"\\rpcworker.log").c_str(), L"a", stderr);
        setvbuf(stderr, nullptr, _IONBF, 0);
        auto cfg = read_cfg(dir + L"\\rpcworker.cfg");
        _putenv_s("GGML_RPC_MEM_BUDGET_MB", cfg["budget_mb"].c_str());
        _putenv_s("GGML_RPC_ALLOW", cfg["allow"].c_str());
        fprintf(stderr, "[rpcworker] start endpoint=%s budget_mb=%s allow=%s threads=%s rpc_proto=%d.%d.%d ggml=%s\n",
                cfg["endpoint"].c_str(), cfg["budget_mb"].c_str(), cfg["allow"].c_str(), cfg["threads"].c_str(),
                RPC_PROTO_MAJOR_VERSION, RPC_PROTO_MINOR_VERSION, RPC_PROTO_PATCH_VERSION, ggml_version());
        {
            using Windows::System::MemoryManager;
            fprintf(stderr, "[rpcworker] resources app_memory_limit_mb=%llu app_memory_usage_mb=%llu (1024 = App, 5120 = Game)\n",
                    (unsigned long long)(MemoryManager::AppMemoryUsageLimit() >> 20), (unsigned long long)(MemoryManager::AppMemoryUsage() >> 20));
        }
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            auto d = ggml_backend_dev_get(i);
            fprintf(stderr, "[rpcworker] device %zu: %s (%s)\n", i, ggml_backend_dev_name(d), ggml_backend_dev_description(d));
        }
        if (cfg["allow"].empty()) {
            // Fail closed: never listen without an explicit client allowlist (no cfg file = no server).
            fprintf(stderr, "[rpcworker] no allow= in rpcworker.cfg -> not listening\n");
        } else {
        std::string ep = cfg["endpoint"];
        size_t threads = std::stoul(cfg["threads"]);
        std::thread([ep, threads] {
            ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_rpc_start_server(ep.c_str(), nullptr, threads, 1, &dev);
            fprintf(stderr, "[rpcworker] server loop returned (bind/accept failure)\n");
        }).detach();
        }
        CoreWindow::GetForCurrentThread().Activate();
        CoreWindow::GetForCurrentThread().Dispatcher().ProcessEvents(CoreProcessEventsOption::ProcessUntilQuit);
    }
};

struct Source : implements<Source, IFrameworkViewSource> {
    IFrameworkView CreateView() { return make<View>(); }
};

int __stdcall wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    init_apartment();
    CoreApplication::Run(make<Source>());
    return 0;
}
