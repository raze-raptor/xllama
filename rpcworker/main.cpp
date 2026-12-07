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
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-rpc.h"
#include "worker_gpu.h"

using namespace winrt;
using namespace Windows::ApplicationModel::Core;
using namespace Windows::UI::Core;

static std::map<std::string, std::string> read_cfg(const std::wstring & path) {
    std::map<std::string, std::string> kv = {
        {"endpoint", "192.168.0.141:50052"}, {"budget_mb", "1024"}, {"allow", ""}, {"threads", "6"}, {"probe_mb", "0"}, {"device", "cpu"}};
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

// Opt-in RAM probe (cfg: probe_mb=<upper bound MiB>). Commits + touches memory in 64 MiB steps,
// logging the OS-reported limit, usage, and cumulative written bytes. Stops at the first
// memory-pressure warning (AppMemoryUsageLevel High+), the first allocation failure, or the
// upper bound, then releases everything. A limit in the log is not usable RAM; this writes to prove it.
static void run_probe(size_t upper_mb) {
    using Windows::System::AppMemoryUsageLevel;
    using Windows::System::MemoryManager;
    const size_t STEP = 64ull << 20, PAGE = 4096;
    std::vector<void *> blocks;
    size_t written = 0;
    const char * stop = "upper_bound";
    fprintf(stderr, "[probe] start upper_mb=%zu limit_mb=%llu usage_mb=%llu\n", upper_mb,
            (unsigned long long)(MemoryManager::AppMemoryUsageLimit() >> 20),
            (unsigned long long)(MemoryManager::AppMemoryUsage() >> 20));
    while ((written >> 20) < upper_mb) {
        void * p = VirtualAlloc(nullptr, STEP, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) { stop = "alloc_fail"; fprintf(stderr, "[probe] alloc_fail written_mb=%zu err=%lu\n", written >> 20, GetLastError()); break; }
        for (size_t off = 0; off < STEP; off += PAGE) ((volatile char *)p)[off] = 1;
        blocks.push_back(p);
        written += STEP;
        int lvl = (int)MemoryManager::AppMemoryUsageLevel();
        fprintf(stderr, "[probe] written_mb=%zu usage_mb=%llu level=%d\n", written >> 20,
                (unsigned long long)(MemoryManager::AppMemoryUsage() >> 20), lvl);
        if (lvl >= (int)AppMemoryUsageLevel::High) { stop = "pressure_warning"; break; }
    }
    fprintf(stderr, "[probe] PEAK written_mb=%zu stop=%s limit_mb=%llu usage_mb=%llu\n", written >> 20, stop,
            (unsigned long long)(MemoryManager::AppMemoryUsageLimit() >> 20),
            (unsigned long long)(MemoryManager::AppMemoryUsage() >> 20));
    for (void * p : blocks) VirtualFree(p, 0, MEM_RELEASE);
    fprintf(stderr, "[probe] released blocks=%zu, idle\n", blocks.size());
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
        size_t probe_mb = cfg["probe_mb"].empty() ? 0 : std::stoul(cfg["probe_mb"]);
        if (probe_mb > 0) {
            // Opt-in probe mode: measure usable RAM, keep the worker idle (no RPC server started).
            run_probe(probe_mb);
        } else if (cfg["allow"].empty()) {
            // Fail closed: never listen without an explicit client allowlist (no cfg file = no server).
            fprintf(stderr, "[rpcworker] no allow= in rpcworker.cfg -> not listening\n");
        } else {
        std::string ep = cfg["endpoint"];
        size_t threads = std::stoul(cfg["threads"]);
        std::string device = cfg["device"];
        std::thread([ep, threads, device] {
            ggml_backend_dev_t dev = nullptr;
            if (device == "d3d12") {
                std::string err;
                dev = worker_gpu_device_init((int)threads, err);
                if (!dev) {
                    fprintf(stderr, "[rpcworker] device=d3d12 init failed: %s -> not listening\n", err.c_str());
                    return;
                }
                fprintf(stderr, "[rpcworker] device=d3d12: GPU+CPU worker device ready\n");
            } else {
                dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            }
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
