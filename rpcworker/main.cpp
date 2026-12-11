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
void run_native_bench(const std::wstring & dir, const std::string & gguf, int ngl, int n_ctx, int n_predict, int reps, int threads);

using namespace winrt;
using namespace Windows::ApplicationModel::Core;
using namespace Windows::UI::Core;

static std::map<std::string, std::string> read_cfg(const std::wstring & path) {
    std::map<std::string, std::string> kv = {
        {"endpoint", "192.168.0.141:50052"}, {"budget_mb", "1024"}, {"allow", ""}, {"threads", "6"}, {"probe_mb", "0"}, {"device", "cpu"}, {"d3d12_probe", "0"}, {"gpu_weights_mb", "3300"}, {"cpu_threadpool", "1"}, {"graph_cache_max", ""}, {"segment", "0"}, {"moe", "0"}, {"moe_check", "0"}, {"moe_trace", "0"}, {"opprof", "0"}, {"kv_gpu_max_mb", "0"},
        {"native_bench", ""}, {"native_ngl", "99"}, {"native_ctx", "4096"}, {"native_npredict", "128"}, {"native_reps", "3"}};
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

// Log an unhandled exception (code, faulting module offset, AV target) before the process dies.
static LONG WINAPI log_crash(EXCEPTION_POINTERS * ep) {
    const EXCEPTION_RECORD * r = ep->ExceptionRecord;
    HMODULE mod = nullptr;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCSTR) r->ExceptionAddress, &mod);
    char name[MAX_PATH] = "?";
    if (mod) GetModuleFileNameA(mod, name, MAX_PATH);
    fprintf(stderr, "[rpcworker] CRASH code=0x%08lx at %s+0x%llx", r->ExceptionCode, name,
            (unsigned long long) ((char *) r->ExceptionAddress - (char *) mod));
    if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2)
        fprintf(stderr, " av_%s=0x%llx", r->ExceptionInformation[0] == 0 ? "read" : r->ExceptionInformation[0] == 1 ? "write" : "exec",
                (unsigned long long) r->ExceptionInformation[1]);
    fprintf(stderr, "\n");
    return EXCEPTION_CONTINUE_SEARCH;
}

// Opt-in D3D12 allocation probe (cfg: d3d12_probe=1 with device=d3d12). Measures the
// limits that decide whether weights can live on the GPU: largest single D3D12_Host
// resource, cumulative D3D12_Host / D3D12_Weights capacity, whether D3D12 memory
// counts in AppMemoryUsage, and plain RAM left while D3D12 memory is held.
static unsigned long long app_mb() { return Windows::System::MemoryManager::AppMemoryUsage() >> 20; }
static size_t probe_fill(ggml_backend_buffer_type_t bt, const char * name, size_t step_mb, size_t cap_mb,
                         std::vector<ggml_backend_buffer_t> & keep) {
    size_t tot = 0;
    while (tot + step_mb <= cap_mb) {
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(bt, step_mb << 20);
        if (!b) break;
        keep.push_back(b); tot += step_mb;
    }
    fprintf(stderr, "[d3d12probe] cumulative %s (%zu MiB chunks, cap %zu) -> %zu MiB app_mb=%llu\n",
            name, step_mb, cap_mb, tot, app_mb());
    return tot;
}
static void probe_free(std::vector<ggml_backend_buffer_t> & v) { for (auto b : v) ggml_backend_buffer_free(b); v.clear(); }
static void run_d3d12_probe() {
    ggml_backend_buffer_type_t hb = worker_gpu_host_buft(), wb = worker_gpu_weights_buft();
    fprintf(stderr, "[d3d12probe] start app_mb=%llu limit_mb=%llu\n", app_mb(),
            (unsigned long long)(Windows::System::MemoryManager::AppMemoryUsageLimit() >> 20));
    std::vector<ggml_backend_buffer_t> a, b;
    probe_fill(hb, "host", 256, 8192, a);    probe_free(a);
    probe_fill(wb, "weights", 256, 8192, a); probe_free(a);
    probe_fill(wb, "weights", 256, 2048, a);                         // hold 2 GiB of weights...
    probe_fill(hb, "host while holding 2GiB weights", 256, 8192, b); probe_free(b);
    std::vector<void *> ram; size_t rmb = 0;                         // ...and plain RAM on top
    while (rmb < 6144) {
        void * p = VirtualAlloc(nullptr, 64ull << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) break;
        for (size_t off = 0; off < (64ull << 20); off += 4096) ((volatile char *)p)[off] = 1;
        ram.push_back(p); rmb += 64;
        if ((int)Windows::System::MemoryManager::AppMemoryUsageLevel() >= (int)Windows::System::AppMemoryUsageLevel::High) break;
    }
    fprintf(stderr, "[d3d12probe] plain RAM while holding 2GiB weights -> %zu MiB app_mb=%llu level=%d\n", rmb, app_mb(),
            (int)Windows::System::MemoryManager::AppMemoryUsageLevel());
    for (void * p : ram) VirtualFree(p, 0, MEM_RELEASE);
    probe_free(a);
    for (size_t mb : {3840, 3904, 3968, 4031, 4096}) {   // largest single host resource (last: >= 4 GiB removes the device)
        ggml_backend_buffer_t s = ggml_backend_buft_alloc_buffer(hb, mb << 20);
        fprintf(stderr, "[d3d12probe] single host %zu MiB -> %s app_mb=%llu\n", mb, s ? "ok" : "FAIL", app_mb());
        if (s) ggml_backend_buffer_free(s); else break;
    }
    fprintf(stderr, "[d3d12probe] done app_mb=%llu\n", app_mb());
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
        SetUnhandledExceptionFilter(log_crash);
        auto cfg = read_cfg(dir + L"\\rpcworker.cfg");
        _putenv_s("GGML_RPC_MEM_BUDGET_MB", cfg["budget_mb"].c_str());
        _putenv_s("GGML_RPC_ALLOW", cfg["allow"].c_str());
        _putenv_s("XBOX0_CPU_THREADPOOL", cfg["cpu_threadpool"].c_str());
        _putenv_s("XBOX0_SEGMENT", cfg["segment"].c_str());
        _putenv_s("XBOX0_MOE", cfg["moe"].c_str());
        if (cfg["moe_check"] == "1") _putenv_s("XBOX0_MOE_CHECK", "1");
        if (cfg["moe_trace"] == "1") _putenv_s("XBOX0_MOE_TRACE", "1");
        _putenv_s("XBOX0_OPPROF", cfg["opprof"].c_str());
        _putenv_s("XBOX0_KV_GPU_MAX_MB", cfg["kv_gpu_max_mb"].c_str());
    // Must match the client's GGML_RPC_GRAPH_CACHE_MAX (both ends clear at the same count).
    if (!cfg["graph_cache_max"].empty()) _putenv_s("GGML_RPC_GRAPH_CACHE_MAX", cfg["graph_cache_max"].c_str());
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
        } else if (!cfg["native_bench"].empty()) {
            // Native bench mode: llama.cpp on the console with the D3D12 backend; no RPC server.
            std::string g = cfg["native_bench"]; int ngl = std::stoi(cfg["native_ngl"]), nctx = std::stoi(cfg["native_ctx"]),
                np = std::stoi(cfg["native_npredict"]), reps = std::stoi(cfg["native_reps"]), th = std::stoi(cfg["threads"]);
            std::thread([dir, g, ngl, nctx, np, reps, th] { run_native_bench(dir, g, ngl, nctx, np, reps, th); }).detach();
        } else if (cfg["allow"].empty()) {
            // Fail closed: never listen without an explicit client allowlist (no cfg file = no server).
            fprintf(stderr, "[rpcworker] no allow= in rpcworker.cfg -> not listening\n");
        } else {
        std::string ep = cfg["endpoint"];
        size_t threads = std::stoul(cfg["threads"]);
        std::string device = cfg["device"];
        bool cfg_probe = cfg["d3d12_probe"] == "1";
        size_t gpu_mb = std::stoul(cfg["gpu_weights_mb"]);
        std::thread([ep, threads, device, cfg_probe, gpu_mb] {
            ggml_backend_dev_t dev = nullptr;
            if (device == "d3d12") {
                std::string err;
                dev = worker_gpu_device_init((int)threads, gpu_mb, err);
                if (!dev) {
                    fprintf(stderr, "[rpcworker] device=d3d12 init failed: %s -> not listening\n", err.c_str());
                    return;
                }
                fprintf(stderr, "[rpcworker] device=d3d12: GPU+CPU worker device ready\n");
                if (cfg_probe) { run_d3d12_probe(); return; }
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
