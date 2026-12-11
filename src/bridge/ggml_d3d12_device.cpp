// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The d3d12 ggml backend: the device, the registry and the public entry points.
// Built only with the llama.cpp backend (it links ggml) and only on Windows;
// elsewhere, and in the ORT-only UWP variant, this file compiles to nothing.
#ifdef XLLAMA_USE_LLAMA

    #if defined(_WIN32)

        #include "ggml_d3d12_gpu.h"
        #include "ggml_d3d12_internal.h"
        #include "xllama/d3d12_quant_cache.h"

        #include <cstdio>
        #include <cstring>
        #include <mutex>
        #include <vector>

        #include <dxgi1_4.h>

namespace xllama {

namespace {

// --- Device ---

const char* dev_name(ggml_backend_dev_t) {
    return "D3D12";
}
const char* dev_description(ggml_backend_dev_t) {
    return "xllama D3D12 compute (Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS matmul, Q6_K get_rows, F32 "
           "bias add and ROPE)";
}
void dev_memory(ggml_backend_dev_t, size_t* free, size_t* total) {
    *free = *total = 0;
    Gpu& g = gpu();
    std::uint64_t budget = 0, usage = 0;
    if (!g.init.ok || !d3d12c::query_local_video_memory(d3d12c::adapter_by_luid(g.init.luid).Get(),
                                                        &budget, &usage))
        return;
    *total = static_cast<size_t>(budget);
    *free = budget > usage ? static_cast<size_t>(budget - usage) : 0;
}
// An integrated GPU using host memory: init_gpu refuses an adapter that is not
// cache-coherent UMA, so every D3D12 buffer lives in the process's system
// memory and counts against the app's limit (the session admission relies on
// this, memory_admission.h). xllama always passes the device explicitly
// (apply_gguf_gpu_layers), so llama.cpp's GPU-before-iGPU device pick never runs.
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}
void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name = dev_name(dev);
    props->description = dev_description(dev);
    props->type = dev_type(dev);
    props->device_id = nullptr;
    dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {/* async */ false, /* host_buffer */ false, /* buffer_from_host_ptr */ false,
                   /* events */ false, /* mmap_support */ false};
}

} // namespace

namespace d3d12_detail {

ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char*) {
    Gpu& g = gpu();
    if (!g.init.ok || g.lifetime.disabled)
        return nullptr;
    return new ggml_backend{backend_guid(), kBackendIface, dev, nullptr};
}

} // namespace d3d12_detail

namespace {

ggml_backend_buffer_type_t dev_buffer_type(ggml_backend_dev_t) {
    return &kHostBuft;
}

// #753 segment ops. Every tensor is F32 with rows of ne0 floats at one
// stride (dims 1..3 flatten into rows), in a host buffer or none yet; B of
// ADD/MUL may also be a D3D12_Weights tensor, one row or A's shape.
bool uniform_rows(const ggml_tensor* t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0 &&
           (t->ne[2] == 1 || t->nb[2] == t->nb[1] * static_cast<std::size_t>(t->ne[1])) &&
           (t->ne[3] == 1 || t->nb[3] == t->nb[2] * static_cast<std::size_t>(t->ne[2])) &&
           (ggml_nrows(t) <= 1 || t->nb[1] >= static_cast<std::size_t>(t->ne[0]) * sizeof(float));
}
bool host_or_none(const ggml_tensor* t, bool weights_ok) {
    const ggml_tensor* o = d3d12_tensor_owner(t);
    if (!o->buffer)
        return true;
    if (weights_ok && o->buffer->buft == &kWeightsBuft)
        return true;
    return ggml_backend_buffer_is_host(o->buffer);
}
bool segment_supported(const ggml_tensor* op) {
    if (!gpu().options.segment || !uniform_rows(op) || !host_or_none(op, false) || op->ne[0] <= 0 ||
        ggml_nrows(op) > kD3d12MaxGroups ||
        op->ne[0] > std::int64_t(kD3d12MaxGroups) * kD3d12AddThreads)
        return false;
    const ggml_tensor* a = op->src[0];
    const ggml_tensor* b = op->src[1];
    switch (op->op) {
    case GGML_OP_RMS_NORM:
        return ggml_are_same_shape(a, op) && uniform_rows(a) && host_or_none(a, false);
    case GGML_OP_ADD:
    case GGML_OP_MUL:
        if (b && op->op == GGML_OP_MUL && b->ne[0] == 1 && a->ne[0] > 1)   // column broadcast (attention gates)
            return ggml_are_same_shape(a, op) && uniform_rows(a) && host_or_none(a, false) &&
                   uniform_rows(b) && host_or_none(b, true) && b->ne[1] == a->ne[1] &&
                   b->ne[2] == a->ne[2] && b->ne[3] == a->ne[3];
        return b && ggml_are_same_shape(a, op) && uniform_rows(a) && host_or_none(a, false) &&
               uniform_rows(b) && host_or_none(b, true) && b->ne[0] == a->ne[0] &&
               (ggml_nrows(b) == 1 || ggml_are_same_shape(a, b));
    case GGML_OP_UNARY:
        return ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID && ggml_are_same_shape(a, op) &&
               uniform_rows(a) && host_or_none(a, false);
    case GGML_OP_GLU:
        if ((ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU && ggml_get_glu_op(op) != GGML_GLU_OP_GEGLU) || !uniform_rows(a) || !host_or_none(a, false))
            return false;
        if (b)
            return ggml_are_same_shape(a, op) && ggml_are_same_shape(b, op) && uniform_rows(b) &&
                   host_or_none(b, false);
        return a->ne[0] == 2 * op->ne[0] && ggml_nrows(a) == ggml_nrows(op);
    default:
        return false;
    }
}

// FLASH_ATTN_EXT for one query token: F16 K/V already in a D3D12 host buffer
// (read in place), F16 mask, no ALiBi, softcap or sinks.
bool flash_attn_supported(const ggml_tensor* op) {
    if (!gpu().options.segment || !gpu().pipelines.pso_flash_attn)
        return false;
    const ggml_tensor *q = op->src[0], *k = op->src[1], *v = op->src[2], *m = op->src[3];
    if (!q || !k || !v || !m || op->src[4] || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 ||
        v->type != GGML_TYPE_F16 || m->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F32)
        return false;
    float max_bias, softcap;
    std::memcpy(&max_bias, op->op_params + 1, sizeof(float));
    std::memcpy(&softcap, op->op_params + 2, sizeof(float));
    const std::int64_t D = q->ne[0];
    const bool pow2 = D >= 32 && D <= 256 && (D & (D - 1)) == 0;
    const auto ours = [](const ggml_tensor* t) {
        const ggml_tensor* o = d3d12_tensor_owner(t);
        return o->buffer && o->buffer->buft == &kHostBuft;
    };
    const auto al4 = [](std::size_t x) { return x % 4 == 0; };
    return max_bias == 0.0f && softcap == 0.0f && pow2 && k->ne[0] == D && v->ne[0] == D &&
           q->ne[1] >= 1 && q->ne[1] <= 32 && m->ne[1] >= q->ne[1] && m->nb[1] % 2 == 0 && q->nb[1] % 4 == 0 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 && k->ne[1] == v->ne[1] &&
           k->ne[1] > 0 && k->ne[1] <= 32768 && k->ne[2] == v->ne[2] && k->ne[2] > 0 &&
           q->ne[2] % k->ne[2] == 0 && q->ne[2] * q->ne[1] <= kD3d12MaxGroups && q->nb[0] == sizeof(float) &&
           k->nb[0] == 2 && v->nb[0] == 2 && al4(k->nb[1]) && al4(k->nb[2]) && al4(v->nb[1]) &&
           al4(v->nb[2]) && m->ne[0] >= k->ne[1] && m->nb[0] == 2 && ours(k) && ours(v) &&
           al4(static_cast<std::size_t>(static_cast<const char*>(k->data) - static_cast<const char*>(d3d12_tensor_owner(k)->data))) &&
           al4(static_cast<std::size_t>(static_cast<const char*>(v->data) - static_cast<const char*>(d3d12_tensor_owner(v)->data))) &&
           op->ne[0] == D && op->ne[1] == q->ne[2] && op->ne[2] == q->ne[1] && op->ne[3] == 1 && op->nb[0] == sizeof(float) && op->nb[1] % 4 == 0 && op->nb[2] % 4 == 0 &&
           host_or_none(op, false) && host_or_none(q, false) && host_or_none(m, false);
}

// SET_ROWS F32 rows into an F16 destination that already lives in our host
// buffer (the KV cache), written in place; I32 or I64 row ids.
bool set_rows_supported(const ggml_tensor* op) {
    if (!gpu().options.segment || !gpu().pipelines.pso_set_rows)
        return false;
    const ggml_tensor *x = op->src[0], *ids = op->src[1];
    const ggml_tensor* o = d3d12_tensor_owner(op);
    return x && ids && x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16 &&
           (ids->type == GGML_TYPE_I32 || ids->type == GGML_TYPE_I64) && ggml_is_contiguous(ids) &&
           ids->ne[0] == x->ne[1] && ggml_nelements(ids) == x->ne[1] && uniform_rows(x) &&
           x->ne[2] == 1 && x->ne[3] == 1 && host_or_none(x, false) && op->ne[0] == x->ne[0] &&
           op->ne[0] % 2 == 0 && op->ne[2] == 1 && op->ne[3] == 1 && op->nb[0] == 2 && op->nb[1] % 4 == 0 &&
           (static_cast<const char*>(op->data) - static_cast<const char*>(o->data)) % 4 == 0 &&
           o->buffer && o->buffer->buft == &kHostBuft && x->ne[1] <= kD3d12MaxGroups &&
           op->ne[0] / 2 <= std::int64_t(kD3d12MaxGroups) * kD3d12AddThreads;
}

bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    switch (op->op) {
    case GGML_OP_NONE:
    case GGML_OP_RESHAPE:
    case GGML_OP_VIEW:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
        return true;
    case GGML_OP_MUL_MAT: {
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* x = op->src[1];
        D3d12MatmulDesc d;
        d.src0_type = w->type;
        d.ne00 = w->ne[0];
        d.ne01 = w->ne[1];
        d.ne02 = w->ne[2];
        d.ne03 = w->ne[3];
        d.ne10 = x->ne[0];
        d.ne11 = x->ne[1];
        d.ne12 = x->ne[2];
        d.ne13 = x->ne[3];
        d.src1_type = x->type;
        d.dst_type = op->type;
        d.src0_contiguous = ggml_is_contiguous(w);
        d.src1_contiguous = ggml_is_contiguous(x);
        d.src0_in_weight_buffer = w->buffer && w->buffer->buft == &kWeightsBuft;
        const bool ok = d3d12_mm_supported(d, gpu().pipelines.optional_mmv);
        // A refused matmul whose weight already sits in D3D12_Weights means a
        // placement the backend then cannot run — log the first few (D2b #309).
        static int logged = 0;
        if (!ok && w->buffer && w->buffer->buft == &kWeightsBuft && logged < 8) {
            ++logged;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] d3d12: MUL_MAT refused: %s %lldx%lld x [%lld,%lld,%lld,%lld] "
                          "src1=%s dst=%s\n",
                          ggml_type_name(w->type), static_cast<long long>(w->ne[0]),
                          static_cast<long long>(w->ne[1]), static_cast<long long>(x->ne[0]),
                          static_cast<long long>(x->ne[1]), static_cast<long long>(x->ne[2]),
                          static_cast<long long>(x->ne[3]), ggml_type_name(x->type),
                          ggml_type_name(op->type));
            log_output(msg);
        }
        return ok;
    }
    case GGML_OP_GET_ROWS: {
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* ids = op->src[1];
        D3d12GetRowsDesc d;
        d.src0_type = w->type;
        d.ne00 = w->ne[0];
        d.ne01 = w->ne[1];
        d.ne02 = w->ne[2];
        d.ne03 = w->ne[3];
        d.src1_type = ids->type;
        d.ne10 = ids->ne[0];
        d.ne11 = ids->ne[1];
        d.ne12 = ids->ne[2];
        d.dst_type = op->type;
        d.src0_contiguous = ggml_is_contiguous(w);
        d.src1_contiguous = ggml_is_contiguous(ids);
        d.src0_in_weight_buffer = w->buffer && w->buffer->buft == &kWeightsBuft;
        return d3d12_get_rows_supported(d);
    }
    case GGML_OP_ROPE: {
        if (!gpu().options.rope)
            return false;
        const ggml_tensor* a = op->src[0];
        const ggml_tensor* pos = op->src[1];
        D3d12RopeDesc d;
        d.src0_type = a->type;
        d.ne0 = a->ne[0];
        d.ne1 = a->ne[1];
        d.ne2 = a->ne[2];
        d.ne3 = a->ne[3];
        d.dst_type = op->type;
        d.same_shape = ggml_are_same_shape(a, op);
        d.src0_contiguous = ggml_is_contiguous(a);
        d.dst_contiguous = ggml_is_contiguous(op);
        d.src0_in_weight_buffer = a->buffer && a->buffer->buft == &kWeightsBuft;
        d.src0_in_non_host_buffer = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
        d.pos_in_non_host_buffer = pos->buffer && !ggml_backend_buffer_is_host(pos->buffer);
        d.pos_type = pos->type;
        d.ne_pos = pos->ne[0] * pos->ne[1] * pos->ne[2] * pos->ne[3];
        d.has_freq_factors = op->src[2] != nullptr;
        d.n_dims = op->op_params[1];
        d.mode = op->op_params[2];
        d.n_offs = op->op_params[15];
        std::memcpy(&d.ext_factor, op->op_params + 7, sizeof(float));
        return d3d12_rope_supported(d);
    }
    case GGML_OP_ADD:
        if (gpu().options.bias_add && d3d12_add_supported(op, &kWeightsBuft, &kHostBuft))
            return true;
        return segment_supported(op);
    case GGML_OP_RMS_NORM:
    case GGML_OP_MUL:
    case GGML_OP_GLU:
    case GGML_OP_UNARY:
        return segment_supported(op);
    case GGML_OP_FLASH_ATTN_EXT:
        return flash_attn_supported(op);
    case GGML_OP_SET_ROWS:
        return set_rows_supported(op);
    default:
        return false;
    }
}
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return is_ours(buft);
}

const ggml_backend_device_i kDeviceIface = {
    /* .get_name             = */ dev_name,
    /* .get_description      = */ dev_description,
    /* .get_memory           = */ dev_memory,
    /* .get_type             = */ dev_type,
    /* .get_props            = */ dev_props,
    /* .init_backend         = */ dev_init_backend,
    /* .get_buffer_type      = */ dev_buffer_type,
    // The default buft doubles as the host buft: llama.cpp then allocates the
    // CPU backend's compute buffer in D3D12_Host, which supports_buft accepts,
    // so the scheduler stops copying every matmul input into a second buffer.
    /* .get_host_buffer_type = */ dev_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ dev_supports_op,
    /* .supports_buft        = */ dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// --- Registry ---

ggml_backend_dev_t device_ptr();

const char* reg_name(ggml_backend_reg_t) {
    return "D3D12";
}
size_t reg_device_count(ggml_backend_reg_t) {
    return 1;
}
ggml_backend_dev_t reg_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return device_ptr();
}

// Weights live in the extra buft; llama.cpp lists it after the default one.
ggml_backend_buffer_type_t* dev_extra_bufts(ggml_backend_dev_t) {
    static ggml_backend_buffer_type_t list[] = {&kWeightsBuft, nullptr};
    return list;
}

void* reg_proc_address(ggml_backend_reg_t, const char* name) {
    if (std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0)
        return reinterpret_cast<void*>(dev_extra_bufts);
    return nullptr;
}

const ggml_backend_reg_i kRegIface = {
    /* .get_name         = */ reg_name,
    /* .get_device_count = */ reg_device_count,
    /* .get_device       = */ reg_device,
    /* .get_proc_address = */ reg_proc_address,
};

ggml_backend_reg kReg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ kRegIface,
    /* .context     = */ nullptr,
};

} // namespace

namespace d3d12_detail {

ggml_backend_device kDevice = {
    /* .iface   = */ kDeviceIface,
    /* .reg     = */ &kReg,
    /* .context = */ nullptr,
};

} // namespace d3d12_detail

namespace {

ggml_backend_dev_t device_ptr() {
    return &kDevice;
}

} // namespace

bool ggml_d3d12_disabled() {
    const Gpu* g = ready_gpu.load(std::memory_order_acquire);
    return g && g->lifetime.disabled;
}

D3d12BackendSnapshot ggml_d3d12_snapshot() {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.stats.mu);
    D3d12BackendSnapshot s;
    s.disabled = g.lifetime.disabled;
    s.pending = g.lifetime.submission.pending();
    s.accepted = g.lifetime.submission.accepted();
    s.unresolved = g.lifetime.submission.unresolved();
    s.bias_add = g.options.bias_add;
    s.segment = g.options.segment;
    s.dispatch_timing = g.options.dispatch_timing;
    s.target = g.lifetime.submission.target();
    s.completed = g.init.ok ? g.native().completed() : 0;
    s.submissions = g.stats.phase.submissions;
    s.pinned = g.lifetime.bound_resources.size();
    for (const auto& entry : g.lifetime.bound_resources)
        s.pinned_bytes += entry.resource->GetDesc().Width;
    return s;
}

std::vector<ComPtr<ID3D12Resource>> ggml_d3d12_pinned() {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.stats.mu);
    std::vector<ComPtr<ID3D12Resource>> pinned;
    for (const auto& entry : g.lifetime.bound_resources)
        pinned.push_back(entry.resource);
    return pinned;
}

ID3D12Resource* ggml_d3d12_buffer_resource(ggml_backend_buffer_t buffer) {
    return static_cast<BufCtx*>(buffer->context)->res.Get();
}

void poll_ggml_submission_retirement() {
    Transfer::poll_submission_retirement();
}

bool ggml_d3d12_register() {
    static std::once_flag once;
    static bool registered = false;
    std::call_once(once, [] {
        Gpu& g = gpu();
        if (!g.init.ok) {
            log_output(("[xllama] d3d12: backend unavailable: " + g.init.error + "\n").c_str());
            return;
        }
        kHostBuft.device = &kDevice;
        kWeightsBuft.device = &kDevice;
        ggml_backend_register(&kReg);
        registered = true;
    });
    if (registered && gpu().lifetime.disabled) {
        poll_ggml_submission_retirement();
        return false;
    }
    return registered;
}

ggml_backend_buffer_type_t ggml_d3d12_weights_buft() {
    return ggml_d3d12_register() ? &kWeightsBuft : nullptr;
}

} // namespace xllama

    #endif // _WIN32

#endif // XLLAMA_USE_LLAMA
