#include "decoder.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

const int F = 512;       // features in one 20 ms row
const int H = 768;       // units in one GRU layer
const int G = 3 * H;     // rows of a GRU matrix: r, z, n
const int L = 5;         // GRU layers
const int P = 14;        // rows in a patch
const int HOP = 4;       // new rows between steps
const int TAPS = 9;      // rows averaged by the smoothing
const int PAD = TAPS / 2;
const int WINDOW = P + TAPS - 1;
const int C = 41;        // phoneme classes
const int THREADS = 64;  // per block

// Element (row, col) is at p[row * row_step + col * col_step].
struct Matrix {
    const float* p;
    int row_step;
    int col_step;
};

__device__ inline float dot(Matrix m, int row, int col, const float* x, int n) {
    const float* w = m.p + row * m.row_step + col * m.col_step;
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) sum += w[j * m.col_step] * x[j];
    return sum;
}

// out[i] = base[i] + sum over j of w[i][col + j] * x[j]
__global__ void matvec(Matrix w, int col, const float* x, int n, const float* base, float* out, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) out[i] = base[i] + dot(w, i, col, x, n);
}

__global__ void day_layer(Matrix w, const float* bias, const float* x, float* y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * F) return;
    int c = i % F;
    float v = bias[c] + dot(w, c, 0, x + i - c, F);
    y[i] = v / (1.0f + fabsf(v));
}

// a is the input side, g the memory side, both with their biases already added.
__global__ void gates(const float* a, const float* g, const float* h, float* h_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float r = 1.0f / (1.0f + expf(-(a[i] + g[i])));
    float z = 1.0f / (1.0f + expf(-(a[H + i] + g[H + i])));
    float n = tanhf(a[2 * H + i] + r * g[2 * H + i]);
    h_new[i] = (1.0f - z) * n + z * h[i];
}

struct Decoder {
    bool ahead;
    bool column_major;
    cudaStream_t stream;

    Matrix day_w, w_ih[L], w_hh[L], w_out;
    float *day_b, *b_ih[L], *b_hh[L], *b_out, *h0;
    float taps[TAPS];

    float* x;       // [P][F] smoothed rows
    float* y;       // [P][F] rows after the day layer
    float* sums;    // [HOP][G] layer 1 input side, one running sum per coming step
    float* a;       // [G] input side of layers 2 to 5
    float* g;       // [L][G] memory side
    float* h;       // [L][H] memory
    float* h_new;
    float* scores;  // [C]

    float* staging;      // pinned, [P][F]
    float* scores_host;  // pinned, [C]
    float raw[WINDOW][F];
    long seen;           // raw rows so far, counting the zero rows before the first one
    bool unsettled;
};

static void ok(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    fprintf(stderr, "decoder: %s: %s\n", what, cudaGetErrorString(status));
    abort();
}

static float* device(size_t count) {
    float* p;
    ok(cudaMalloc((void**)&p, count * sizeof(float)), "cudaMalloc");
    return p;
}

static float* pinned(size_t count) {
    float* p;
    ok(cudaMallocHost((void**)&p, count * sizeof(float)), "cudaMallocHost");
    return p;
}

static float* to_device(const float* values, size_t count) {
    float* p = device(count);
    ok(cudaMemcpy(p, values, count * sizeof(float), cudaMemcpyHostToDevice), "upload");
    return p;
}

// Row-major keeps one output's weights together. Column-major keeps together the weights
// that neighbouring threads read at the same moment.
static Matrix place(float* p, const float* m, int rows, int cols, bool column_major) {
    size_t count = (size_t)rows * cols;
    if (!column_major) {
        ok(cudaMemcpy(p, m, count * sizeof(float), cudaMemcpyHostToDevice), "upload");
        return {p, cols, 1};
    }
    std::vector<float> turned(count);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) turned[(size_t)j * rows + i] = m[(size_t)i * cols + j];
    ok(cudaMemcpy(p, turned.data(), count * sizeof(float), cudaMemcpyHostToDevice), "upload");
    return {p, 1, rows};
}

template <typename Kernel, typename... Args>
static void launch(Decoder* d, int threads, Kernel kernel, Args... args) {
    kernel<<<(threads + THREADS - 1) / THREADS, THREADS, 0, d->stream>>>(args...);
    ok(cudaGetLastError(), "launch");
}

// Processed row s is the last row of a patch: s = 13, 17, 21, ...
static bool completes_step(long s) {
    return s >= P - 1 && (s - (P - 1)) % HOP == 0;
}

// Processed row s is the weighted average of raw rows s to s + 8.
static void smooth(const Decoder* d, long s, float* out) {
    std::fill(out, out + F, 0.0f);
    for (int t = 0; t < TAPS; ++t) {
        const float* row = d->raw[(s + t) % WINDOW];
        for (int f = 0; f < F; ++f) out[f] += d->taps[t] * row[f];
    }
}

static void rows_to_gpu(Decoder* d, long first, int count, int slot) {
    float* host = d->staging + slot * F;
    for (int i = 0; i < count; ++i) smooth(d, first + i, host + i * F);
    ok(cudaMemcpyAsync(d->x, host, count * F * sizeof(float), cudaMemcpyHostToDevice, d->stream), "upload rows");
    launch(d, count * F, day_layer, d->day_w, d->day_b, d->x, d->y, count);
}

// Step j reads processed rows 4j to 4j + 13, so row s sits at position k = s - 4j of its patch.
static void add_row(Decoder* d, long s, long j) {
    int k = s - HOP * j;
    float* sum = d->sums + (j % HOP) * G;
    launch(d, G, matvec, d->w_ih[0], k * F, d->y, F, k == 0 ? d->b_ih[0] : sum, sum, G);
}

static void memory_side(Decoder* d) {
    for (int l = 0; l < L; ++l)
        launch(d, G, matvec, d->w_hh[l], 0, d->h + l * H, H, d->b_hh[l], d->g + l * G, G);
}

static void run_layers(Decoder* d, const float* layer1, float* scores) {
    const float* a = layer1;
    for (int l = 0; l < L; ++l) {
        if (l > 0) {
            launch(d, G, matvec, d->w_ih[l], 0, d->h_new + (l - 1) * H, H, d->b_ih[l], d->a, G);
            a = d->a;
        }
        launch(d, H, gates, a, d->g + l * G, d->h + l * H, d->h_new + l * H);
    }
    launch(d, C, matvec, d->w_out, 0, d->h_new + (L - 1) * H, H, d->b_out, d->scores, C);
    ok(cudaMemcpyAsync(d->scores_host, d->scores, C * sizeof(float), cudaMemcpyDeviceToHost, d->stream),
       "download scores");
    ok(cudaStreamSynchronize(d->stream), "step");
    memcpy(scores, d->scores_host, C * sizeof(float));
    std::swap(d->h, d->h_new);
}

Decoder* decoder_create(const float* w, int ahead, int column_major) {
    Decoder* d = new Decoder();
    d->ahead = ahead;
    d->column_major = column_major;
    ok(cudaStreamCreate(&d->stream), "cudaStreamCreate");

    memcpy(d->taps, w, sizeof(d->taps));
    w += TAPS;
    for (int l = 0; l < L; ++l) {
        int inputs = l == 0 ? P * F : H;
        d->w_ih[l] = place(device((size_t)G * inputs), w, G, inputs, column_major);
        w += (size_t)G * inputs;
        d->w_hh[l] = place(device((size_t)G * H), w, G, H, column_major);
        w += (size_t)G * H;
        d->b_ih[l] = to_device(w, G);
        w += G;
        d->b_hh[l] = to_device(w, G);
        w += G;
    }
    d->w_out = place(device(C * H), w, C, H, column_major);
    w += C * H;
    d->b_out = to_device(w, C);
    w += C;
    d->h0 = to_device(w, H);

    d->day_w = {device(F * F), 0, 0};
    d->day_b = device(F);
    d->x = device(P * F);
    d->y = device(P * F);
    d->sums = device(HOP * G);
    d->a = device(G);
    d->g = device(L * G);
    d->h = device(L * H);
    d->h_new = device(L * H);
    d->scores = device(C);
    d->staging = pinned(P * F);
    d->scores_host = pinned(C);

    decoder_reset(d);
    return d;
}

void decoder_destroy(Decoder* d) {
    ok(cudaStreamSynchronize(d->stream), "destroy");
    for (int l = 0; l < L; ++l) {
        cudaFree((void*)d->w_ih[l].p);
        cudaFree((void*)d->w_hh[l].p);
        cudaFree(d->b_ih[l]);
        cudaFree(d->b_hh[l]);
    }
    for (const float* p : {d->w_out.p, d->day_w.p}) cudaFree((void*)p);
    for (float* p : {d->b_out, d->h0, d->day_b, d->x, d->y, d->sums, d->a, d->g, d->h, d->h_new, d->scores})
        cudaFree(p);
    cudaFreeHost(d->staging);
    cudaFreeHost(d->scores_host);
    cudaStreamDestroy(d->stream);
    delete d;
}

void decoder_set_day(Decoder* d, const float* weight, const float* bias) {
    ok(cudaStreamSynchronize(d->stream), "set day");
    d->day_w = place((float*)d->day_w.p, weight, F, F, d->column_major);
    ok(cudaMemcpy(d->day_b, bias, F * sizeof(float), cudaMemcpyHostToDevice), "upload");
}

void decoder_reset(Decoder* d) {
    ok(cudaStreamSynchronize(d->stream), "reset");
    memset(d->raw, 0, sizeof(d->raw));
    d->seen = PAD;
    d->unsettled = false;
    for (int l = 0; l < L; ++l)
        ok(cudaMemcpyAsync(d->h + l * H, d->h0, H * sizeof(float), cudaMemcpyDeviceToDevice, d->stream),
           "reset memory");
    if (d->ahead) memory_side(d);
}

int decoder_push(Decoder* d, const float* row, float* scores) {
    decoder_settle(d);
    memcpy(d->raw[d->seen % WINDOW], row, F * sizeof(float));
    d->seen++;
    d->unsettled = true;

    long s = d->seen - TAPS;
    if (!completes_step(s)) return 0;

    const float* layer1 = d->sums;
    if (d->ahead) {
        long j = (s - (P - 1)) / HOP;
        rows_to_gpu(d, s, 1, s % P);
        add_row(d, s, j);
        layer1 = d->sums + (j % HOP) * G;
    } else {
        rows_to_gpu(d, s - (P - 1), P, 0);
        launch(d, G, matvec, d->w_ih[0], 0, d->y, P * F, d->b_ih[0], d->sums, G);
        memory_side(d);
    }
    run_layers(d, layer1, scores);
    return 1;
}

void decoder_settle(Decoder* d) {
    if (!d->unsettled) return;
    d->unsettled = false;

    long s = d->seen - TAPS;
    if (!d->ahead || s < 0) return;

    bool stepped = completes_step(s);
    if (!stepped) rows_to_gpu(d, s, 1, s % P);
    long first = std::max(0L, (s - (P - 1) + HOP - 1) / HOP);
    for (long j = first; j <= s / HOP; ++j)
        if (!(stepped && s - HOP * j == P - 1)) add_row(d, s, j);
    if (stepped) memory_side(d);
}

void decoder_wait(Decoder* d) {
    ok(cudaStreamSynchronize(d->stream), "wait");
}
