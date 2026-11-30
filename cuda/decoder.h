#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Decoder Decoder;

/* weights is one float32 array, in this order:
 *   taps[9]
 *   for each of the 5 layers: w_ih[2304][7168 for layer 0, else 768], w_hh[2304][768], b_ih[2304], b_hh[2304]
 *   w_out[41][768], b_out[41], h0[768]
 * Every matrix is [outputs][inputs], row after row. */
Decoder* decoder_create(const float* weights, int ahead, int column_major);
void decoder_destroy(Decoder* d);

/* The input layer of one recording day: weight[512 outputs][512 inputs], bias[512]. */
void decoder_set_day(Decoder* d, const float* weight, const float* bias);

void decoder_reset(Decoder* d);

/* One new 20 ms row of 512 features. Returns 1 and fills scores[41] when the row completes a step. */
int decoder_push(Decoder* d, const float* row, float* scores);

/* Queue the work that later steps will need. Returns without waiting for the GPU. */
void decoder_settle(Decoder* d);

void decoder_wait(Decoder* d);

#ifdef __cplusplus
}
#endif
