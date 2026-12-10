#ifndef SAMPLING085_H
#define SAMPLING085_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct s85_sampler s85_sampler;
typedef enum { S85_C = 0, S85_D = 1, S85_C_DISTINCT = 2, S85_D_DISTINCT = 3 } s85_mode;
/* Distinct modes require at least n positive-mass actions in the prepared policy. */
enum { S85_INSUFFICIENT_SUPPORT = -2 };
/* Each handle owns its RNG and state. The immutable small-n tables are shared.
   At n >= 21 a standalone C client starts a local Python worker on first preparation.
   Deploy build/ alongside reference/. SAMPLING085_PYTHON selects the Python executable.
   All array lengths for actions and weights are the n passed to s85_create. */
s85_sampler *s85_create(int n, uint64_t seed);
void s85_destroy(s85_sampler *s);
/* Accepts finite nonnegative float32 masses with a positive sum. An invalid
   prepare invalidates the current state. Returns 0 on success, -1 on error. */
int s85_prepare(s85_sampler *s, const float *masses, int count);
/* order[0..count) is a permutation of all original action IDs in descending
   target-value order. Equal target values may be ordered arbitrarily. */
int s85_prepare_ranked(s85_sampler *s, const float *masses, int count, const int32_t *order);
int s85_draw(s85_sampler *s, s85_mode mode, int32_t *actions, double *weights);
/* Fused prepare and draw for a new policy at each step. */
int s85_step(s85_sampler *s, const float *masses, int count, s85_mode mode, int32_t *actions,
             double *weights);
int s85_step_ranked(s85_sampler *s, const float *masses, int count, const int32_t *order,
                    s85_mode mode, int32_t *actions, double *weights);
/* The caller supplies an action of positive mass. Returns a D draw conditional
   on A[0] = first. Returned weights are for the full, unconditional D rule. */
int s85_draw_given_first(s85_sampler *s, int32_t first, int32_t *actions, double *weights);
int s85_draw_given_first_distinct(s85_sampler *s, int32_t first, int32_t *actions, double *weights);
/* Returns the ordered tuple's unconditional probability and conditional weights.
   An impossible valid tuple receives zero probability and all-zero weights. */
int s85_query(s85_sampler *s, s85_mode mode, const int32_t *actions, double *prob, double *weights);
/* Constructive variance-ratio bound for deterministic f monotone in the prepared order.
   In exact arithmetic all four modes satisfy U <= 17/(20*n*n) for every n >= 6. */
double s85_bound(int n, s85_mode mode);
#ifdef __cplusplus
}
#endif
#endif
