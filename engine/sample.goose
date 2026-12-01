// engine/sample.goose -- turning logits into the next token.
//
// Two policies: greedy (argmax) and temperature/top-k sampling. Both take a
// flat logits slice, so they work with `forward_into` without a Tensor. The
// sampler is stateless apart from the caller's rng, which makes a run
// reproducible from its seed.

namespace engine;

import std;
import math;
import config;

// The most likely token; ties resolve to the first index.
fn greedy(logits: const f32[:]) -> i64 {
    if logits.len == 0 { fail("greedy: empty logits"); }
    return tensor::argmax_all_raw(logits);
}

// Temperature and top-k sampling over a softmax of the logits.
//
//   temperature <= 0      -> greedy (temperature 0 is the usual shorthand)
//   top_k <= 0 or >= n    -> no top-k mask
//   otherwise             -> only the top_k logits are eligible
//
// The exponential is taken relative to the maximum logit, so a large value
// cannot overflow. The same rng and the same logits give the same token.
fn sample(logits: const f32[:], temperature: f32, top_k: i64, r: rng&) -> i64 {
    let n = logits.len;
    if n == 0 { fail("sample: empty logits"); }
    if temperature <= 0.0 { return greedy(logits); }

    var maxv: f32 = logits[0];
    for i in 1..n {
        if logits[i] > maxv { maxv = logits[i]; }
    }

    // The cutoff is the top_k-th largest logit. Selection is O(n * top_k) with
    // one byte per position; top_k is small in practice (tens), so this stays
    // linear in the vocabulary.
    var cutoff: f32 = -3.0e38;
    if top_k > 0 && top_k < n {
        var mask: u8[>..] = [];
        mask.resize(n, 0);
        for _ in top_k {
            var best: f32 = -3.0e38;
            var bi:   i64 = -1;
            for i in n {
                if mask[i] == 0 && logits[i] > best {
                    best = logits[i];
                    bi = i;
                }
            }
            if bi < 0 { break; }
            mask[bi] = 1;
            cutoff = best;
        }
    }

    var total: f32 = 0.0;
    for i in n {
        if logits[i] >= cutoff { total += exp((logits[i] - maxv) / temperature); }
    }
    if total <= 0.0 { return greedy(logits); }

    let u = rand_f32(r) * total;
    var acc: f32 = 0.0;
    for i in n {
        if logits[i] >= cutoff {
            acc += exp((logits[i] - maxv) / temperature);
            if u <= acc { return i; }
        }
    }
    return n - 1;
}
