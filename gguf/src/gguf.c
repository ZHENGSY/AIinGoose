/* gguf.c -- the native part of the gguf package.
 *
 * The Goose layer of this package does the transformer arithmetic. This file
 * is the seam to the file system and to the quantised checkpoint:
 *
 *   - read and parse a GGUF file (header, metadata, tensor table);
 *   - keep the weights in their quantised blocks, expanding a row only inside
 *     the dot kernel (scalar, or NEON dot-product on Apple silicon);
 *   - tokenise and detokenise with the model's own BPE vocabulary.
 *
 * Nothing here knows the transformer's shape beyond the size of a matvec: the
 * Goose side names a tensor, and asks for a row of logits at a time.
 * Errors return -1 and leave a message in `g_err`.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "gguf-metal.h"

#if defined(__ARM_FEATURE_DOTPROD)
/* Q5_0 stores the fifth bit of 32 values in four bytes. Expanding a byte into
 * eight 0x10/0x00 lanes is a table lookup, which is cheaper than shifting each
 * bit out in a loop. Filled once per load. */
static uint8_t g_qh_tab[256][8];
static int     g_qh_ready;

static void init_qh_tab(void) {
    if (g_qh_ready) { return; }
    for (int k = 0; k < 256; k++) {
        for (int i = 0; i < 8; i++) {
            g_qh_tab[k][i] = (uint8_t)(((k >> i) & 1) ? 0x10 : 0);
        }
    }
    g_qh_ready = 1;
}
#endif

/* The hot loops are independent per output row, so split them over the cores.
 * On Apple, dispatch_apply hands the rows to the global concurrent queue; on
 * anything else the same loop runs in order. Small loops stay serial: the
 * dispatch is only worth it above AIG_PAR_MIN elements. */
#if defined(__APPLE__)
/* A concurrent queue with an explicit user-initiated QoS. DISPATCH_APPLY_AUTO
 * inherits the caller's context and measured 2.5x slower for these bursts. */
static dispatch_queue_t g_par_queue;
static void ensure_queue(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INITIATED, 0);
        g_par_queue = dispatch_queue_create("aig.goose.gguf", attr);
    });
}
#define AIG_PAR_MIN 64
/* Work below this many multiply-adds is not worth a dispatch: the wake-up
 * costs more than the rows save. Small projections and short-context
 * attention stay on the calling thread. */
#define AIG_PAR_MIN_WORK (1LL << 20)
#define AIG_PARALLEL(count, work, idx, ...)                                   \
    do {                                                                      \
        int64_t _n = (count);                                                 \
        if (_n >= AIG_PAR_MIN && (work) >= AIG_PAR_MIN_WORK) {                \
            ensure_queue();                                                   \
            int64_t _chunks = (_n + 63) / 64;                                 \
            if (_chunks > 64) { _chunks = 64; }                               \
            dispatch_apply((size_t)_chunks, g_par_queue,                      \
                ^(size_t _c) {                                                \
                    int64_t _lo = (int64_t)_c * _n / _chunks;                 \
                    int64_t _hi = (int64_t)(_c + 1) * _n / _chunks;           \
                    for (int64_t idx = _lo; idx < _hi; idx++) { __VA_ARGS__ } \
                });                                                           \
        } else {                                                              \
            for (int64_t idx = 0; idx < _n; idx++) { __VA_ARGS__ }            \
        }                                                                     \
    } while (0)
#else
#define AIG_PARALLEL(count, work, idx, ...)                                   \
    for (int64_t idx = 0; idx < (count); idx++) { __VA_ARGS__ }
#endif

/* ---- the ABI of the slices Goose passes (spec 7.10) ---------------------- */

typedef struct { float   *data; int64_t len; } sl_f32;
typedef struct { int64_t *data; int64_t len; } sl_i64;
typedef struct { uint8_t *data; int64_t len; } sl_u8;

/* ---- GGUF tensor types we understand ------------------------------------ */

#define GGUF_F32  0
#define GGUF_F16  1
#define GGUF_Q4_0 2
#define GGUF_Q4_1 3
#define GGUF_Q5_0 6
#define GGUF_Q5_1 7
#define GGUF_Q8_0 8
#define GGUF_Q2_K 10
#define GGUF_Q3_K 11
#define GGUF_Q4_K 12
#define GGUF_Q5_K 13
#define GGUF_Q6_K 14
#define GGUF_TQ1_0 34
#define GGUF_TQ2_0 35
#define GGUF_I2_S  36   /* bitnet.cpp's ternary format: 2 bits, no scale */

typedef struct {
    char     name[96];
    uint32_t type;
    uint32_t nd;
    uint64_t dims[4];
    uint64_t off;      /* bytes from the start of the data section */
    int64_t  ne;       /* number of elements */
    int64_t  byte_size;
    const uint8_t *data;  /* into g_file, at the start of the tensor */
} Tensor;

/* ---- metadata, kept generically ---------------------------------------- *
 * The C side no longer decides which keys matter: it records every scalar,
 * string and array header, and the Goose side reads the spec from them. String
 * values point into the mapping, which stays alive for the model's lifetime. */
typedef struct {
    char        key[96];
    uint32_t    type;
    uint64_t    u;       /* integer / bool value, sign-extended */
    double      f;       /* float32 / float64 value */
    const char *s;       /* string value, into g_file */
    int64_t     slen;
    uint32_t    arr_type;
    int64_t     arr_len; /* -1 when the entry is not an array */
} Meta;

/* ---- process state ------------------------------------------------------ */

static uint8_t *g_file;      /* mmap base; the whole GGUF file stays mapped */
static int      g_fd;        /* file descriptor, -1 when closed */
static uint64_t g_fsize;     /* actual file size */
static uint64_t g_data_off;

static Tensor  *g_ts;
static int64_t  g_nt;

static Meta    *g_meta;
static int64_t  g_n_meta, g_meta_cap;

/* Activation quantisation, one Q8_0 block per 32 columns. Reused by every
 * projection and rebuilt per call; no per-thread state is needed because the
 * row loop only reads it. */
static int8_t  *g_qx;
static float   *g_qdx;
static int32_t *g_qsum;
static int64_t  g_qcap;

static int      g_open;
static int      g_raw;            /* open for inspection: no vocabulary build */

static char    *g_vocab;          /* token byte strings, packed */
static uint64_t g_vocab_used, g_vocab_cap;
static int64_t *g_tok_off, *g_tok_len;
static int64_t  g_n_tok;
static int32_t *g_tok_type;

static char    *g_merges;
static uint64_t g_merges_used, g_merges_cap;
static int64_t *g_mg_off, *g_mg_len;
static int64_t  g_n_mg;

static int32_t *g_vhash;          /* token string -> id, open addressing */
static int64_t  g_vhash_n;

static uint64_t *g_mkeys;         /* (left_id << 32 | right_id) + 1 */
static int64_t  *g_mvals;         /* (rank << 32 | result_id), -1 empty */
static int64_t   g_mhash_n;

static int32_t  g_byte_tok[256];  /* the single-byte token for each byte */
static int64_t  g_special[32];
static int      g_n_special;

/* ---- f16 K/V cache ------------------------------------------------------ *
 * One cache per open model, named by an opaque handle the Goose side keeps in
 * QwenModel. K and V are stored head-major -- [layer][head][pos][dim] -- so a
 * head's rows are contiguous over positions and the score pass is a plain
 * matvec. The blocks hold half-precision values; attention still accumulates
 * in f32, so the only error is the one-time rounding on the way in. */
typedef struct {
    int64_t    n_layer, ctx, kv_dim, hd, n_kv;
    _Float16  *k;
    _Float16  *v;
} KvCache;

static KvCache **g_kvs;
static int64_t    g_n_kv, g_kv_cap;

static char     g_err[512];

static int64_t err(const char *msg) {
    snprintf(g_err, sizeof(g_err), "%s", msg);
    fprintf(stderr, "gguf: %s\n", msg);
    return -1;
}

/* ---- little-endian reader ----------------------------------------------- */

typedef struct { uint64_t pos; } Rd;

static int rd_bytes(Rd *r, void *dst, uint64_t n) {
    if (r->pos > g_fsize || n > g_fsize - r->pos) { return 0; }
    if (dst) { memcpy(dst, g_file + r->pos, (size_t)n); }
    r->pos += n;
    return 1;
}

static int skip_n(Rd *r, uint64_t n) { return rd_bytes(r, NULL, n); }

static int rd_u32(Rd *r, uint32_t *v) { return rd_bytes(r, v, 4); }
static int rd_u64(Rd *r, uint64_t *v) { return rd_bytes(r, v, 8); }
static int rd_f32(Rd *r, float *v)    { return rd_bytes(r, v, 4); }
static int rd_f64(Rd *r, double *v)   { return rd_bytes(r, v, 8); }
static int rd_u8v(Rd *r, uint8_t *v)  { return rd_bytes(r, v, 1); }

/* A string is a pointer into the mapped file; nothing is copied here. */
static int rd_str(Rd *r, const char **p, uint64_t *n) {
    if (!rd_u64(r, n)) { return 0; }
    if (r->pos > g_fsize || *n > g_fsize - r->pos) { return 0; }
    *p = (const char *)(g_file + r->pos);
    r->pos += *n;
    return 1;
}

static int skip_val(Rd *r, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7:  return skip_n(r, 1);
        case 2: case 3:          return skip_n(r, 2);
        case 4: case 5: case 6:  return skip_n(r, 4);
        case 10: case 11: case 12: return skip_n(r, 8);
        case 8: {
            const char *p; uint64_t n;
            return rd_str(r, &p, &n);
        }
        case 9: {
            uint32_t et; uint64_t n;
            if (!rd_u32(r, &et) || !rd_u64(r, &n)) { return 0; }
            for (uint64_t i = 0; i < n; i++) {
                if (!skip_val(r, et)) { return 0; }
            }
            break;
        }
        default: return 0;
    }
    return 1;
}

static int key_is(const char *k, uint64_t n, const char *lit) {
    uint64_t m = (uint64_t)strlen(lit);
    return n == m && memcmp(k, lit, (size_t)m) == 0;
}

/* ---- generic metadata table -------------------------------------------- */

static Meta *meta_push(const char *k, uint64_t klen) {
    if (g_n_meta >= g_meta_cap) {
        int64_t nc = g_meta_cap ? g_meta_cap * 2 : 64;
        Meta *nm = (Meta *)realloc(g_meta, (size_t)nc * sizeof(Meta));
        if (!nm) { return NULL; }
        g_meta = nm;
        g_meta_cap = nc;
    }
    Meta *m = &g_meta[g_n_meta++];
    memset(m, 0, sizeof(*m));
    uint64_t copy = klen < sizeof(m->key) - 1 ? klen : sizeof(m->key) - 1;
    memcpy(m->key, k, (size_t)copy);
    m->key[copy] = 0;
    m->arr_len = -1;
    return m;
}

/* Read one scalar value into its metadata entry. Arrays and strings are
 * handled separately: the string points into the mapping, the array keeps its
 * shape and is skipped (the tokenizer arrays are the exception). */
static int meta_scalar(Rd *r, Meta *m) {
    switch (m->type) {
        case 0: { uint8_t v;   if (!rd_u8v(r, &v)) { return 0; } m->u = v; break; }
        case 1: { int8_t v;    if (!rd_bytes(r, &v, 1)) { return 0; }
                  m->u = (uint64_t)(int64_t)v; break; }
        case 2: { uint16_t v;  if (!rd_bytes(r, &v, 2)) { return 0; } m->u = v; break; }
        case 3: { int16_t v;   if (!rd_bytes(r, &v, 2)) { return 0; }
                  m->u = (uint64_t)(int64_t)v; break; }
        case 4: { uint32_t v;  if (!rd_u32(r, &v)) { return 0; } m->u = v; break; }
        case 5: { int32_t v;   if (!rd_bytes(r, &v, 4)) { return 0; }
                  m->u = (uint64_t)(int64_t)v; break; }
        case 6: { float v;     if (!rd_f32(r, &v)) { return 0; } m->f = v; break; }
        case 7: { uint8_t v;   if (!rd_u8v(r, &v)) { return 0; } m->u = v != 0; break; }
        case 8: { const char *s; uint64_t n;
                  if (!rd_str(r, &s, &n)) { return 0; }
                  m->s = s; m->slen = (int64_t)n; break; }
        case 10: { uint64_t v; if (!rd_u64(r, &v)) { return 0; } m->u = v; break; }
        case 11: { uint64_t v; if (!rd_u64(r, &v)) { return 0; } m->u = v; break; }
        case 12: { double v;   if (!rd_f64(r, &v)) { return 0; } m->f = v; break; }
        default: return 0;
    }
    return 1;
}

static int blob_add(char **blob, uint64_t *used, uint64_t *cap,
        const char *p, uint64_t n) {
    if (*used + n + 1 > *cap) {
        uint64_t nc = *cap ? *cap : 65536;
        while (nc < *used + n + 1) { nc *= 2; }
        char *nb = (char *)realloc(*blob, (size_t)nc);
        if (!nb) { return 0; }
        *blob = nb; *cap = nc;
    }
    memcpy(*blob + *used, p, (size_t)n);
    *used += n;
    return 1;
}

/* ---- tokenizer tables --------------------------------------------------- */

static uint64_t hash_bytes(const uint8_t *p, int64_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static int32_t vocab_find(const char *s, int64_t n) {
    if (!g_vhash || g_vhash_n == 0) { return -1; }
    uint64_t h = hash_bytes((const uint8_t *)s, n) & (uint64_t)(g_vhash_n - 1);
    for (;;) {
        int32_t id = g_vhash[h];
        if (id < 0) { return -1; }
        if (g_tok_len[id] == n &&
                memcmp(g_vocab + g_tok_off[id], s, (size_t)n) == 0) {
            return id;
        }
        h = (h + 1) & (uint64_t)(g_vhash_n - 1);
    }
}

static int vocab_insert(int32_t id) {
    const char *s = g_vocab + g_tok_off[id];
    int64_t n = g_tok_len[id];
    uint64_t h = hash_bytes((const uint8_t *)s, n) & (uint64_t)(g_vhash_n - 1);
    for (;;) {
        if (g_vhash[h] < 0) { g_vhash[h] = id; return 1; }
        h = (h + 1) & (uint64_t)(g_vhash_n - 1);
    }
}

static void merge_insert(int64_t l, int64_t r, int64_t rank, int64_t res) {
    uint64_t key = (((uint64_t)l << 32) | (uint32_t)r) + 1;
    uint64_t h = (key * 0x9E3779B97F4A7C15ULL) >> 44;
    h &= (uint64_t)(g_mhash_n - 1);
    for (;;) {
        if (g_mvals[h] < 0) {
            g_mkeys[h] = key;
            g_mvals[h] = (rank << 32) | (int32_t)res;
            return;
        }
        h = (h + 1) & (uint64_t)(g_mhash_n - 1);
    }
}

static int64_t merge_find(int64_t l, int64_t r) {
    uint64_t key = (((uint64_t)l << 32) | (uint32_t)r) + 1;
    uint64_t h = (key * 0x9E3779B97F4A7C15ULL) >> 44;
    h &= (uint64_t)(g_mhash_n - 1);
    for (;;) {
        if (g_mvals[h] < 0) { return -1; }
        if (g_mkeys[h] == key) { return g_mvals[h]; }
        h = (h + 1) & (uint64_t)(g_mhash_n - 1);
    }
}

/* GPT-2's bytes-to-unicode table. */
static uint32_t byte_to_cp(int b) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
        return (uint32_t)b;
    }
    uint32_t n = 0;
    for (int i = 0; i < b; i++) {
        if (!((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255))) {
            n++;
        }
    }
    return 256 + n;
}

static int utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static int utf8_decode(const uint8_t *p, int64_t n, uint32_t *cp) {
    if (n <= 0) { return 0; }
    uint8_t b = p[0];
    if (b < 0x80) { *cp = b; return 1; }
    if ((b & 0xE0) == 0xC0 && n >= 2) {
        *cp = (uint32_t)((b & 0x1F) << 6) | (p[1] & 0x3F); return 2;
    }
    if ((b & 0xF0) == 0xE0 && n >= 3) {
        *cp = (uint32_t)((b & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) |
            (p[2] & 0x3F); return 3;
    }
    if ((b & 0xF8) == 0xF0 && n >= 4) {
        *cp = (uint32_t)((b & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
            ((uint32_t)(p[2] & 0x3F) << 6) | (p[3] & 0x3F); return 4;
    }
    *cp = b; return 1;
}

static int is_letter(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
        (c >= 0xAA && c <= 0x2AF && c != 0xD7 && c != 0xF7) ||
        (c >= 0x370 && c <= 0x3FF) || (c >= 0x400 && c <= 0x52F) ||
        (c >= 0x590 && c <= 0x6FF) || (c >= 0x900 && c <= 0x97F) ||
        (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) ||
        (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) ||
        (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0x1100 && c <= 0x11FF) ||
        (c >= 0x1F00 && c <= 0x1FFF) ||
        (c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A);
}

static int is_digit(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0x660 && c <= 0x669) ||
        (c >= 0x6F0 && c <= 0x6F9) || (c >= 0x966 && c <= 0x96F) ||
        (c >= 0xFF10 && c <= 0xFF19);
}

static int is_space(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
        c == '\v' || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
        c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

/* ---- Qwen2's pre-tokeniser ---------------------------------------------- */

static int lower(int c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

/* The length of the piece starting at `i`, or 0 when nothing can start here.
 * This mirrors llama.cpp's qwen2 regex:
 *   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
 *   |[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*
 *   |\s*[\r\n]+|\s+(?!\S)|\s+
 */
static int64_t next_piece(const uint8_t *s, int64_t i, int64_t n) {
    if (i >= n) { return 0; }
    uint32_t cp; int cl;
    cl = utf8_decode(s + i, n - i, &cp);

    /* 1. contractions */
    if (cp == '\'' && i + 1 < n) {
        int c1 = lower(s[i + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { return 2; }
        if ((c1 == 'r' || c1 == 'v' || c1 == 'l') && i + 2 < n &&
                lower(s[i + 2]) == (c1 == 'l' ? 'l' : 'e')) {
            return 3;
        }
    }

    /* 2. an optional non-letter, non-digit, non-newline, then letters */
    {
        int64_t j = i;
        int64_t j2 = i;
        if (!(cp == '\r' || cp == '\n' || is_letter(cp) || is_digit(cp))) {
            j2 = i + cl;
        }
        if (j2 < n) {
            uint32_t c2; int l2 = utf8_decode(s + j2, n - j2, &c2);
            if (is_letter(c2)) {
                j = j2 + l2;
                while (j < n) {
                    uint32_t c3; int l3 = utf8_decode(s + j, n - j, &c3);
                    if (!is_letter(c3)) { break; }
                    j += l3;
                }
                return j - i;
            }
        }
    }

    /* 3. one number */
    if (is_digit(cp)) { return cl; }

    /* 4. an optional space, then punctuation, then any newlines */
    {
        int64_t j = i;
        if (s[j] == ' ') { j++; }
        if (j < n) {
            uint32_t c2; int l2 = utf8_decode(s + j, n - j, &c2);
            if (!is_space(c2) && !is_letter(c2) && !is_digit(c2)) {
                j += l2;
                while (j < n) {
                    uint32_t c3; int l3 = utf8_decode(s + j, n - j, &c3);
                    if (is_space(c3) || is_letter(c3) || is_digit(c3)) { break; }
                    j += l3;
                }
                while (j < n && (s[j] == '\r' || s[j] == '\n')) { j++; }
                return j - i;
            }
        }
    }

    /* 5. whitespace ending in a newline */
    {
        int64_t j = i, last_nl = -1;
        while (j < n) {
            uint32_t c2; int l2 = utf8_decode(s + j, n - j, &c2);
            if (!is_space(c2)) { break; }
            if (c2 == '\r' || c2 == '\n') { last_nl = j; }
            j += l2;
        }
        if (last_nl >= 0) { return last_nl + 1 - i; }
    }

    /* 6. whitespace not followed by a non-space */
    {
        int64_t j = i;
        while (j < n) {
            uint32_t c2; int l2 = utf8_decode(s + j, n - j, &c2);
            if (!is_space(c2)) { break; }
            j += l2;
        }
        if (j > i) {
            if (j == n) { return j - i; }
            if (j - 1 > i) { return (j - 1) - i; }
        }
    }

    /* 7. whitespace */
    {
        int64_t j = i;
        while (j < n) {
            uint32_t c2; int l2 = utf8_decode(s + j, n - j, &c2);
            if (!is_space(c2)) { break; }
            j += l2;
        }
        if (j > i) { return j - i; }
    }

    /* fallback: one codepoint, always progress */
    return cl > 0 ? cl : 1;
}

/* BPE over one piece; returns the number of ids written, or -1. */
static int64_t bpe_piece(const uint8_t *s, int64_t n, int64_t *out, int64_t cap) {
    if (n <= 0) { return 0; }
    int64_t *ids = (int64_t *)malloc((size_t)(2 * n + 2) * sizeof(int64_t));
    if (!ids) { return -1; }
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++) {
        int32_t id = g_byte_tok[s[i]];
        if (id < 0) { free(ids); return -1; }
        ids[m++] = id;
    }
    int64_t *tmp = ids + n + 1;
    while (m > 1) {
        int64_t best_rank = -1, best_val = -1, best_l = -1, best_r = -1;
        for (int64_t i = 0; i + 1 < m; i++) {
            int64_t v = merge_find(ids[i], ids[i + 1]);
            if (v >= 0) {
                int64_t rank = v >> 32;
                if (best_rank < 0 || rank < best_rank) {
                    best_rank = rank; best_val = v;
                    best_l = ids[i]; best_r = ids[i + 1];
                }
            }
        }
        if (best_rank < 0) { break; }
        int64_t res = (int32_t)(best_val & 0x7FFFFFFF);
        int64_t k = 0;
        for (int64_t i = 0; i < m; ) {
            if (i + 1 < m && ids[i] == best_l && ids[i + 1] == best_r) {
                tmp[k++] = res; i += 2;
            } else {
                tmp[k++] = ids[i++];
            }
        }
        memcpy(ids, tmp, (size_t)k * sizeof(int64_t));
        m = k;
    }
    if (m > cap) { free(ids); return -1; }
    memcpy(out, ids, (size_t)m * sizeof(int64_t));
    free(ids);
    return m;
}

static int64_t tokenize_plain(const uint8_t *s, int64_t n,
        int64_t *out, int64_t cap, int64_t *count) {
    int64_t i = 0;
    while (i < n) {
        int64_t len = next_piece(s, i, n);
        if (len <= 0) { return -1; }
        if (*count + len > cap) { return -1; }
        int64_t got = bpe_piece(s + i, len, out + *count, cap - *count);
        if (got < 0) { return -1; }
        *count += got;
        i += len;
    }
    return 0;
}

static int64_t match_special(const uint8_t *s, int64_t n) {
    for (int k = 0; k < g_n_special; k++) {
        int64_t id = g_special[k];
        int64_t len = g_tok_len[id];
        if (len > 0 && len <= n &&
                memcmp(s, g_vocab + g_tok_off[id], (size_t)len) == 0) {
            return id;
        }
    }
    return -1;
}

int64_t aig_gguf_tokenize(sl_u8 text, sl_i64 out) {
    if (!g_open) { return err("tokenize: no model is open"); }
    int64_t n = text.len;
    int64_t count = 0, i = 0, start = 0;
    while (i < n) {
        int64_t sp = match_special(text.data + i, n - i);
        if (sp >= 0) {
            if (tokenize_plain(text.data + start, i - start, out.data, out.len, &count) < 0) {
                return err("tokenize: output buffer too small");
            }
            if (count >= out.len) { return err("tokenize: output buffer too small"); }
            out.data[count++] = sp;
            i += g_tok_len[sp];
            start = i;
        } else {
            uint32_t cp;
            i += utf8_decode(text.data + i, n - i, &cp);
        }
    }
    if (tokenize_plain(text.data + start, n - start, out.data, out.len, &count) < 0) {
        return err("tokenize: output buffer too small");
    }
    return count;
}

/* The bytes of one token, byte-level encoding undone. The return value is the
 * number of bytes it needs; when that exceeds out.len nothing is written. */
int64_t aig_gguf_piece(int64_t id, sl_u8 out) {
    if (!g_open || id < 0 || id >= g_n_tok) { return -1; }
    const uint8_t *s = (const uint8_t *)g_vocab + g_tok_off[id];
    int64_t n = g_tok_len[id];
    int64_t need = 0;
    for (int64_t i = 0; i < n; ) {
        uint32_t cp; int l = utf8_decode(s + i, n - i, &cp);
        if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) ||
                (cp >= 174 && cp <= 255)) {
            need += 1;
        } else if (cp >= 256 && cp < 256 + 68) {
            need += 1;
        } else {
            need += l;
        }
        i += l;
    }
    if (need > out.len) { return need; }
    int64_t k = 0;
    for (int64_t i = 0; i < n; ) {
        uint32_t cp; int l = utf8_decode(s + i, n - i, &cp);
        if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) ||
                (cp >= 174 && cp <= 255)) {
            out.data[k++] = (uint8_t)cp;
        } else if (cp >= 256 && cp < 256 + 68) {
            /* reverse of byte_to_cp: the skipped byte values, in order */
            int seen = -1;
            for (int b = 0; b < 256; b++) {
                if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                        (b >= 174 && b <= 255))) {
                    seen++;
                    if ((uint32_t)(256 + seen) == cp) {
                        out.data[k++] = (uint8_t)b;
                        break;
                    }
                }
            }
        } else {
            memcpy(out.data + k, s + i, (size_t)l);
            k += l;
        }
        i += l;
    }
    return k;
}

/* ---- dequantisation ----------------------------------------------------- */

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            while (!(mant & 0x400)) { mant <<= 1; e--; }
            mant &= 0x3FF;
            f = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void deq_q5_0(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 32;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 22;
        float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        uint32_t qh = (uint32_t)b[2] | ((uint32_t)b[3] << 8) |
            ((uint32_t)b[4] << 16) | ((uint32_t)b[5] << 24);
        const uint8_t *qs = b + 6;
        for (int j = 0; j < 16; j++) {
            uint8_t xh0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10);
            uint8_t xh1 = (uint8_t)(((qh >> (j + 12))) & 0x10);
            int x0 = (int)((qs[j] & 0x0F) | xh0) - 16;
            int x1 = (int)((qs[j] >> 4) | xh1) - 16;
            y[i * 32 + j] = (float)x0 * d;
            y[i * 32 + j + 16] = (float)x1 * d;
        }
    }
}

static void deq_q8_0(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 32;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 34;
        float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        const int8_t *qs = (const int8_t *)(b + 2);
        for (int j = 0; j < 32; j++) { y[i * 32 + j] = (float)qs[j] * d; }
    }
}

static void deq_q4_0(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 32;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 18;
        float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        const uint8_t *qs = b + 2;
        for (int j = 0; j < 16; j++) {
            y[i * 32 + j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
            y[i * 32 + j + 16] = (float)((int)(qs[j] >> 4) - 8) * d;
        }
    }
}

static void deq_q4_1(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 32;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 20;
        float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float m = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t *qs = b + 4;
        for (int j = 0; j < 16; j++) {
            y[i * 32 + j]      = (float)(qs[j] & 0x0F) * d + m;
            y[i * 32 + j + 16] = (float)(qs[j] >> 4) * d + m;
        }
    }
}

static void deq_q5_1(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 32;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 24;
        float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float m = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        uint32_t qh = (uint32_t)b[4] | ((uint32_t)b[5] << 8) |
            ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
        const uint8_t *qs = b + 8;
        for (int j = 0; j < 16; j++) {
            int xh0 = (int)(((qh >> j) << 4) & 0x10);
            int xh1 = (int)((qh >> (j + 12)) & 0x10);
            int q0 = (int)(qs[j] & 0x0F) | xh0;
            int q1 = (int)(qs[j] >> 4) | xh1;
            y[i * 32 + j]      = (float)q0 * d + m;
            y[i * 32 + j + 16] = (float)q1 * d + m;
        }
    }
}

static void deq_q4_K(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 256;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 144;
        float d    = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t *scales = b + 4;
        const uint8_t *q = b + 16;
        int is = 0;
        float *out = y + i * 256;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mm;
            get_scale_min_k4(is + 0, scales, &sc, &mm);
            float d1 = d * sc, m1 = dmin * mm;
            get_scale_min_k4(is + 1, scales, &sc, &mm);
            float d2 = d * sc, m2 = dmin * mm;
            for (int l = 0; l < 32; l++) {
                *out++ = d1 * (float)(q[l] & 0xF) - m1;
            }
            for (int l = 0; l < 32; l++) {
                *out++ = d2 * (float)(q[l] >> 4) - m2;
            }
            q += 32; is += 2;
        }
    }
}

static void deq_q6_K(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 256;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 210;
        const uint8_t *ql = b;
        const uint8_t *qh = b + 128;
        const int8_t  *sc = (const int8_t *)(b + 192);
        float d = f16_to_f32((uint16_t)(b[208] | (b[209] << 8)));
        float *out = y + i * 256;
        for (int n2 = 0; n2 < 256; n2 += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                out[l + 32] = d * (float)sc[is + 2] * (float)q2;
                out[l + 64] = d * (float)sc[is + 4] * (float)q3;
                out[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            out += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static void deq_q2_K(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 256;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 84;
        const uint8_t *scales = b;
        const uint8_t *q = b + 16;
        float d    = f16_to_f32((uint16_t)(b[80] | (b[81] << 8)));
        float dmin = f16_to_f32((uint16_t)(b[82] | (b[83] << 8)));
        float *out = y + i * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc = scales[is++];
                float dl = d * (float)(sc & 0x0F);
                float ml = dmin * (float)(sc >> 4);
                for (int l = 0; l < 16; l++) {
                    *out++ = dl * (float)((q[l] >> shift) & 3) - ml;
                }
                sc = scales[is++];
                dl = d * (float)(sc & 0x0F);
                ml = dmin * (float)(sc >> 4);
                for (int l = 0; l < 16; l++) {
                    *out++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

static void deq_q3_K(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 256;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    const int8_t *scales = (const int8_t *)aux;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 110;
        const uint8_t *q = b + 32;
        const uint8_t *hm = b;
        float d_all = f16_to_f32((uint16_t)(b[108] | (b[109] << 8)));
        uint8_t m = 1;
        memcpy(aux, b + 96, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        float *out = y + i * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int v = (int)((q[l] >> shift) & 3) -
                        ((hm[l] & m) ? 0 : 4);
                    *out++ = dl * (float)v;
                }
                dl = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int v = (int)((q[l + 16] >> shift) & 3) -
                        ((hm[l + 16] & m) ? 0 : 4);
                    *out++ = dl * (float)v;
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

static void deq_q5_K(const uint8_t *p, float *y, int64_t ne) {
    int64_t nb = ne / 256;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *b = p + i * 176;
        float d    = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t *scales = b + 4;
        const uint8_t *qh = b + 16;
        const uint8_t *ql = b + 48;
        float *out = y + i * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mm;
            get_scale_min_k4(is + 0, scales, &sc, &mm);
            float d1 = d * (float)sc, m1 = dmin * (float)mm;
            get_scale_min_k4(is + 1, scales, &sc, &mm);
            float d2 = d * (float)sc, m2 = dmin * (float)mm;
            for (int l = 0; l < 32; l++) {
                int q = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                out[l] = d1 * (float)q - m1;
            }
            for (int l = 0; l < 32; l++) {
                int q = (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                out[l + 32] = d2 * (float)q - m2;
            }
            out += 64; ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
}

/* The block shape of each supported weight type. */
static int64_t type_block(uint32_t t) {
    if (t == GGUF_Q4_0 || t == GGUF_Q4_1 || t == GGUF_Q5_0 ||
            t == GGUF_Q5_1 || t == GGUF_Q8_0) {
        return 32;
    }
    if (t == GGUF_Q2_K || t == GGUF_Q3_K || t == GGUF_Q4_K ||
            t == GGUF_Q5_K || t == GGUF_Q6_K ||
            t == GGUF_TQ1_0 || t == GGUF_TQ2_0 || t == GGUF_I2_S) {
        return 256;
    }
    return 1;
}

static int64_t type_block_bytes(uint32_t t) {
    if (t == GGUF_Q4_0) { return 18; }
    if (t == GGUF_Q4_1) { return 20; }
    if (t == GGUF_Q5_0) { return 22; }
    if (t == GGUF_Q5_1) { return 24; }
    if (t == GGUF_Q8_0) { return 34; }
    if (t == GGUF_Q2_K) { return 84; }
    if (t == GGUF_Q3_K) { return 110; }
    if (t == GGUF_Q4_K) { return 144; }
    if (t == GGUF_Q5_K) { return 176; }
    if (t == GGUF_Q6_K) { return 210; }
    if (t == GGUF_TQ1_0) { return 54; }
    if (t == GGUF_TQ2_0) { return 66; }
    if (t == GGUF_I2_S)  { return 64; }  /* 256 values, 2 bits each */
    return 0;
}

/* Bytes in one row of `cols` values, or -1 if the type does not divide it. */
static int64_t row_bytes(uint32_t t, int64_t cols) {
    if (t == GGUF_F32) { return cols * 4; }
    if (t == GGUF_F16) { return cols * 2; }
    int64_t blk = type_block(t), bb = type_block_bytes(t);
    if (bb == 0 || cols <= 0 || cols % blk != 0) { return -1; }
    return cols / blk * bb;
}

/* TQ1_0: 256 ternary values in 54 bytes, 1.6875 bpw. The 48 qs bytes pack five
 * base-3 digits per byte, plane by plane: one 32-value plane sweep over the
 * first 32 bytes, one 16-value sweep over the last 16, then four 4-value
 * sweeps over the four qh bytes. This is the reference expansion order. */
static void deq_tq1_0(const uint8_t *p, float *out, int64_t ne) {
    static const uint16_t pow3[5] = {1, 3, 9, 27, 81};
    for (int64_t b = 0; b < ne / 256; b++) {
        const uint8_t *qs = p + b * 54;
        const uint8_t *qh = qs + 48;
        float d = f16_to_f32((uint16_t)(qs[52] | (qs[53] << 8)));
        float *y = out + b * 256;
        for (int n = 0; n < 5; n++) {
            for (int m = 0; m < 32; m++) {
                uint8_t q = (uint8_t)(qs[m] * pow3[n]);
                int xi = ((uint16_t)q * 3) >> 8;
                *y++ = (float)(xi - 1) * d;
            }
        }
        for (int n = 0; n < 5; n++) {
            for (int m = 0; m < 16; m++) {
                uint8_t q = (uint8_t)(qs[32 + m] * pow3[n]);
                int xi = ((uint16_t)q * 3) >> 8;
                *y++ = (float)(xi - 1) * d;
            }
        }
        for (int n = 0; n < 4; n++) {
            for (int j = 0; j < 4; j++) {
                uint8_t q = (uint8_t)(qh[j] * pow3[n]);
                int xi = ((uint16_t)q * 3) >> 8;
                *y++ = (float)(xi - 1) * d;
            }
        }
    }
}

/* TQ2_0: 256 values in 66 bytes, 2.0625 bpw. Each byte holds four 2-bit values,
 * one for each of four consecutive 32-value groups; the value is (q - 1) * d. */
static void deq_tq2_0(const uint8_t *p, float *out, int64_t ne) {
    for (int64_t b = 0; b < ne / 256; b++) {
        const uint8_t *qs = p + b * 66;
        float d = f16_to_f32((uint16_t)(qs[64] | (qs[65] << 8)));
        float *y = out + b * 256;
        for (int j = 0; j < 64; j += 32) {
            for (int l = 0; l < 4; l++) {
                for (int m = 0; m < 32; m++) {
                    int q = (qs[j + m] >> (2 * l)) & 3;
                    *y++ = (float)(q - 1) * d;
                }
            }
        }
    }
}

/* I2_S is bitnet.cpp's ternary format: four 2-bit codes per byte, 64 bytes
 * per 256 weights. bitnet.cpp packs per row in 128-value blocks of 32 bytes
 * (ggml-bitnet-mad.cpp, ACT_PARALLEL x86 path): byte j carries weights
 * j, j+32, j+64 and j+96 in bit fields [7:6], [5:4], [3:2] and [1:0], i.e.
 * MSB first. Codes 0/1/2 mean -1/0/+1. There is no scale field -- BitNet's
 * RMSNorm makes a uniform weight scale cancel, so the converter drops it. */
static void deq_i2_s(const uint8_t *p, float *y, int64_t ne) {
    for (int64_t b = 0; b < ne / 128; b++) {
        const uint8_t *qs = p + b * 32;
        float *o = y + b * 128;
        for (int j = 0; j < 32; j++) {
            o[j]      = (float)(((qs[j] >> 6) & 3) - 1);
            o[j + 32] = (float)(((qs[j] >> 4) & 3) - 1);
            o[j + 64] = (float)(((qs[j] >> 2) & 3) - 1);
            o[j + 96] = (float)((qs[j] & 3) - 1);
        }
    }
}

/* Expand one row of a tensor into f32. Used for the token embedding, whose
 * row is one token, and for 1-D vectors. */
static int dequant_row(const Tensor *t, int64_t row, float *dst, int64_t cols) {
    int64_t rb = row_bytes(t->type, cols);
    if (rb < 0 || row < 0 || (row + 1) * rb > t->byte_size) { return 0; }
    const uint8_t *p = t->data + row * rb;
    switch (t->type) {
        case GGUF_F32:
            memcpy(dst, p, (size_t)cols * 4);
            return 1;
        case GGUF_F16:
            for (int64_t i = 0; i < cols; i++) {
                dst[i] = f16_to_f32((uint16_t)(p[i * 2] | (p[i * 2 + 1] << 8)));
            }
            return 1;
        case GGUF_Q4_0: deq_q4_0(p, dst, cols); return 1;
        case GGUF_Q4_1: deq_q4_1(p, dst, cols); return 1;
        case GGUF_Q5_0: deq_q5_0(p, dst, cols); return 1;
        case GGUF_Q5_1: deq_q5_1(p, dst, cols); return 1;
        case GGUF_Q8_0: deq_q8_0(p, dst, cols); return 1;
        case GGUF_Q2_K: deq_q2_K(p, dst, cols); return 1;
        case GGUF_Q3_K: deq_q3_K(p, dst, cols); return 1;
        case GGUF_Q4_K: deq_q4_K(p, dst, cols); return 1;
        case GGUF_Q5_K: deq_q5_K(p, dst, cols); return 1;
        case GGUF_Q6_K: deq_q6_K(p, dst, cols); return 1;
        case GGUF_TQ1_0: deq_tq1_0(p, dst, cols); return 1;
        case GGUF_TQ2_0: deq_tq2_0(p, dst, cols); return 1;
        case GGUF_I2_S:  deq_i2_s(p, dst, cols); return 1;
        default: return 0;
    }
}

static int type_supported(uint32_t t) {
    return t == GGUF_F32 || t == GGUF_F16 || t == GGUF_Q4_0 ||
        t == GGUF_Q4_1 || t == GGUF_Q5_0 || t == GGUF_Q5_1 ||
        t == GGUF_Q8_0 || t == GGUF_Q2_K || t == GGUF_Q3_K ||
        t == GGUF_Q4_K || t == GGUF_Q5_K || t == GGUF_Q6_K ||
        t == GGUF_TQ1_0 || t == GGUF_TQ2_0 || t == GGUF_I2_S;
}

/* ---- generic metadata and tensor tables --------------------------------- *
 * Goose reads the spec and binds tensors through these; C does not know a
 * family's key or role names. */

int64_t aig_gguf_meta_count(void) { return g_open ? g_n_meta : 0; }

int64_t aig_gguf_meta_key(int64_t i, sl_u8 out) {
    if (!g_open || i < 0 || i >= g_n_meta) { return -1; }
    int64_t n = (int64_t)strlen(g_meta[i].key);
    int64_t copy = n < out.len ? n : out.len;
    if (copy > 0) { memcpy(out.data, g_meta[i].key, (size_t)copy); }
    return n;
}

int64_t aig_gguf_meta_type(int64_t i) {
    if (!g_open || i < 0 || i >= g_n_meta) { return -1; }
    return g_meta[i].type;
}

int64_t aig_gguf_meta_u64(int64_t i) {
    if (!g_open || i < 0 || i >= g_n_meta) { return -1; }
    return (int64_t)g_meta[i].u;
}

double aig_gguf_meta_f64(int64_t i) {
    if (!g_open || i < 0 || i >= g_n_meta) { return 0.0; }
    const Meta *m = &g_meta[i];
    if (m->type == 6 || m->type == 12) { return m->f; }
    switch (m->type) {
        case 0: case 1: case 2: case 3: case 4: case 5:
        case 7: case 10: case 11:
            return (double)(int64_t)m->u;
        default:
            return 0.0;
    }
}

int64_t aig_gguf_meta_str(int64_t i, sl_u8 out) {
    if (!g_open || i < 0 || i >= g_n_meta) { return -1; }
    const Meta *m = &g_meta[i];
    if (m->type != 8) { return -1; }
    int64_t copy = m->slen < out.len ? m->slen : out.len;
    if (copy > 0) { memcpy(out.data, m->s, (size_t)copy); }
    return m->slen;
}

int64_t aig_gguf_meta_array_type(int64_t i) {
    if (!g_open || i < 0 || i >= g_n_meta) { return -1; }
    return g_meta[i].type == 9 ? (int64_t)g_meta[i].arr_type : -1;
}

int64_t aig_gguf_meta_array_len(int64_t i) {
    if (!g_open || i < 0 || i >= g_n_meta) { return -1; }
    return g_meta[i].type == 9 ? g_meta[i].arr_len : -1;
}

int64_t aig_gguf_meta_find(sl_u8 key) {
    if (!g_open) { return -1; }
    for (int64_t i = 0; i < g_n_meta; i++) {
        int64_t n = (int64_t)strlen(g_meta[i].key);
        if (n == key.len &&
                (n == 0 || memcmp(g_meta[i].key, key.data, (size_t)n) == 0)) {
            return i;
        }
    }
    return -1;
}

int64_t aig_gguf_tensor_count(void) { return g_open ? g_nt : 0; }

int64_t aig_gguf_tensor_name(int64_t i, sl_u8 out) {
    if (!g_open || i < 0 || i >= g_nt) { return -1; }
    int64_t n = (int64_t)strlen(g_ts[i].name);
    int64_t copy = n < out.len ? n : out.len;
    if (copy > 0) { memcpy(out.data, g_ts[i].name, (size_t)copy); }
    return n;
}

int64_t aig_gguf_tensor_nd(int64_t i) {
    if (!g_open || i < 0 || i >= g_nt) { return -1; }
    return (int64_t)g_ts[i].nd;
}

int64_t aig_gguf_tensor_dim(int64_t i, int64_t d) {
    if (!g_open || i < 0 || i >= g_nt || d < 0 || d >= g_ts[i].nd) { return -1; }
    return (int64_t)g_ts[i].dims[d];
}

int64_t aig_gguf_tensor_type(int64_t i) {
    if (!g_open || i < 0 || i >= g_nt) { return -1; }
    return (int64_t)g_ts[i].type;
}

int64_t aig_gguf_tensor_find(sl_u8 name) {
    if (!g_open) { return -1; }
    for (int64_t i = 0; i < g_nt; i++) {
        int64_t n = (int64_t)strlen(g_ts[i].name);
        if (n == name.len &&
                (n == 0 || memcmp(g_ts[i].name, name.data, (size_t)n) == 0)) {
            return i;
        }
    }
    return -1;
}

/* ---- linear algebra over quantised weights ------------------------------ */

/* Q8_0 quantisation of the activation vector: one scale per 32 values, plus
 * the block sum that Q4_K's min term needs. */
static int ensure_quant(int64_t cols) {
    if (cols <= g_qcap) { return 1; }
    int8_t *qx = (int8_t *)malloc((size_t)cols);
    float *dx = (float *)malloc((size_t)(cols / 32) * sizeof(float));
    int32_t *bs = (int32_t *)malloc((size_t)(cols / 32) * sizeof(int32_t));
    if (!qx || !dx || !bs) {
        free(qx); free(dx); free(bs);
        return 0;
    }
    free(g_qx); free(g_qdx); free(g_qsum);
    g_qx = qx; g_qdx = dx; g_qsum = bs; g_qcap = cols;
    return 1;
}

static void quantize_q8(const float *x, int64_t cols) {
    for (int64_t b = 0; b < cols / 32; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) { amax = a; }
        }
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        int32_t sum = 0;
        for (int i = 0; i < 32; i++) {
            int q = (int)roundf(xb[i] * id);
            if (q > 127) { q = 127; }
            if (q < -127) { q = -127; }
            g_qx[b * 32 + i] = (int8_t)q;
            sum += q;
        }
        g_qdx[b] = d;
        g_qsum[b] = sum;
    }
}

static float dot_f32_row(const float *w, const float *x, int64_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += w[i + 0] * x[i + 0];
        s1 += w[i + 1] * x[i + 1];
        s2 += w[i + 2] * x[i + 2];
        s3 += w[i + 3] * x[i + 3];
    }
    for (; i < n; i++) { s0 += w[i] * x[i]; }
    return (s0 + s1) + (s2 + s3);
}

static float dot_f16_row(const uint8_t *row, const float *x, int64_t n) {
    float s0 = 0.0f, s1 = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        uint16_t h = (uint16_t)(row[i * 2] | (row[i * 2 + 1] << 8));
        float v = f16_to_f32(h) * x[i];
        if (i & 1) { s1 += v; } else { s0 += v; }
    }
    return s0 + s1;
}

/* Q5_0 row: f16 d, 5-bit values (4 low bits in qs, the high bit in qh). */
static float dot_q5_0_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx) {
    float y = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD) && !defined(AIG_SCALAR_Q5)
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8x16_t nib = vdupq_n_u8(0x0F);
    const int8x16_t off16 = vdupq_n_s8(16);
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 22;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        const uint8_t *qs = p + 6;
        const int8_t *x = qx + b * 32;
        uint8x16_t qsv = vld1q_u8(qs);
        uint8x16_t lo = vandq_u8(qsv, nib);
        uint8x16_t hi = vshrq_n_u8(qsv, 4);
        uint8x16_t h0 = vcombine_u8(vld1_u8(g_qh_tab[p[2]]),
                                    vld1_u8(g_qh_tab[p[3]]));
        uint8x16_t h1 = vcombine_u8(vld1_u8(g_qh_tab[p[4]]),
                                    vld1_u8(g_qh_tab[p[5]]));
        int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, h0)), off16);
        int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(hi, h1)), off16);
        int32x4_t s = vdotq_s32(zero, v0, vld1q_s8(x));
        s = vdotq_s32(s, v1, vld1q_s8(x + 16));
        y += qdx[b] * d * (float)vaddvq_s32(s);
    }
#else
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 22;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        uint32_t qh = (uint32_t)p[2] | ((uint32_t)p[3] << 8) |
            ((uint32_t)p[4] << 16) | ((uint32_t)p[5] << 24);
        const uint8_t *qs = p + 6;
        int32_t sum = 0;
        for (int j = 0; j < 16; j++) {
            int xh0 = (int)(((qh >> j) << 4) & 0x10);
            int xh1 = (int)((qh >> (j + 12)) & 0x10);
            int q0 = (int)((qs[j] & 0x0F) | xh0) - 16;
            int q1 = (int)((qs[j] >> 4) | xh1) - 16;
            sum += q0 * (int)qx[b * 32 + j] +
                q1 * (int)qx[b * 32 + j + 16];
        }
        y += qdx[b] * d * (float)sum;
    }
#endif
    return y;
}

static float dot_q8_0_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx) {
    float y = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD) && !defined(AIG_SCALAR_Q8)
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 34;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        const int8_t *qs = (const int8_t *)(p + 2);
        const int8_t *x = qx + b * 32;
        int32x4_t s = vdotq_s32(zero, vld1q_s8(qs), vld1q_s8(x));
        s = vdotq_s32(s, vld1q_s8(qs + 16), vld1q_s8(x + 16));
        y += qdx[b] * d * (float)vaddvq_s32(s);
    }
#else
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 34;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        const int8_t *qs = (const int8_t *)(p + 2);
        int32_t sum = 0;
        for (int j = 0; j < 32; j++) {
            sum += (int)qs[j] * (int)qx[b * 32 + j];
        }
        y += qdx[b] * d * (float)sum;
    }
#endif
    return y;
}

/* Q4_K row: 256 values per super-block, 6-bit scales and mins, 4-bit values.
 * The value is d*sc*q - dmin*m, so the dot is d*sc*sum(q*qx) - dmin*m*sum(qx). */
static float dot_q4_K_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx, const int32_t *qsum) {
    float y = 0.0f;
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row + blk * 144;
        float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t *scales = b + 4;
        const uint8_t *q = b + 16;
        int64_t o = blk * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mm;
            int32_t s0 = 0, s1 = 0;
            get_scale_min_k4(is + 0, scales, &sc, &mm);
            for (int l = 0; l < 32; l++) {
                s0 += (int)(q[l] & 0x0F) * (int)qx[o + j + l];
            }
            int64_t g0 = (o + j) / 32;
            y += qdx[g0] * (d * (float)sc * (float)s0 -
                dmin * (float)mm * (float)qsum[g0]);

            get_scale_min_k4(is + 1, scales, &sc, &mm);
            for (int l = 0; l < 32; l++) {
                s1 += (int)(q[l] >> 4) * (int)qx[o + j + 32 + l];
            }
            int64_t g1 = (o + j + 32) / 32;
            y += qdx[g1] * (d * (float)sc * (float)s1 -
                dmin * (float)mm * (float)qsum[g1]);

            q += 32; is += 2;
        }
    }
    return y;
}

/* Q6_K row: 256 values, 4-bit lows plus 2-bit highs, 16 int8 scales, f16 d. */
static float dot_q6_K_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx) {
    float y = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD) && !defined(AIG_SCALAR_Q6)
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8x16_t nib = vdupq_n_u8(0x0F);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const int8x16_t off32 = vdupq_n_s8(32);
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row + blk * 210;
        const uint8_t *ql = b;
        const uint8_t *qh = b + 128;
        const int8_t *sc = (const int8_t *)(b + 192);
        float d = f16_to_f32((uint16_t)(b[208] | (b[209] << 8)));
        int64_t o = blk * 256;
        for (int half = 0; half < 2; half++) {
            const uint8_t *qlh = ql + half * 64;
            const uint8_t *qhh = qh + half * 32;
            const int8_t *sch = sc + half * 8;
            int64_t base = o + half * 128;
            int32_t isum[8];
            for (int h = 0; h < 2; h++) {
                int off = h * 16;
                uint8x16_t ql1 = vld1q_u8(qlh + off);
                uint8x16_t ql2 = vld1q_u8(qlh + 32 + off);
                uint8x16_t qhv = vld1q_u8(qhh + off);
                uint8x16_t a = vorrq_u8(vandq_u8(ql1, nib),
                    vandq_u8(vshlq_n_u8(qhv, 4), m30));
                uint8x16_t c = vorrq_u8(vandq_u8(ql2, nib),
                    vandq_u8(vshlq_n_u8(qhv, 2), m30));
                uint8x16_t e = vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qhv, m30));
                uint8x16_t f = vorrq_u8(vshrq_n_u8(ql2, 4),
                    vandq_u8(vshrq_n_u8(qhv, 2), m30));
                const int8_t *x = qx + base + off;
                isum[h + 0] = vaddvq_s32(vdotq_s32(zero,
                    vsubq_s8(vreinterpretq_s8_u8(a), off32), vld1q_s8(x)));
                isum[h + 2] = vaddvq_s32(vdotq_s32(zero,
                    vsubq_s8(vreinterpretq_s8_u8(c), off32), vld1q_s8(x + 32)));
                isum[h + 4] = vaddvq_s32(vdotq_s32(zero,
                    vsubq_s8(vreinterpretq_s8_u8(e), off32), vld1q_s8(x + 64)));
                isum[h + 6] = vaddvq_s32(vdotq_s32(zero,
                    vsubq_s8(vreinterpretq_s8_u8(f), off32), vld1q_s8(x + 96)));
            }
            for (int g = 0; g < 8; g++) {
                int64_t pos = base + g * 16;
                y += qdx[pos / 32] * d * (float)sch[g] * (float)isum[g];
            }
        }
    }
#else
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row + blk * 210;
        const uint8_t *ql = b;
        const uint8_t *qh = b + 128;
        const int8_t *sc = (const int8_t *)(b + 192);
        float d = f16_to_f32((uint16_t)(b[208] | (b[209] << 8)));
        int64_t o = blk * 256;
        for (int half = 0; half < 2; half++) {
            const uint8_t *qlh = ql + half * 64;
            const uint8_t *qhh = qh + half * 32;
            const int8_t *sch = sc + half * 8;
            int64_t base = o + half * 128;
            int32_t isum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int l = 0; l < 32; l++) {
                int g = l / 16;
                int q1 = (int)((qlh[l + 0] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((qlh[l + 0] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                isum[g + 0] += q1 * (int)qx[base + l];
                isum[g + 2] += q2 * (int)qx[base + 32 + l];
                isum[g + 4] += q3 * (int)qx[base + 64 + l];
                isum[g + 6] += q4 * (int)qx[base + 96 + l];
            }
            for (int g = 0; g < 8; g++) {
                int64_t pos = base + g * 16;
                y += qdx[pos / 32] * d * (float)sch[g] * (float)isum[g];
            }
        }
    }
#endif
    return y;
}

/* TQ1_0 row: ternary weights, so the dot is a signed sum of the q8 activation
 * per 32-value group. The groups follow the dequantiser's expansion order, so
 * the eight groups of a super-block are addressed in that order too. */
static float dot_tq1_0_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx) {
    static const uint16_t pow3[5] = {1, 3, 9, 27, 81};
    float y = 0.0f;
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *p = row + blk * 54;
        const uint8_t *qh = p + 48;
        float d = f16_to_f32((uint16_t)(p[52] | (p[53] << 8)));
        const int8_t *x = qx + blk * 256;
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        /* five 32-value planes: the first 32 qs bytes */
        for (int n = 0; n < 5; n++) {
            int32_t s = 0;
            for (int m = 0; m < 32; m++) {
                int xi = ((uint16_t)(uint8_t)(p[m] * pow3[n]) * 3) >> 8;
                s += (xi - 1) * (int)x[n * 32 + m];
            }
            acc[n] += s;
        }
        /* five 16-value planes: the last 16 qs bytes, two planes per group */
        for (int n = 0; n < 5; n++) {
            int32_t s = 0;
            for (int m = 0; m < 16; m++) {
                int xi = ((uint16_t)(uint8_t)(p[32 + m] * pow3[n]) * 3) >> 8;
                s += (xi - 1) * (int)x[160 + n * 16 + m];
            }
            acc[5 + n / 2] += s;
        }
        /* the last 16 values, four per qh byte, all in the eighth group */
        for (int n = 0; n < 4; n++) {
            for (int j = 0; j < 4; j++) {
                int xi = ((uint16_t)(uint8_t)(qh[j] * pow3[n]) * 3) >> 8;
                acc[7] += (xi - 1) * (int)x[240 + n * 4 + j];
            }
        }
        for (int g = 0; g < 8; g++) {
            y += d * qdx[blk * 8 + g] * (float)acc[g];
        }
    }
    return y;
}

/* TQ2_0 row: 2-bit ternary, four 32-value groups per 32 qs bytes. */
static float dot_tq2_0_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx) {
    float y = 0.0f;
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *p = row + blk * 66;
        float d = f16_to_f32((uint16_t)(p[64] | (p[65] << 8)));
        const int8_t *x = qx + blk * 256;
        int32_t acc[8];
        for (int g = 0; g < 8; g++) { acc[g] = 0; }
        for (int j = 0; j < 64; j += 32) {
            int g0 = (j / 32) * 4;
            for (int l = 0; l < 4; l++) {
                const int8_t *xg = x + g0 * 32 + l * 32;
                int32_t s = 0;
                for (int m = 0; m < 32; m++) {
                    int q = (p[j + m] >> (2 * l)) & 3;
                    s += (q - 1) * (int)xg[m];
                }
                acc[g0 + l] += s;
            }
        }
        for (int g = 0; g < 8; g++) {
            y += d * qdx[blk * 8 + g] * (float)acc[g];
        }
    }
    return y;
}

/* I2_S row: 128 weights per block (32 bytes), so one block spans four
 * activation groups of 32.
 * The ternary value needs no scale, only the activation group scale. */
static float dot_i2_s_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx) {
    float y = 0.0f;
    for (int64_t b = 0; b < cols / 128; b++) {
        const uint8_t *qs = row + b * 32;
        const int8_t *x = qx + b * 128;
        const float *dx = qdx + b * 4;
        int32_t acc[4];
        for (int g = 0; g < 4; g++) { acc[g] = 0; }
        for (int j = 0; j < 32; j++) {
            const uint8_t byte = qs[j];
            acc[0] += (int)(((byte >> 6) & 3) - 1) * (int)x[j];
            acc[1] += (int)(((byte >> 4) & 3) - 1) * (int)x[j + 32];
            acc[2] += (int)(((byte >> 2) & 3) - 1) * (int)x[j + 64];
            acc[3] += (int)((byte & 3) - 1) * (int)x[j + 96];
        }
        for (int g = 0; g < 4; g++) { y += (float)acc[g] * dx[g]; }
    }
    return y;
}

/* Q4_0 row: 32 values, 4-bit q in 0..15 minus 8. The dot needs the block sum
 * of the activation for the constant term. */
static float dot_q4_0_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx, const int32_t *qsum) {
    float y = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD) && !defined(AIG_SCALAR_Q4)
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8x16_t nib = vdupq_n_u8(0x0F);
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 18;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        uint8x16_t qsv = vld1q_u8(p + 2);
        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(qsv, nib));
        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(qsv, 4));
        int32x4_t s = vdotq_s32(zero, lo, vld1q_s8(qx + b * 32));
        s = vdotq_s32(s, hi, vld1q_s8(qx + b * 32 + 16));
        y += qdx[b] * d * (float)(vaddvq_s32(s) - 8 * qsum[b]);
    }
#else
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 18;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            s += ((int)(p[2 + j] & 0x0F) - 8) * (int)qx[b * 32 + j];
            s += ((int)(p[2 + j] >> 4) - 8) * (int)qx[b * 32 + j + 16];
        }
        y += qdx[b] * d * (float)s;
    }
#endif
    return y;
}

/* Q4_1 row: 4-bit q plus a per-block min, so the dot gains m * sum(x). */
static float dot_q4_1_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx, const int32_t *qsum) {
    float y = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD) && !defined(AIG_SCALAR_Q4)
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8x16_t nib = vdupq_n_u8(0x0F);
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 20;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        float m = f16_to_f32((uint16_t)(p[2] | (p[3] << 8)));
        uint8x16_t qsv = vld1q_u8(p + 4);
        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(qsv, nib));
        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(qsv, 4));
        int32x4_t s = vdotq_s32(zero, lo, vld1q_s8(qx + b * 32));
        s = vdotq_s32(s, hi, vld1q_s8(qx + b * 32 + 16));
        y += qdx[b] * (d * (float)vaddvq_s32(s) + m * (float)qsum[b]);
    }
#else
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 20;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        float m = f16_to_f32((uint16_t)(p[2] | (p[3] << 8)));
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            s += (int)(p[4 + j] & 0x0F) * (int)qx[b * 32 + j];
            s += (int)(p[4 + j] >> 4) * (int)qx[b * 32 + j + 16];
        }
        y += qdx[b] * (d * (float)s + m * (float)qsum[b]);
    }
#endif
    return y;
}

/* Q5_1 row: 5-bit q plus a per-block min. */
static float dot_q5_1_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx, const int32_t *qsum) {
    float y = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD) && !defined(AIG_SCALAR_Q5)
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8x16_t nib = vdupq_n_u8(0x0F);
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 24;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        float m = f16_to_f32((uint16_t)(p[2] | (p[3] << 8)));
        uint8x16_t qsv = vld1q_u8(p + 8);
        uint8x16_t lo = vandq_u8(qsv, nib);
        uint8x16_t hi = vshrq_n_u8(qsv, 4);
        uint8x16_t h0 = vcombine_u8(vld1_u8(g_qh_tab[p[4]]),
                                    vld1_u8(g_qh_tab[p[5]]));
        uint8x16_t h1 = vcombine_u8(vld1_u8(g_qh_tab[p[6]]),
                                    vld1_u8(g_qh_tab[p[7]]));
        int8x16_t v0 = vreinterpretq_s8_u8(vorrq_u8(lo, h0));
        int8x16_t v1 = vreinterpretq_s8_u8(vorrq_u8(hi, h1));
        int32x4_t s = vdotq_s32(zero, v0, vld1q_s8(qx + b * 32));
        s = vdotq_s32(s, v1, vld1q_s8(qx + b * 32 + 16));
        y += qdx[b] * (d * (float)vaddvq_s32(s) + m * (float)qsum[b]);
    }
#else
    for (int64_t b = 0; b < cols / 32; b++) {
        const uint8_t *p = row + b * 24;
        float d = f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
        float m = f16_to_f32((uint16_t)(p[2] | (p[3] << 8)));
        uint32_t qh = (uint32_t)p[4] | ((uint32_t)p[5] << 8) |
            ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(p[8 + j] & 0x0F) |
                (int)(((qh >> j) << 4) & 0x10);
            int q1 = (int)(p[8 + j] >> 4) |
                (int)((qh >> (j + 12)) & 0x10);
            s += q0 * (int)qx[b * 32 + j];
            s += q1 * (int)qx[b * 32 + j + 16];
        }
        y += qdx[b] * (d * (float)s + m * (float)qsum[b]);
    }
#endif
    return y;
}

/* Q2_K row: 256 values, 2-bit quants, a 4-bit scale and min per 16 values.
 * Two 16-value sub-blocks share one Q8_0 activation block, so their sums are
 * taken here rather than read from the per-32 table. */
static float dot_q2_K_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx) {
    float y = 0.0f;
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row + blk * 84;
        const uint8_t *scales = b;
        const uint8_t *q = b + 16;
        float d    = f16_to_f32((uint16_t)(b[80] | (b[81] << 8)));
        float dmin = f16_to_f32((uint16_t)(b[82] | (b[83] << 8)));
        int64_t o = blk * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int64_t pos = o + n + j * 32;
                int64_t g = pos / 32;
                uint8_t sc = scales[is++];
                float dl0 = d * (float)(sc & 0x0F);
                float ml0 = dmin * (float)(sc >> 4);
                int32_t s0 = 0, sum0 = 0;
                for (int l = 0; l < 16; l++) {
                    int qv = (q[l] >> shift) & 3;
                    s0 += qv * (int)qx[pos + l];
                    sum0 += (int)qx[pos + l];
                }
                sc = scales[is++];
                float dl1 = d * (float)(sc & 0x0F);
                float ml1 = dmin * (float)(sc >> 4);
                int32_t s1 = 0, sum1 = 0;
                for (int l = 0; l < 16; l++) {
                    int qv = (q[l + 16] >> shift) & 3;
                    s1 += qv * (int)qx[pos + 16 + l];
                    sum1 += (int)qx[pos + 16 + l];
                }
                y += qdx[g] * (dl0 * (float)s0 - ml0 * (float)sum0 +
                    dl1 * (float)s1 - ml1 * (float)sum1);
                shift += 2;
            }
            q += 32;
        }
    }
    return y;
}

/* Q3_K row: 256 values, 2-bit quants with a high bit in hmask, one signed
 * 6-bit scale per 16 values and a super-block d. */
static float dot_q3_K_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx) {
    float y = 0.0f;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    const int8_t *scales = (const int8_t *)aux;
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row + blk * 110;
        const uint8_t *q = b + 32;
        const uint8_t *hm = b;
        float d_all = f16_to_f32((uint16_t)(b[108] | (b[109] << 8)));
        uint8_t m = 1;
        memcpy(aux, b + 96, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int64_t o = blk * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int64_t pos = o + n + j * 32;
                int64_t g = pos / 32;
                float dl0 = d_all * (float)(scales[is++] - 32);
                int32_t s0 = 0;
                for (int l = 0; l < 16; l++) {
                    int qv = (int)((q[l] >> shift) & 3) -
                        ((hm[l] & m) ? 0 : 4);
                    s0 += qv * (int)qx[pos + l];
                }
                float dl1 = d_all * (float)(scales[is++] - 32);
                int32_t s1 = 0;
                for (int l = 0; l < 16; l++) {
                    int qv = (int)((q[l + 16] >> shift) & 3) -
                        ((hm[l + 16] & m) ? 0 : 4);
                    s1 += qv * (int)qx[pos + 16 + l];
                }
                y += qdx[g] * (dl0 * (float)s0 + dl1 * (float)s1);
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
    return y;
}

/* Q5_K row: 256 values, 5-bit quants (high bit in qh), 6-bit scale and min per
 * 32 values. */
static float dot_q5_K_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx, const int32_t *qsum) {
    float y = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD) && !defined(AIG_SCALAR_Q5)
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8x16_t nib = vdupq_n_u8(0x0F);
    const uint8x16_t sixteen = vdupq_n_u8(0x10);
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row + blk * 176;
        float d    = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t *scales = b + 4;
        const uint8_t *qh = b + 16;
        const uint8_t *ql = b + 48;
        int64_t o = blk * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mm;
            get_scale_min_k4(is + 0, scales, &sc, &mm);
            float d1 = d * (float)sc, m1 = dmin * (float)mm;
            get_scale_min_k4(is + 1, scales, &sc, &mm);
            float d2 = d * (float)sc, m2 = dmin * (float)mm;
            int64_t g0 = (o + j) / 32;
            int64_t g1 = g0 + 1;

            uint8x16_t qlv0 = vld1q_u8(ql);
            uint8x16_t qhv0 = vld1q_u8(qh);
            uint8x16_t hi0 = vandq_u8(vtstq_u8(qhv0, vdupq_n_u8(u1)), sixteen);
            int8x16_t v0 = vreinterpretq_s8_u8(
                vorrq_u8(vandq_u8(qlv0, nib), hi0));
            int8x16_t v1 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(vld1q_u8(ql + 16), nib),
                vandq_u8(vtstq_u8(vld1q_u8(qh + 16), vdupq_n_u8(u1)),
                    sixteen)));
            int32x4_t s0 = vdotq_s32(zero, v0, vld1q_s8(qx + g0 * 32));
            s0 = vdotq_s32(s0, v1, vld1q_s8(qx + g0 * 32 + 16));
            y += qdx[g0] * (d1 * (float)vaddvq_s32(s0) -
                m1 * (float)qsum[g0]);

            uint8x16_t qlv1 = vld1q_u8(ql);
            uint8x16_t hi1 = vandq_u8(vtstq_u8(qhv0, vdupq_n_u8(u2)), sixteen);
            int8x16_t w0 = vreinterpretq_s8_u8(
                vorrq_u8(vshrq_n_u8(qlv1, 4), hi1));
            int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(vld1q_u8(ql + 16), 4),
                vandq_u8(vtstq_u8(vld1q_u8(qh + 16), vdupq_n_u8(u2)),
                    sixteen)));
            int32x4_t s1 = vdotq_s32(zero, w0, vld1q_s8(qx + g1 * 32));
            s1 = vdotq_s32(s1, w1, vld1q_s8(qx + g1 * 32 + 16));
            y += qdx[g1] * (d2 * (float)vaddvq_s32(s1) -
                m2 * (float)qsum[g1]);

            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
#else
    for (int64_t blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row + blk * 176;
        float d    = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t *scales = b + 4;
        const uint8_t *qh = b + 16;
        const uint8_t *ql = b + 48;
        int64_t o = blk * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mm;
            get_scale_min_k4(is + 0, scales, &sc, &mm);
            float d1 = d * (float)sc, m1 = dmin * (float)mm;
            get_scale_min_k4(is + 1, scales, &sc, &mm);
            float d2 = d * (float)sc, m2 = dmin * (float)mm;
            int64_t g0 = (o + j) / 32;
            int64_t g1 = g0 + 1;
            int32_t s0 = 0, s1 = 0;
            for (int l = 0; l < 32; l++) {
                int q = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                s0 += q * (int)qx[g0 * 32 + l];
                q = (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                s1 += q * (int)qx[g1 * 32 + l];
            }
            y += qdx[g0] * (d1 * (float)s0 - m1 * (float)qsum[g0]);
            y += qdx[g1] * (d2 * (float)s1 - m2 * (float)qsum[g1]);
            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
#endif
    return y;
}

/* Validate a projection against the ABI: the activation width is the tensor's
 * first dimension, the destination length its row count, and the optional bias
 * is f32 with one value per row. */
static int64_t lin_check(int64_t h, int64_t bh, int64_t cols, int64_t dst_len,
        const Tensor **out_t, const float **out_bias, int64_t *out_rows) {
    if (!g_open || h < 0 || h >= g_nt) { return err("linear: bad tensor"); }
    const Tensor *t = &g_ts[h];
    if (t->nd < 1 || t->nd > 2) { return err("linear: rank"); }
    if ((int64_t)t->dims[0] != cols) { return err("linear: bad shape"); }
    int64_t rows = t->nd == 2 ? (int64_t)t->dims[1] : 1;
    if (dst_len != rows) { return err("linear: bad shape"); }
    const float *bias = NULL;
    if (bh >= 0) {
        if (bh >= g_nt) { return err("linear: bad bias"); }
        const Tensor *bt = &g_ts[bh];
        if (bt->type != GGUF_F32 || bt->ne != rows) {
            return err("linear: bias must be f32 and match the rows");
        }
        bias = (const float *)bt->data;
    }
    *out_t = t; *out_bias = bias; *out_rows = rows;
    return 0;
}

/* The CPU kernel for one projection: quantise the activation once, then one
 * dot per output row. */
static int64_t linear_cpu(const Tensor *t, const float *bias, int64_t cols,
        int64_t rows, const float *x, float *dst) {
    int64_t rb = row_bytes(t->type, cols);
    if (rb < 0) { return err("linear: unsupported type or width"); }

    if (t->type != GGUF_F32 && t->type != GGUF_F16) {
        if (!ensure_quant(cols)) { return err("linear: out of memory"); }
        quantize_q8(x, cols);
    }

    const uint8_t *wbase = t->data;
    const float *xp = x;
    float *out = dst;
    uint32_t type = t->type;
    AIG_PARALLEL(rows, rows * cols, r, {
        const uint8_t *row = wbase + (size_t)r * rb;
        float s;
        switch (type) {
            case GGUF_F32: s = dot_f32_row((const float *)row, xp, cols); break;
            case GGUF_F16: s = dot_f16_row(row, xp, cols); break;
            case GGUF_Q4_0: s = dot_q4_0_row(row, cols, g_qx, g_qdx, g_qsum); break;
            case GGUF_Q4_1: s = dot_q4_1_row(row, cols, g_qx, g_qdx, g_qsum); break;
            case GGUF_Q5_0: s = dot_q5_0_row(row, cols, g_qx, g_qdx); break;
            case GGUF_Q5_1: s = dot_q5_1_row(row, cols, g_qx, g_qdx, g_qsum); break;
            case GGUF_Q8_0: s = dot_q8_0_row(row, cols, g_qx, g_qdx); break;
            case GGUF_Q2_K: s = dot_q2_K_row(row, cols, g_qx, g_qdx); break;
            case GGUF_Q3_K: s = dot_q3_K_row(row, cols, g_qx, g_qdx); break;
            case GGUF_Q4_K: s = dot_q4_K_row(row, cols, g_qx, g_qdx, g_qsum); break;
            case GGUF_Q5_K: s = dot_q5_K_row(row, cols, g_qx, g_qdx, g_qsum); break;
            case GGUF_Q6_K: s = dot_q6_K_row(row, cols, g_qx, g_qdx); break;
            case GGUF_TQ1_0: s = dot_tq1_0_row(row, cols, g_qx, g_qdx); break;
            case GGUF_TQ2_0: s = dot_tq2_0_row(row, cols, g_qx, g_qdx); break;
            case GGUF_I2_S:  s = dot_i2_s_row(row, cols, g_qx, g_qdx); break;
            default: s = 0.0f; break;
        }
        out[r] = s + (bias ? bias[r] : 0.0f);
    });
    return 0;
}

/* A group of projections that share one activation. The GPU runs the whole
 * group in one command buffer -- the round trip, not the dots, is what makes a
 * per-projection submission slow -- and any miss falls back to the CPU for the
 * whole group so a half-built command buffer is never observed. */
static int64_t linear_group(int n, const int64_t *hs, const int64_t *bs,
        sl_f32 x, const sl_f32 *dsts) {
    const Tensor *ts[4];
    const float *biases[4];
    int64_t rows[4];
    for (int i = 0; i < n; i++) {
        if (!g_open || hs[i] < 0 || hs[i] >= g_nt) {
            return err("linear: bad tensor");
        }
        if (x.len != (int64_t)g_ts[hs[i]].dims[0]) {
            return err("linear: bad shape");
        }
        if (lin_check(hs[i], bs[i], x.len, dsts[i].len,
                      &ts[i], &biases[i], &rows[i]) != 0) {
            return -1;
        }
    }

#if defined(__APPLE__)
    const void *ws[4];
    uint32_t types[4];
    int64_t rbs[4];
    float *outs[4];
    int ok = 1;
    for (int i = 0; i < n; i++) {
        rbs[i] = row_bytes(ts[i]->type, x.len);
        if (rbs[i] < 0) { ok = 0; break; }
        ws[i] = ts[i]->data;
        types[i] = ts[i]->type;
        outs[i] = dsts[i].data;
    }
    if (ok && aig_metal_ready() &&
            aig_metal_linear_multi(n, ws, types, rbs, rows, x.len,
                                   x.data, outs)) {
        for (int i = 0; i < n; i++) {
            if (biases[i] != NULL) {
                for (int64_t r = 0; r < rows[i]; r++) {
                    outs[i][r] += biases[i][r];
                }
            }
        }
        return 0;
    }
#else
    (void)n;
#endif

    for (int i = 0; i < n; i++) {
        if (linear_cpu(ts[i], biases[i], x.len, rows[i], x.data,
                       dsts[i].data) != 0) {
            return -1;
        }
    }
    return 0;
}

int64_t aig_gguf_linear(int64_t h, int64_t bh, sl_f32 x, sl_f32 dst) {
    int64_t hs[1] = { h }, bs[1] = { bh };
    sl_f32 ds[1] = { dst };
    return linear_group(1, hs, bs, x, ds);
}

int64_t aig_gguf_linear2(int64_t h0, int64_t b0, int64_t h1, int64_t b1,
        sl_f32 x, sl_f32 d0, sl_f32 d1) {
    int64_t hs[2] = { h0, h1 }, bs[2] = { b0, b1 };
    sl_f32 ds[2] = { d0, d1 };
    return linear_group(2, hs, bs, x, ds);
}

int64_t aig_gguf_linear3(int64_t h0, int64_t b0, int64_t h1, int64_t b1,
        int64_t h2, int64_t b2, sl_f32 x, sl_f32 d0, sl_f32 d1, sl_f32 d2) {
    int64_t hs[3] = { h0, h1, h2 }, bs[3] = { b0, b1, b2 };
    sl_f32 ds[3] = { d0, d1, d2 };
    return linear_group(3, hs, bs, x, ds);
}

/* ---- GPU-resident token ------------------------------------------------- *
 * The Goose forward calls these instead of the per-projection path when the
 * GPU is on. A handle is a float offset into the Metal workspace; the weights
 * stay GGUF tensor handles. Everything is encoded into one command buffer and
 * waited on in aig_gguf_gpu_end. */
#if defined(__APPLE__)

int64_t aig_gguf_gpu_available(void) { return aig_metal_ready(); }
int64_t aig_gguf_gpu_debug(void) {
    return getenv("AIG_GPU_DEBUG") != NULL ? 1 : 0;
}
int64_t aig_gguf_gpu_begin(void) { return aig_metal_gpu_begin(); }
int64_t aig_gguf_gpu_end(void) { return aig_metal_gpu_end(); }
int64_t aig_gguf_gpu_ws(int64_t n_floats) {
    return aig_metal_ws_alloc(n_floats);
}
int64_t aig_gguf_gpu_write(int64_t dst, sl_f32 src) {
    float *p = (float *)aig_metal_ws_ptr(dst);
    if (p == NULL || src.len < 0) { return err("gpu: bad workspace handle"); }
    memcpy(p, src.data, (size_t)src.len * 4);
    return 0;
}
int64_t aig_gguf_gpu_read(int64_t src, sl_f32 dst) {
    const float *p = (const float *)aig_metal_ws_ptr(src);
    if (p == NULL || dst.len < 0) { return err("gpu: bad workspace handle"); }
    memcpy(dst.data, p, (size_t)dst.len * 4);
    return 0;
}
int64_t aig_gguf_gpu_kv_new(int64_t n_layer, int64_t ctx, int64_t kv_dim,
        int64_t n_kv) {
    return aig_metal_gpu_kv_new(n_layer, ctx, kv_dim, n_kv);
}
int64_t aig_gguf_gpu_kv_reset(int64_t kv) {
    return aig_metal_gpu_kv_reset(kv);
}

/* A norm scale is an f32 tensor in the file; the GPU uploads and caches it. */
int64_t aig_gguf_gpu_norm(int64_t src, int64_t w, int64_t dst, int64_t n,
        double eps) {
    if (src < 0 || dst < 0 || n <= 0) { return err("gpu_norm: bad shape"); }
    const float *wp = NULL;
    if (w >= 0) {
        if (w >= g_nt) { return err("gpu_norm: bad tensor"); }
        const Tensor *t = &g_ts[w];
        if (t->type != GGUF_F32) { return err("gpu_norm: weight must be f32"); }
        wp = (const float *)t->data;
    }
    if (!aig_metal_gpu_norm(wp, src, dst, n, (float)eps)) {
        return err("gpu_norm: encoding failed");
    }
    return 0;
}

static int64_t gpu_linear_one(int64_t h, int64_t bh, int64_t src, int64_t dst,
        const Tensor **out_t, int64_t *out_cols, int64_t *out_rows,
        const float **out_bias, int64_t *out_rb) {
    (void)src; (void)dst;
    if (!g_open || h < 0 || h >= g_nt) { return err("gpu_linear: bad tensor"); }
    const Tensor *t = &g_ts[h];
    if (t->nd < 1 || t->nd > 2) { return err("gpu_linear: rank"); }
    int64_t rows = t->nd == 2 ? (int64_t)t->dims[1] : 1;
    const float *bias = NULL;
    if (bh >= 0) {
        if (bh >= g_nt) { return err("gpu_linear: bad bias"); }
        const Tensor *bt = &g_ts[bh];
        if (bt->type != GGUF_F32 || bt->ne != rows) {
            return err("gpu_linear: bias must be f32 and match the rows");
        }
        bias = (const float *)bt->data;
    }
    int64_t cols = (int64_t)t->dims[0];
    int64_t rb = row_bytes(t->type, cols);
    if (rb < 0) { return err("gpu_linear: unsupported type or width"); }
    *out_t = t; *out_cols = cols; *out_rows = rows; *out_bias = bias;
    *out_rb = rb;
    return 0;
}

int64_t aig_gguf_gpu_linear(int64_t h, int64_t bh, int64_t src, int64_t dst) {
    const Tensor *t; int64_t cols, rows, rb; const float *bias;
    if (gpu_linear_one(h, bh, src, dst, &t, &cols, &rows, &bias, &rb) != 0) {
        return -1;
    }
    if (!aig_metal_gpu_linear(t->data, t->type, rb, cols, rows, bias,
                              src, dst)) {
        return err("gpu_linear: encoding failed");
    }
    return 0;
}

/* dst += W*src, with the residual add folded into the GEMV. */
int64_t aig_gguf_gpu_linear_acc(int64_t h, int64_t src, int64_t dst,
        int64_t res) {
    const Tensor *t; int64_t cols, rows, rb; const float *bias;
    if (gpu_linear_one(h, -1, src, dst, &t, &cols, &rows, &bias, &rb) != 0) {
        return -1;
    }
    if (!aig_metal_gpu_linear_acc(t->data, t->type, rb, cols, rows, src, dst,
                                  res)) {
        return err("gpu_linear_acc: encoding failed");
    }
    return 0;
}

int64_t aig_gguf_gpu_linear2(int64_t h0, int64_t b0, int64_t h1, int64_t b1,
        int64_t src, int64_t d0, int64_t d1) {
    int64_t hs[2] = { h0, h1 }, bs[2] = { b0, b1 };
    int64_t ds[2] = { d0, d1 };
    for (int i = 0; i < 2; i++) {
        const Tensor *t; int64_t cols, rows, rb; const float *bias;
        if (gpu_linear_one(hs[i], bs[i], src, ds[i], &t, &cols, &rows, &bias,
                           &rb) != 0) {
            return -1;
        }
        if (!aig_metal_gpu_linear(t->data, t->type, rb, cols, rows, bias,
                                  src, ds[i])) {
            return err("gpu_linear2: encoding failed");
        }
    }
    return 0;
}

int64_t aig_gguf_gpu_linear3(int64_t h0, int64_t b0, int64_t h1, int64_t b1,
        int64_t h2, int64_t b2, int64_t src, int64_t d0, int64_t d1,
        int64_t d2) {
    int64_t hs[3] = { h0, h1, h2 }, bs[3] = { b0, b1, b2 };
    int64_t ds[3] = { d0, d1, d2 };
    for (int i = 0; i < 3; i++) {
        const Tensor *t; int64_t cols, rows, rb; const float *bias;
        if (gpu_linear_one(hs[i], bs[i], src, ds[i], &t, &cols, &rows, &bias,
                           &rb) != 0) {
            return -1;
        }
        if (!aig_metal_gpu_linear(t->data, t->type, rb, cols, rows, bias,
                                  src, ds[i])) {
            return err("gpu_linear3: encoding failed");
        }
    }
    return 0;
}

int64_t aig_gguf_gpu_rope(int64_t x, int64_t heads, int64_t hd, int64_t cosh,
        int64_t sinh, double scale) {
    if (!aig_metal_gpu_rope(x, heads, hd, cosh, sinh, (float)scale)) {
        return err("gpu_rope: encoding failed");
    }
    return 0;
}

int64_t aig_gguf_gpu_attn(int64_t kv, int64_t layer, int64_t q, int64_t k,
        int64_t v, int64_t out, int64_t scores, int64_t pos, int64_t nh,
        int64_t nkv, int64_t hd) {
    if (!aig_metal_gpu_attn(kv, layer, q, k, v, out, scores, pos, nh, nkv,
                            hd)) {
        return err("gpu_attn: encoding failed");
    }
    return 0;
}

int64_t aig_gguf_gpu_silu_mul(int64_t g, int64_t u, int64_t n) {
    if (!aig_metal_gpu_silu_mul(g, u, n)) {
        return err("gpu_silu: encoding failed");
    }
    return 0;
}

int64_t aig_gguf_gpu_add(int64_t a, int64_t b, int64_t n) {
    if (!aig_metal_gpu_add(a, b, n)) {
        return err("gpu_add: encoding failed");
    }
    return 0;
}

int64_t aig_gguf_gpu_embed(int64_t h, int64_t token, int64_t dst) {
    if (!g_open || h < 0 || h >= g_nt) { return err("gpu_embed: bad tensor"); }
    const Tensor *t = &g_ts[h];
    if (t->nd != 2) { return err("gpu_embed: not a matrix"); }
    int64_t cols = (int64_t)t->dims[0];
    int64_t rows = (int64_t)t->dims[1];
    if (token < 0 || token >= rows) { return err("gpu_embed: bad token"); }
    float *p = (float *)aig_metal_ws_ptr(dst);
    if (p == NULL) { return err("gpu_embed: bad handle"); }
    if (!dequant_row(t, token, p, cols)) {
        return err("gpu_embed: cannot dequantise the row");
    }
    return 0;
}

#else

int64_t aig_gguf_gpu_available(void) { return 0; }
int64_t aig_gguf_gpu_debug(void) { return 0; }
int64_t aig_gguf_gpu_begin(void) { return 0; }
int64_t aig_gguf_gpu_end(void) { return 0; }
int64_t aig_gguf_gpu_ws(int64_t n) { (void)n; return -1; }
int64_t aig_gguf_gpu_write(int64_t d, sl_f32 s) { (void)d; (void)s; return -1; }
int64_t aig_gguf_gpu_read(int64_t s, sl_f32 d) { (void)s; (void)d; return -1; }
int64_t aig_gguf_gpu_kv_new(int64_t a, int64_t b, int64_t c, int64_t d) {
    (void)a; (void)b; (void)c; (void)d; return -1;
}
int64_t aig_gguf_gpu_kv_reset(int64_t kv) { (void)kv; return -1; }
int64_t aig_gguf_gpu_norm(int64_t s, int64_t w, int64_t d, int64_t n,
        double e) { (void)s; (void)w; (void)d; (void)n; (void)e; return -1; }
int64_t aig_gguf_gpu_linear(int64_t h, int64_t b, int64_t s, int64_t d) {
    (void)h; (void)b; (void)s; (void)d; return -1;
}
int64_t aig_gguf_gpu_linear_acc(int64_t h, int64_t s, int64_t d, int64_t r) {
    (void)h; (void)s; (void)d; (void)r; return -1;
}
int64_t aig_gguf_gpu_linear2(int64_t a, int64_t b, int64_t c, int64_t d,
        int64_t e, int64_t f, int64_t g) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; return -1;
}
int64_t aig_gguf_gpu_linear3(int64_t a, int64_t b, int64_t c, int64_t d,
        int64_t e, int64_t f, int64_t g, int64_t h, int64_t i, int64_t j) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
    (void)i; (void)j; return -1;
}
int64_t aig_gguf_gpu_rope(int64_t x, int64_t h, int64_t hd, int64_t c,
        int64_t s, double sc) {
    (void)x; (void)h; (void)hd; (void)c; (void)s; (void)sc; return -1;
}
int64_t aig_gguf_gpu_attn(int64_t kv, int64_t l, int64_t q, int64_t k,
        int64_t v, int64_t o, int64_t sc, int64_t p, int64_t nh, int64_t nkv,
        int64_t hd) {
    (void)kv; (void)l; (void)q; (void)k; (void)v; (void)o; (void)sc;
    (void)p; (void)nh; (void)nkv; (void)hd; return -1;
}
int64_t aig_gguf_gpu_silu_mul(int64_t g, int64_t u, int64_t n) {
    (void)g; (void)u; (void)n; return -1;
}
int64_t aig_gguf_gpu_add(int64_t a, int64_t b, int64_t n) {
    (void)a; (void)b; (void)n; return -1;
}
int64_t aig_gguf_gpu_embed(int64_t h, int64_t t, int64_t d) {
    (void)h; (void)t; (void)d; return -1;
}

#endif

/* ---- batch quantisation and batched linear ----------------------------- */

static int8_t  *g_qx_b;    /* [g_qcap_b]      quantised activations, one row per token */
static float   *g_qdx_b;   /* [g_qcap_b / 32] per-token scales */
static int32_t *g_qsum_b;  /* [g_qcap_b / 32] per-token block sums (for Q4_K) */
static int64_t  g_qcap_b;

static int ensure_batch(int64_t batch, int64_t cols) {
    int64_t need = batch * cols;
    if (need <= g_qcap_b) { return 1; }
    int8_t *qx = (int8_t *)malloc((size_t)need);
    float *dx = (float *)malloc((size_t)(need / 32) * sizeof(float));
    int32_t *bs = (int32_t *)malloc((size_t)(need / 32) * sizeof(int32_t));
    if (!qx || !dx || !bs) {
        free(qx); free(dx); free(bs);
        return 0;
    }
    free(g_qx_b); free(g_qdx_b); free(g_qsum_b);
    g_qx_b = qx; g_qdx_b = dx; g_qsum_b = bs; g_qcap_b = need;
    return 1;
}

static void quantize_q8_batch(const float *x, int64_t batch, int64_t stride,
        int64_t cols) {
    for (int64_t t = 0; t < batch; t++) {
        const float *row = x + t * stride;
        int8_t *qx_row = g_qx_b + t * cols;
        float *qdx_row = g_qdx_b + t * (cols / 32);
        int32_t *qsum_row = g_qsum_b + t * (cols / 32);
        for (int64_t b = 0; b < cols / 32; b++) {
            const float *xb = row + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(xb[i]);
                if (a > amax) { amax = a; }
            }
            float d = amax / 127.0f;
            float id = d > 0.0f ? 1.0f / d : 0.0f;
            int32_t sum = 0;
            for (int i = 0; i < 32; i++) {
                int q = (int)roundf(xb[i] * id);
                if (q > 127) { q = 127; }
                if (q < -127) { q = -127; }
                qx_row[b * 32 + i] = (int8_t)q;
                sum += q;
            }
            qdx_row[b] = d;
            qsum_row[b] = sum;
        }
    }
}

int64_t aig_gguf_linear_batch(int64_t h, int64_t bh, sl_f32 x,
        int64_t batch, int64_t x_stride, sl_f32 dst, int64_t dst_stride) {
    if (!g_open || h < 0 || h >= g_nt) { return err("linear_batch: bad tensor"); }
    if (batch <= 0) { return err("linear_batch: batch must be positive"); }
    const Tensor *t = &g_ts[h];
    if (t->nd < 1 || t->nd > 2) { return err("linear_batch: rank"); }
    int64_t cols = (int64_t)t->dims[0];
    int64_t rows = t->nd == 2 ? (int64_t)t->dims[1] : 1;
    int64_t rb = row_bytes(t->type, cols);
    if (rb < 0) { return err("linear_batch: unsupported type or width"); }

    const float *bias = NULL;
    if (bh >= 0) {
        if (bh >= g_nt) { return err("linear_batch: bad bias"); }
        const Tensor *bt = &g_ts[bh];
        if (bt->type != GGUF_F32 || bt->ne != rows) {
            return err("linear_batch: bias must be f32 and match the rows");
        }
        bias = (const float *)bt->data;
    }

    if (t->type != GGUF_F32 && t->type != GGUF_F16) {
        if (!ensure_batch(batch, cols)) { return err("linear_batch: out of memory"); }
        quantize_q8_batch(x.data, batch, x_stride, cols);
    }

    const uint8_t *wbase = t->data;
    uint32_t type = t->type;

    AIG_PARALLEL(rows, rows * cols * batch, r, {
        const uint8_t *row = wbase + (size_t)r * rb;
        for (int64_t tb = 0; tb < batch; tb++) {
            float s;
            switch (type) {
                case GGUF_F32:
                    s = dot_f32_row((const float *)row, x.data + tb * x_stride, cols);
                    break;
                case GGUF_F16:
                    s = dot_f16_row(row, x.data + tb * x_stride, cols);
                    break;
                case GGUF_Q4_0:
                    s = dot_q4_0_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32),
                        g_qsum_b + tb * (cols / 32));
                    break;
                case GGUF_Q4_1:
                    s = dot_q4_1_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32),
                        g_qsum_b + tb * (cols / 32));
                    break;
                case GGUF_Q5_0:
                    s = dot_q5_0_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32));
                    break;
                case GGUF_Q5_1:
                    s = dot_q5_1_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32),
                        g_qsum_b + tb * (cols / 32));
                    break;
                case GGUF_Q8_0:
                    s = dot_q8_0_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32));
                    break;
                case GGUF_Q2_K:
                    s = dot_q2_K_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32));
                    break;
                case GGUF_Q3_K:
                    s = dot_q3_K_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32));
                    break;
                case GGUF_Q4_K:
                    s = dot_q4_K_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32),
                        g_qsum_b + tb * (cols / 32));
                    break;
                case GGUF_Q5_K:
                    s = dot_q5_K_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32),
                        g_qsum_b + tb * (cols / 32));
                    break;
                case GGUF_Q6_K:
                    s = dot_q6_K_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32));
                    break;
                case GGUF_TQ1_0:
                    s = dot_tq1_0_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32));
                    break;
                case GGUF_TQ2_0:
                    s = dot_tq2_0_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32));
                    break;
                case GGUF_I2_S:
                    s = dot_i2_s_row(row, cols,
                        g_qx_b + tb * cols, g_qdx_b + tb * (cols / 32));
                    break;
                default: s = 0.0f; break;
            }
            dst.data[tb * dst_stride + r] = s + (bias ? bias[r] : 0.0f);
        }
    });
    return 0;
}

int64_t aig_gguf_copy(int64_t h, sl_f32 dst) {
    if (!g_open || h < 0 || h >= g_nt) { return err("copy: bad tensor"); }
    const Tensor *t = &g_ts[h];
    if (t->ne != dst.len) { return err("copy: bad shape"); }
    if (t->type == GGUF_F32) {
        memcpy(dst.data, t->data, (size_t)dst.len * 4);
        return 0;
    }
    if (t->type == GGUF_F16) {
        for (int64_t i = 0; i < dst.len; i++) {
            dst.data[i] = f16_to_f32((uint16_t)(t->data[i * 2] |
                (t->data[i * 2 + 1] << 8)));
        }
        return 0;
    }
    return err("copy: only f32 and f16 vectors are supported");
}

int64_t aig_gguf_embed(int64_t h, int64_t token, sl_f32 dst) {
    if (!g_open || h < 0 || h >= g_nt) { return err("embed: bad tensor"); }
    const Tensor *t = &g_ts[h];
    if (t->nd != 2) { return err("embed: not a matrix"); }
    int64_t cols = (int64_t)t->dims[0];
    int64_t rows = (int64_t)t->dims[1];
    if (dst.len != cols || token < 0 || token >= rows) {
        return err("embed: bad token or shape");
    }
    if (!dequant_row(t, token, dst.data, cols)) {
        return err("embed: cannot dequantise the row");
    }
    return 0;
}

/* ---- the f16 K/V cache -------------------------------------------------- */

static int kv_valid(int64_t h) {
    return h >= 0 && h < g_n_kv && g_kvs[h] != NULL;
}

int64_t aig_gguf_kv_new(int64_t n_layer, int64_t ctx, int64_t kv_dim,
        int64_t n_kv) {
    if (n_layer <= 0 || ctx <= 0 || kv_dim <= 0 || n_kv <= 0 ||
            kv_dim % n_kv != 0) {
        return err("kv: bad shape");
    }
    KvCache *c = (KvCache *)calloc(1, sizeof(KvCache));
    if (!c) { return err("kv: out of memory"); }
    c->n_layer = n_layer;
    c->ctx     = ctx;
    c->kv_dim  = kv_dim;
    c->n_kv    = n_kv;
    c->hd      = kv_dim / n_kv;
    size_t n = (size_t)n_layer * (size_t)ctx * (size_t)kv_dim;
    c->k = (_Float16 *)calloc(n, sizeof(_Float16));
    c->v = (_Float16 *)calloc(n, sizeof(_Float16));
    if (!c->k || !c->v) {
        free(c->k); free(c->v); free(c);
        return err("kv: out of memory");
    }
    if (g_n_kv == g_kv_cap) {
        int64_t cap = g_kv_cap ? g_kv_cap * 2 : 8;
        KvCache **p = (KvCache **)realloc(g_kvs, (size_t)cap * sizeof(*p));
        if (!p) {
            free(c->k); free(c->v); free(c);
            return err("kv: out of memory");
        }
        g_kvs = p;
        g_kv_cap = cap;
    }
    g_kvs[g_n_kv] = c;
    return g_n_kv++;
}

int64_t aig_gguf_kv_reset(int64_t h) {
    if (!kv_valid(h)) { return err("kv: bad handle"); }
    KvCache *c = g_kvs[h];
    size_t n = (size_t)c->n_layer * (size_t)c->ctx * (size_t)c->kv_dim;
    memset(c->k, 0, n * sizeof(_Float16));
    memset(c->v, 0, n * sizeof(_Float16));
    return 0;
}

/* Append one position's K/V, both head-major [head][dim] as the projections
 * wrote them, rounding to f16 on the way into the cache. */
int64_t aig_gguf_kv_write(int64_t h, int64_t layer, int64_t pos,
        sl_f32 k, sl_f32 v) {
    if (!kv_valid(h)) { return err("kv: bad handle"); }
    KvCache *c = g_kvs[h];
    if (layer < 0 || layer >= c->n_layer || pos < 0 || pos >= c->ctx) {
        return err("kv: position out of range");
    }
    if (k.len != c->kv_dim || v.len != c->kv_dim) {
        return err("kv: bad vector");
    }
    int64_t layer_base = layer * c->n_kv * c->ctx * c->hd;
    for (int64_t hh = 0; hh < c->n_kv; hh++) {
        int64_t row = layer_base + (hh * c->ctx + pos) * c->hd;
        _Float16 *kr = c->k + row;
        _Float16 *vr = c->v + row;
        const float *ks = k.data + hh * c->hd;
        const float *vs = v.data + hh * c->hd;
        for (int64_t d = 0; d < c->hd; d++) {
            kr[d] = (_Float16)ks[d];
            vr[d] = (_Float16)vs[d];
        }
    }
    return 0;
}

/* Attention's two hot loops over one head of the cache: scores = K q, and
 * out += scores V. Goose would read these fine, but its per-element safety
 * checks cost ~20x; this is the same kind of seam as the projections. The
 * half-precision loads halve the traffic at long context. */
int64_t aig_gguf_dots_kv(int64_t h, int64_t layer, int64_t head,
        sl_f32 q, int64_t rows, sl_f32 dst) {
    if (!kv_valid(h)) { return err("dots: bad handle"); }
    KvCache *c = g_kvs[h];
    int64_t hd = c->hd;
    if (layer < 0 || layer >= c->n_layer || head < 0 || head >= c->n_kv ||
            rows < 0 || rows > c->ctx || q.len != hd || dst.len != rows) {
        return err("dots: bad shape");
    }
    const _Float16 *base = c->k + ((layer * c->n_kv + head) * c->ctx) * hd;
    AIG_PARALLEL(rows, rows * hd, r, {
        const _Float16 *row = base + r * hd;
        const float *x = q.data;
        float sum = 0.0f;
        int64_t d = 0;
#if defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        for (; d + 8 <= hd; d += 8) {
            float16x8_t hv = vld1q_f16((const float16_t *)(row + d));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(hv)),
                vld1q_f32(x + d));
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(hv)),
                vld1q_f32(x + d + 4));
        }
        float32x4_t as = vaddq_f32(a0, a1);
        sum = vaddvq_f32(as);
#else
        float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (; d + 4 <= hd; d += 4) {
            sum += (float)row[d + 0] * x[d + 0];
            s1  += (float)row[d + 1] * x[d + 1];
            s2  += (float)row[d + 2] * x[d + 2];
            s3  += (float)row[d + 3] * x[d + 3];
        }
        sum = (sum + s1) + (s2 + s3);
#endif
        for (; d < hd; d++) { sum += (float)row[d] * x[d]; }
        dst.data[r] = sum;
    });
    return 0;
}

int64_t aig_gguf_accum_kv(int64_t h, int64_t layer, int64_t head,
        sl_f32 scores, int64_t rows, sl_f32 dst) {
    if (!kv_valid(h)) { return err("accum: bad handle"); }
    KvCache *c = g_kvs[h];
    int64_t hd = c->hd;
    if (layer < 0 || layer >= c->n_layer || head < 0 || head >= c->n_kv ||
            rows < 0 || rows > c->ctx || scores.len != rows || dst.len != hd) {
        return err("accum: bad shape");
    }
    const _Float16 *base = c->v + ((layer * c->n_kv + head) * c->ctx) * hd;
    /* One thread owns eight columns of the output, so nothing is shared; the
     * f16 rows are converted eight lanes at a time and accumulated in f32. */
    int64_t done = 0;
#if defined(__aarch64__)
    int64_t groups = hd / 8;
    AIG_PARALLEL(groups, rows * hd, g, {
        int64_t d = g * 8;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        for (int64_t r = 0; r < rows; r++) {
            float16x8_t hv = vld1q_f16((const float16_t *)(base + r * hd + d));
            float32x4_t s = vdupq_n_f32(scores.data[r]);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(hv)), s);
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(hv)), s);
        }
        vst1q_f32(dst.data + d, a0);
        vst1q_f32(dst.data + d + 4, a1);
    });
    done = groups * 8;
#endif
    for (int64_t d = done; d < hd; d++) {
        float acc = 0.0f;
        for (int64_t r = 0; r < rows; r++) {
            acc += scores.data[r] * (float)base[r * hd + d];
        }
        dst.data[d] = acc;
    }
    return 0;
}

/* ---- open / close ------------------------------------------------------- */

static void free_state(void) {
    /* The cache belongs to the model that is being replaced: the tensor
     * handles of the old model already die with this state. */
    for (int64_t i = 0; i < g_n_kv; i++) {
        if (g_kvs[i]) {
            free(g_kvs[i]->k);
            free(g_kvs[i]->v);
            free(g_kvs[i]);
        }
    }
    free(g_kvs);         g_kvs = NULL;
    g_n_kv = g_kv_cap = 0;
    if (g_file && g_fd >= 0) {
        munmap(g_file, (size_t)g_fsize);
    }
    g_file = NULL;
    if (g_fd >= 0) { close(g_fd); }
    g_fd = -1;
    free(g_ts);          g_ts = NULL;
    free(g_meta);        g_meta = NULL;
    g_n_meta = g_meta_cap = 0;
    free(g_qx);          g_qx = NULL;
    free(g_qdx);         g_qdx = NULL;
    free(g_qsum);        g_qsum = NULL;
    g_qcap = 0;
    free(g_qx_b);        g_qx_b = NULL;
    free(g_qdx_b);       g_qdx_b = NULL;
    free(g_qsum_b);      g_qsum_b = NULL;
    g_qcap_b = 0;
    free(g_vocab);       g_vocab = NULL;
    free(g_tok_off);     g_tok_off = NULL;
    free(g_tok_len);     g_tok_len = NULL;
    free(g_tok_type);    g_tok_type = NULL;
    free(g_merges);      g_merges = NULL;
    free(g_mg_off);      g_mg_off = NULL;
    free(g_mg_len);      g_mg_len = NULL;
    free(g_vhash);       g_vhash = NULL;
    free(g_mkeys);       g_mkeys = NULL;
    free(g_mvals);       g_mvals = NULL;
    g_fsize = 0; g_data_off = 0; g_nt = 0;
    g_vocab_used = g_vocab_cap = 0;
    g_merges_used = g_merges_cap = 0;
    g_n_tok = 0; g_n_mg = 0; g_vhash_n = 0; g_mhash_n = 0;
    g_n_special = 0; g_open = 0; g_raw = 0;
    for (int i = 0; i < 256; i++) { g_byte_tok[i] = -1; }
}

int64_t aig_gguf_close(void) {
    free_state();
    return 0;
}

static int read_meta_tokens(Rd *r, int32_t type) {
    uint32_t et; uint64_t n;
    if (!rd_u32(r, &et) || et != 8 || !rd_u64(r, &n)) { return 0; }
    if (n > (1u << 22)) { return 0; }
    g_n_tok = (int64_t)n;
    g_tok_off = (int64_t *)realloc(g_tok_off, sizeof(int64_t) * n);
    g_tok_len = (int64_t *)realloc(g_tok_len, sizeof(int64_t) * n);
    if (!g_tok_off || !g_tok_len) { return 0; }
    for (uint64_t i = 0; i < n; i++) {
        const char *s; uint64_t len;
        if (!rd_str(r, &s, &len)) { return 0; }
        g_tok_off[i] = (int64_t)g_vocab_used;
        g_tok_len[i] = (int64_t)len;
        if (!blob_add(&g_vocab, &g_vocab_used, &g_vocab_cap, s, len)) { return 0; }
    }
    (void)type;
    return 1;
}

static int read_meta_merges(Rd *r) {
    uint32_t et; uint64_t n;
    if (!rd_u32(r, &et) || et != 8 || !rd_u64(r, &n)) { return 0; }
    if (n > (1u << 22)) { return 0; }
    g_n_mg = (int64_t)n;
    g_mg_off = (int64_t *)realloc(g_mg_off, sizeof(int64_t) * n);
    g_mg_len = (int64_t *)realloc(g_mg_len, sizeof(int64_t) * n);
    if (!g_mg_off || !g_mg_len) { return 0; }
    for (uint64_t i = 0; i < n; i++) {
        const char *s; uint64_t len;
        if (!rd_str(r, &s, &len)) { return 0; }
        g_mg_off[i] = (int64_t)g_merges_used;
        g_mg_len[i] = (int64_t)len;
        if (!blob_add(&g_merges, &g_merges_used, &g_merges_cap, s, len)) { return 0; }
    }
    return 1;
}

static int read_meta_token_type(Rd *r) {
    uint32_t et; uint64_t n;
    if (!rd_u32(r, &et) || !rd_u64(r, &n)) { return 0; }
    if (et != 5 || n > (1u << 22)) { return 0; }
    g_tok_type = (int32_t *)realloc(g_tok_type, sizeof(int32_t) * n);
    if (!g_tok_type) { return 0; }
    for (uint64_t i = 0; i < n; i++) {
        if (!rd_bytes(r, &g_tok_type[i], 4)) { return 0; }
    }
    return 1;
}

static int64_t open_impl(sl_u8 path, int raw) {
    free_state();
    g_raw = raw;
#if defined(__ARM_FEATURE_DOTPROD)
    init_qh_tab();
#endif
    char *p = (char *)malloc((size_t)path.len + 1);
    if (!p) { return err("open: out of memory"); }
    memcpy(p, path.data, (size_t)path.len);
    p[path.len] = 0;

    g_fd = open(p, O_RDONLY);
    free(p);
    if (g_fd < 0) { return err("open: cannot open the model file"); }
    struct stat st;
    if (fstat(g_fd, &st) != 0) {
        close(g_fd); g_fd = -1; return err("open: fstat failed");
    }
    if (st.st_size <= 0) {
        close(g_fd); g_fd = -1; return err("open: the file is empty");
    }
    g_fsize = (uint64_t)st.st_size;
    void *mp = mmap(NULL, (size_t)g_fsize, PROT_READ, MAP_PRIVATE, g_fd, 0);
    if (mp == MAP_FAILED) {
        close(g_fd); g_fd = -1; return err("open: mmap failed");
    }
    g_file = (uint8_t *)mp;

    Rd r = { 0 };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(&r, &magic) || !rd_u32(&r, &version) ||
            !rd_u64(&r, &n_tensors) || !rd_u64(&r, &n_kv)) {
        free_state(); return err("gguf: truncated header");
    }
    if (magic != 0x46554747u) { free_state(); return err("gguf: bad magic"); }
    if (version != 3) { free_state(); return err("gguf: only version 3 is supported"); }
    if (n_tensors == 0 || n_tensors > 100000) {
        free_state(); return err("gguf: implausible tensor count");
    }

    uint32_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k; uint64_t klen;
        uint32_t t;
        if (!rd_str(&r, &k, &klen) || !rd_u32(&r, &t)) {
            free_state(); return err("gguf: bad metadata");
        }
        Meta *m = meta_push(k, klen);
        if (!m) { free_state(); return err("gguf: out of memory for metadata"); }
        m->type = t;

        if (t == 9) {
            uint32_t et; uint64_t n;
            if (!rd_u32(&r, &et) || !rd_u64(&r, &n) || n > (1u << 28)) { goto bad; }
            m->arr_type = et;
            m->arr_len = (int64_t)n;
            if (key_is(k, klen, "tokenizer.ggml.tokens")) {
                r.pos -= 12;
                if (!read_meta_tokens(&r, (int32_t)t)) { goto bad; }
            } else if (key_is(k, klen, "tokenizer.ggml.merges")) {
                r.pos -= 12;
                if (!read_meta_merges(&r)) { goto bad; }
            } else if (key_is(k, klen, "tokenizer.ggml.token_type")) {
                r.pos -= 12;
                if (!read_meta_token_type(&r)) { goto bad; }
            } else {
                for (uint64_t j = 0; j < n; j++) {
                    if (!skip_val(&r, et)) { goto bad; }
                }
            }
        } else {
            if (!meta_scalar(&r, m)) { goto bad; }
            if (key_is(k, klen, "general.alignment")) {
                if (m->type != 4) { goto bad; }
                alignment = (uint32_t)m->u;
            }
        }
        continue;
bad:
        snprintf(g_err, sizeof(g_err),
            "gguf: bad metadata value for %.*s (type %u)", (int)klen, k, t);
        free_state();
        return -1;
    }

    /* tensor infos */
    g_nt = (int64_t)n_tensors;
    g_ts = (Tensor *)calloc((size_t)g_nt, sizeof(Tensor));
    if (!g_ts) { free_state(); return err("gguf: out of memory for tensors"); }
    for (int64_t i = 0; i < g_nt; i++) {
        const char *nm; uint64_t nmlen;
        uint32_t nd;
        if (!rd_str(&r, &nm, &nmlen) || !rd_u32(&r, &nd) || nd > 4) {
            free_state(); return err("gguf: bad tensor info");
        }
        Tensor *t = &g_ts[i];
        uint64_t copy = nmlen < sizeof(t->name) - 1 ? nmlen : sizeof(t->name) - 1;
        memcpy(t->name, nm, (size_t)copy);
        t->name[copy] = 0;
        t->nd = nd;
        for (uint32_t d = 0; d < nd; d++) {
            if (!rd_u64(&r, &t->dims[d])) { free_state(); return err("gguf: bad tensor dims"); }
        }
        if (!rd_u32(&r, &t->type) || !rd_u64(&r, &t->off)) {
            free_state(); return err("gguf: bad tensor info");
        }
        /* A probe can open a file whose quant type this build cannot run; the
         * type is recorded, and the binding fails later if it is used. */
    }

    g_data_off = (r.pos + alignment - 1) / alignment * alignment;
    if (g_data_off > g_fsize) { free_state(); return err("gguf: bad data offset"); }

    /* element counts, row sizes and data pointers. Nothing is expanded:
     * the file is the weight store. */
    for (int64_t i = 0; i < g_nt; i++) {
        Tensor *t = &g_ts[i];
        int64_t ne = 1;
        for (uint32_t d = 0; d < t->nd; d++) {
            if (t->dims[d] > (uint64_t)(1 << 30)) {
                free_state(); return err("gguf: tensor is too large");
            }
            ne *= (int64_t)t->dims[d];
        }
        t->ne = ne;
        if (!type_supported(t->type)) {
            /* Metadata and the tensor's shape are still valid; only its bytes
             * are unusable. */
            t->byte_size = -1;
            t->data = NULL;
            continue;
        }
        int64_t block = type_block(t->type);
        if (ne % block != 0) { free_state(); return err("gguf: ragged quantised tensor"); }
        int64_t cols = t->nd >= 1 ? (int64_t)t->dims[0] : 1;
        int64_t rows = ne / (cols > 0 ? cols : 1);
        int64_t rb = row_bytes(t->type, cols);
        if (rb < 0) { free_state(); return err("gguf: unsupported tensor width"); }
        t->byte_size = rb * rows;
        t->data = g_file + g_data_off + t->off;
        if (g_data_off + t->off + (uint64_t)t->byte_size > g_fsize) {
            free_state(); return err("gguf: tensor runs past the end of the file");
        }
    }

    /* A probe stops here: it wants the tables, not a runnable vocabulary. */
    if (raw) { g_open = 1; return 0; }

    /* vocabulary hash */
    if (g_n_tok <= 0 || g_n_tok > 1000000) {
        free_state(); return err("gguf: no usable vocabulary");
    }
    g_vhash_n = 1;
    while (g_vhash_n < g_n_tok * 2) { g_vhash_n *= 2; }
    g_vhash = (int32_t *)malloc((size_t)g_vhash_n * sizeof(int32_t));
    if (!g_vhash) { free_state(); return err("gguf: out of memory for the vocabulary"); }
    for (int64_t i = 0; i < g_vhash_n; i++) { g_vhash[i] = -1; }
    for (int64_t i = 0; i < g_n_tok; i++) { vocab_insert((int32_t)i); }

    /* merge ranks */
    if (g_n_mg > 0) {
        g_mhash_n = 1;
        while (g_mhash_n < g_n_mg * 2) { g_mhash_n *= 2; }
        g_mkeys = (uint64_t *)malloc((size_t)g_mhash_n * sizeof(uint64_t));
        g_mvals = (int64_t *)malloc((size_t)g_mhash_n * sizeof(int64_t));
        if (!g_mkeys || !g_mvals) { free_state(); return err("gguf: out of memory for merges"); }
        for (int64_t i = 0; i < g_mhash_n; i++) { g_mvals[i] = -1; }
        char cat[2048];
        for (int64_t i = 0; i < g_n_mg; i++) {
            const char *s = g_merges + g_mg_off[i];
            int64_t n = g_mg_len[i];
            int64_t sp = -1;
            for (int64_t k = 0; k < n; k++) {
                if (s[k] == ' ') { sp = k; break; }
            }
            if (sp <= 0 || sp >= n - 1) { continue; }
            int32_t l = vocab_find(s, sp);
            int32_t rr = vocab_find(s + sp + 1, n - sp - 1);
            if (l < 0 || rr < 0) { continue; }
            if (n >= (int64_t)sizeof(cat)) { continue; }
            memcpy(cat, s, (size_t)sp);
            memcpy(cat + sp, s + sp + 1, (size_t)(n - sp - 1));
            int32_t res = vocab_find(cat, n - 1);
            if (res < 0) { continue; }
            merge_insert(l, rr, i, res);
        }
    }

    /* byte symbols */
    for (int b = 0; b < 256; b++) {
        char tmp[4];
        int l = utf8_encode(byte_to_cp(b), tmp);
        g_byte_tok[b] = vocab_find(tmp, l);
    }

    /* control tokens, matched verbatim in the input */
    g_n_special = 0;
    if (g_tok_type) {
        for (int64_t i = 0; i < g_n_tok && g_n_special < 32; i++) {
            if (g_tok_type[i] == 3) { g_special[g_n_special++] = i; }
        }
    }

    /* The merge strings and token types are no longer needed; the file
     * bytes stay, because they are the weight store. */
    free(g_merges); g_merges = NULL; g_merges_used = g_merges_cap = 0;
    free(g_mg_off); g_mg_off = NULL;
    free(g_mg_len);  g_mg_len = NULL;
    free(g_tok_type); g_tok_type = NULL;
    g_n_mg = 0;

    for (int b = 0; b < 256; b++) {
        if (g_byte_tok[b] < 0) {
            g_open = 1;
            return err("gguf: the vocabulary has no single-byte token");
        }
    }

    g_open = 1;
    return 0;
}

int64_t aig_gguf_open(sl_u8 path) { return open_impl(path, 0); }

/* Container and tensor tables only; used by the discovery probe on files
 * whose tokenizer or architecture this build cannot run yet. */
int64_t aig_gguf_open_raw(sl_u8 path) { return open_impl(path, 1); }

int64_t aig_gguf_error(sl_u8 out) {
    int64_t n = (int64_t)strlen(g_err);
    if (n > out.len) { n = out.len; }
    memcpy(out.data, g_err, (size_t)n);
    return n;
}

/* A raw f32 dump, for comparing this engine's logits with a reference
 * implementation. Not used by the inference path. */
int64_t aig_gguf_save_f32(sl_u8 path, sl_f32 data) {
    char p[4096];
    if (path.len <= 0 || path.len >= (int64_t)sizeof(p)) { return -1; }
    memcpy(p, path.data, (size_t)path.len);
    p[path.len] = 0;
    FILE *f = fopen(p, "wb");
    if (!f) { return -1; }
    size_t got = fwrite(data.data, sizeof(float), (size_t)data.len, f);
    fclose(f);
    return got == (size_t)data.len ? 0 : -1;
}
