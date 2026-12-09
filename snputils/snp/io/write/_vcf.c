#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#define VCF_WRITE_HAVE_PTHREAD 1
#else
#define VCF_WRITE_HAVE_PTHREAD 0
#endif

#define BGZF_BLOCK_SIZE 65280
#define BGZF_MAX_COMPRESSED 65536

static const unsigned char BGZF_EOF_BLOCK[28] = {
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00,
    0x00, 0xff, 0x06, 0x00, 'B', 'C', 0x02, 0x00,
    0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00
};

static inline int
host_is_little_endian(void)
{
    const uint16_t one = 1u;
    return *((const uint8_t *)&one) == 1u;
}

static inline uint16_t
bswap16_u(uint16_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap16(x);
#else
    return (uint16_t)((x >> 8) | (x << 8));
#endif
}

static inline uint32_t
bswap32_u(uint32_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(x);
#else
    return ((x & 0x000000ffu) << 24) |
           ((x & 0x0000ff00u) << 8) |
           ((x & 0x00ff0000u) >> 8) |
           ((x & 0xff000000u) >> 24);
#endif
}

static inline uint64_t
bswap64_u(uint64_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(x);
#else
    return ((x & 0x00000000000000ffull) << 56) |
           ((x & 0x000000000000ff00ull) << 40) |
           ((x & 0x0000000000ff0000ull) << 24) |
           ((x & 0x00000000ff000000ull) << 8) |
           ((x & 0x000000ff00000000ull) >> 8) |
           ((x & 0x0000ff0000000000ull) >> 24) |
           ((x & 0x00ff000000000000ull) >> 40) |
           ((x & 0xff00000000000000ull) >> 56);
#endif
}

static int
parse_int_buffer_format(
    const Py_buffer *view,
    const char *label,
    int *itemsize_out,
    int *unsigned_out,
    int *bswap_out
)
{
    int itemsize = (int)view->itemsize;
    if (itemsize != 1 && itemsize != 2 && itemsize != 4 && itemsize != 8) {
        PyErr_Format(PyExc_ValueError, "Unsupported integer itemsize (%d) for %s.", itemsize, label);
        return -1;
    }

    const char *fmt = view->format;
    if (fmt == NULL || fmt[0] == '\0') {
        PyErr_Format(PyExc_ValueError, "Missing PEP 3118 format string for %s.", label);
        return -1;
    }

    char endian = '@';
    if (fmt[0] == '@' || fmt[0] == '=' || fmt[0] == '|' || fmt[0] == '<' || fmt[0] == '>' || fmt[0] == '!') {
        endian = fmt[0];
        fmt++;
    }

    char tc = fmt[0];
    int is_unsigned = 0;
    if (tc == 'b' || tc == 'h' || tc == 'i' || tc == 'l' || tc == 'q' || tc == 'n') {
        is_unsigned = 0;
    } else if (tc == 'B' || tc == 'H' || tc == 'I' || tc == 'L' || tc == 'Q' || tc == 'N' || tc == '?') {
        is_unsigned = 1;
    } else {
        PyErr_Format(PyExc_ValueError, "Expected integer buffer format for %s, got '%s'.", label, view->format);
        return -1;
    }

    int bswap = 0;
    if (itemsize > 1) {
        int le = host_is_little_endian();
        if (endian == '<') {
            bswap = le ? 0 : 1;
        } else if (endian == '>' || endian == '!') {
            bswap = le ? 1 : 0;
        }
    }

    *itemsize_out = itemsize;
    *unsigned_out = is_unsigned;
    *bswap_out = bswap;
    return 0;
}

static int
validate_offsets_buffer(const Py_buffer *offsets_view, Py_ssize_t *n_variants_out)
{
    int off_itemsize = 0;
    int off_unsigned = 0;
    int off_bswap = 0;
    if (offsets_view->ndim != 1) {
        PyErr_SetString(PyExc_ValueError, "prefix_offsets must be a 1D int64 array.");
        return -1;
    }
    if (parse_int_buffer_format(offsets_view, "prefix_offsets", &off_itemsize, &off_unsigned, &off_bswap) < 0) {
        return -1;
    }
    if (off_itemsize != 8 || off_unsigned || off_bswap) {
        PyErr_SetString(PyExc_ValueError, "prefix_offsets must be a native-endian int64 1D array.");
        return -1;
    }
    if (offsets_view->shape[0] < 1) {
        PyErr_SetString(PyExc_ValueError, "prefix_offsets must have at least 1 element.");
        return -1;
    }
    *n_variants_out = offsets_view->shape[0] - 1;
    return 0;
}

static int
compress_bgzf_slot(
    z_stream *zs,
    const unsigned char *in_data,
    size_t in_len,
    unsigned char *out_data,
    size_t *out_len
)
{
    int zret;
    size_t comp_len;
    size_t total_size;
    uint16_t bsize;
    uint32_t crc;
    uint32_t isize;

    zret = deflateReset(zs);
    if (zret != Z_OK) {
        return -1;
    }

    zs->next_in = (Bytef *)in_data;
    zs->avail_in = (uInt)in_len;
    zs->next_out = out_data + 18;
    zs->avail_out = (uInt)(BGZF_MAX_COMPRESSED - 18 - 8);

    zret = deflate(zs, Z_FINISH);
    if (zret != Z_STREAM_END) {
        return -1;
    }
    comp_len = (size_t)zs->total_out;
    total_size = 18u + comp_len + 8u;
    if (total_size > BGZF_MAX_COMPRESSED) {
        return -1;
    }

    out_data[0] = 0x1f;
    out_data[1] = 0x8b;
    out_data[2] = 0x08;
    out_data[3] = 0x04;
    out_data[4] = 0x00;
    out_data[5] = 0x00;
    out_data[6] = 0x00;
    out_data[7] = 0x00;
    out_data[8] = 0x00;
    out_data[9] = 0xff;
    out_data[10] = 0x06;
    out_data[11] = 0x00;
    out_data[12] = 'B';
    out_data[13] = 'C';
    out_data[14] = 0x02;
    out_data[15] = 0x00;
    bsize = (uint16_t)(total_size - 1u);
    out_data[16] = (unsigned char)(bsize & 0xffu);
    out_data[17] = (unsigned char)((bsize >> 8) & 0xffu);

    crc = (uint32_t)crc32(0L, Z_NULL, 0);
    crc = (uint32_t)crc32(crc, in_data, (uInt)in_len);
    isize = (uint32_t)in_len;

    out_data[18 + comp_len + 0] = (unsigned char)(crc & 0xffu);
    out_data[18 + comp_len + 1] = (unsigned char)((crc >> 8) & 0xffu);
    out_data[18 + comp_len + 2] = (unsigned char)((crc >> 16) & 0xffu);
    out_data[18 + comp_len + 3] = (unsigned char)((crc >> 24) & 0xffu);
    out_data[18 + comp_len + 4] = (unsigned char)(isize & 0xffu);
    out_data[18 + comp_len + 5] = (unsigned char)((isize >> 8) & 0xffu);
    out_data[18 + comp_len + 6] = (unsigned char)((isize >> 16) & 0xffu);
    out_data[18 + comp_len + 7] = (unsigned char)((isize >> 24) & 0xffu);

    *out_len = total_size;
    return 0;
}

#if VCF_WRITE_HAVE_PTHREAD
typedef struct {
    unsigned char *in_buf;
    size_t *in_lens;
    unsigned char *out_buf;
    size_t *out_lens;
    int n_blocks;
    int next_idx;
    int failed;

    pthread_mutex_t mtx;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int n_helpers;
    int active_helpers;
    unsigned int epoch;
    int stop;
} BgzfPool;

typedef struct {
    BgzfPool *pool;
    z_stream zs;
    int zs_init;
} BgzfWorker;

static void
process_pool_jobs(BgzfPool *pool, z_stream *zs)
{
    for (;;) {
        int idx = __atomic_fetch_add(&pool->next_idx, 1, __ATOMIC_RELAXED);
        if (idx >= pool->n_blocks) {
            break;
        }
        if (compress_bgzf_slot(
                zs,
                pool->in_buf + (size_t)idx * BGZF_BLOCK_SIZE,
                pool->in_lens[idx],
                pool->out_buf + (size_t)idx * BGZF_MAX_COMPRESSED,
                &pool->out_lens[idx]) < 0) {
            __atomic_store_n(&pool->failed, 1, __ATOMIC_RELAXED);
        }
    }
}

static void *
bgzf_worker_main(void *arg)
{
    BgzfWorker *w = (BgzfWorker *)arg;
    BgzfPool *pool = w->pool;
    unsigned int seen_epoch = 0;

    for (;;) {
        pthread_mutex_lock(&pool->mtx);
        while (pool->epoch == seen_epoch && !pool->stop) {
            pthread_cond_wait(&pool->cv_start, &pool->mtx);
        }
        if (pool->stop) {
            pthread_mutex_unlock(&pool->mtx);
            return NULL;
        }
        seen_epoch = pool->epoch;
        pthread_mutex_unlock(&pool->mtx);

        process_pool_jobs(pool, &w->zs);

        pthread_mutex_lock(&pool->mtx);
        pool->active_helpers--;
        if (pool->active_helpers == 0) {
            pthread_cond_signal(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mtx);
    }
}
#endif

typedef struct {
    FILE *fp;
    int io_errno;
    int bgzf;
    int threads;
    int max_slots;
    int cur_slot;
    size_t cur_used;

    unsigned char *raw_buf;
    size_t raw_cap;
    size_t raw_used;

    unsigned char *in_buf;
    size_t *in_lens;
    unsigned char *out_buf;
    size_t *out_lens;

    z_stream main_zs;
    int main_zs_init;

#if VCF_WRITE_HAVE_PTHREAD
    BgzfPool pool;
    BgzfWorker *workers;
    pthread_t *tids;
    int started_threads;
    int pool_sync_init;
#endif
} OutputSink;

static inline void
sink_record_io_errno(OutputSink *s)
{
    if (s->io_errno == 0) {
        int e = errno;
        s->io_errno = (e != 0) ? e : EIO;
    }
}

static void
sink_cleanup(OutputSink *s)
{
#if VCF_WRITE_HAVE_PTHREAD
    if (s->started_threads > 0) {
        pthread_mutex_lock(&s->pool.mtx);
        s->pool.stop = 1;
        pthread_cond_broadcast(&s->pool.cv_start);
        pthread_mutex_unlock(&s->pool.mtx);
        for (int i = 0; i < s->started_threads; i++) {
            pthread_join(s->tids[i], NULL);
        }
        s->started_threads = 0;
    }
    if (s->workers != NULL) {
        int n_helpers = s->threads - 1;
        for (int i = 0; i < n_helpers; i++) {
            if (s->workers[i].zs_init) {
                deflateEnd(&s->workers[i].zs);
            }
        }
        free(s->workers);
        s->workers = NULL;
    }
    free(s->tids);
    s->tids = NULL;
    if (s->pool_sync_init) {
        pthread_cond_destroy(&s->pool.cv_done);
        pthread_cond_destroy(&s->pool.cv_start);
        pthread_mutex_destroy(&s->pool.mtx);
        s->pool_sync_init = 0;
    }
#endif
    if (s->main_zs_init) {
        deflateEnd(&s->main_zs);
        s->main_zs_init = 0;
    }
    if (s->fp != NULL) {
        fclose(s->fp);
        s->fp = NULL;
    }
    free(s->raw_buf);
    s->raw_buf = NULL;
    free(s->in_buf);
    s->in_buf = NULL;
    free(s->in_lens);
    s->in_lens = NULL;
    free(s->out_buf);
    s->out_buf = NULL;
    free(s->out_lens);
    s->out_lens = NULL;
}

static int
sink_init(OutputSink *s, const char *filename, int bgzf, int threads)
{
    memset(s, 0, sizeof(*s));
    s->fp = fopen(filename, "wb");
    if (s->fp == NULL) {
        int saved_errno = errno;
        errno = saved_errno;
        PyErr_SetFromErrnoWithFilename(PyExc_OSError, filename);
        return -1;
    }
    s->bgzf = bgzf;
    s->threads = threads < 1 ? 1 : (threads > 32 ? 32 : threads);

    if (!bgzf) {
        s->raw_cap = 1u << 20;
        s->raw_buf = (unsigned char *)malloc(s->raw_cap);
        if (s->raw_buf == NULL) {
            sink_cleanup(s);
            PyErr_NoMemory();
            return -1;
        }
        return 0;
    }

    if (deflateInit2(&s->main_zs, 6, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        sink_cleanup(s);
        PyErr_SetString(PyExc_RuntimeError, "zlib deflateInit2 failed.");
        return -1;
    }
    s->main_zs_init = 1;

    s->max_slots = s->threads == 1 ? 4 : (s->threads * 8);
    s->in_buf = (unsigned char *)malloc((size_t)s->max_slots * BGZF_BLOCK_SIZE);
    s->in_lens = (size_t *)malloc((size_t)s->max_slots * sizeof(size_t));
    s->out_buf = (unsigned char *)malloc((size_t)s->max_slots * BGZF_MAX_COMPRESSED);
    s->out_lens = (size_t *)malloc((size_t)s->max_slots * sizeof(size_t));
    if (!s->in_buf || !s->in_lens || !s->out_buf || !s->out_lens) {
        sink_cleanup(s);
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

#if VCF_WRITE_HAVE_PTHREAD
static int
sink_ensure_pool(OutputSink *s)
{
    int n_helpers = s->threads - 1;
    if (n_helpers <= 0 || s->started_threads > 0) {
        return 0;
    }
    s->pool.in_buf = s->in_buf;
    s->pool.in_lens = s->in_lens;
    s->pool.out_buf = s->out_buf;
    s->pool.out_lens = s->out_lens;
    s->pool.n_helpers = n_helpers;
    if (pthread_mutex_init(&s->pool.mtx, NULL) != 0) {
        return -1;
    }
    if (pthread_cond_init(&s->pool.cv_start, NULL) != 0) {
        pthread_mutex_destroy(&s->pool.mtx);
        return -1;
    }
    if (pthread_cond_init(&s->pool.cv_done, NULL) != 0) {
        pthread_cond_destroy(&s->pool.cv_start);
        pthread_mutex_destroy(&s->pool.mtx);
        return -1;
    }
    s->pool_sync_init = 1;

    s->workers = (BgzfWorker *)calloc((size_t)n_helpers, sizeof(BgzfWorker));
    s->tids = (pthread_t *)calloc((size_t)n_helpers, sizeof(pthread_t));
    if (!s->workers || !s->tids) {
        return -1;
    }
    for (int i = 0; i < n_helpers; i++) {
        s->workers[i].pool = &s->pool;
        if (deflateInit2(&s->workers[i].zs, 6, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
            return -1;
        }
        s->workers[i].zs_init = 1;
        if (pthread_create(&s->tids[i], NULL, bgzf_worker_main, &s->workers[i]) != 0) {
            return -1;
        }
        s->started_threads++;
    }
    return 0;
}
#endif

/* Returns 0 on success, -1 on compression error, -2 on I/O error */
static int
sink_flush_bgzf_slots(OutputSink *s, int n_slots)
{
    if (n_slots <= 0) {
        return 0;
    }

#if VCF_WRITE_HAVE_PTHREAD
    if (s->threads > 1 && n_slots >= 2) {
        if (sink_ensure_pool(s) < 0) {
            return -1;
        }
        pthread_mutex_lock(&s->pool.mtx);
        s->pool.n_blocks = n_slots;
        s->pool.next_idx = 0;
        s->pool.failed = 0;
        s->pool.active_helpers = s->started_threads;
        s->pool.epoch++;
        pthread_cond_broadcast(&s->pool.cv_start);
        pthread_mutex_unlock(&s->pool.mtx);

        process_pool_jobs(&s->pool, &s->main_zs);

        pthread_mutex_lock(&s->pool.mtx);
        while (s->pool.active_helpers > 0) {
            pthread_cond_wait(&s->pool.cv_done, &s->pool.mtx);
        }
        pthread_mutex_unlock(&s->pool.mtx);

        if (s->pool.failed) {
            return -1;
        }
    } else
#endif
    {
        for (int i = 0; i < n_slots; i++) {
            if (compress_bgzf_slot(
                    &s->main_zs,
                    s->in_buf + (size_t)i * BGZF_BLOCK_SIZE,
                    s->in_lens[i],
                    s->out_buf + (size_t)i * BGZF_MAX_COMPRESSED,
                    &s->out_lens[i]) < 0) {
                return -1;
            }
        }
    }

    for (int i = 0; i < n_slots; i++) {
        size_t len = s->out_lens[i];
        if (fwrite(s->out_buf + (size_t)i * BGZF_MAX_COMPRESSED, 1, len, s->fp) != len) {
            sink_record_io_errno(s);
            return -2;
        }
    }
    return 0;
}

static int
sink_write(OutputSink *s, const unsigned char *data, size_t len)
{
    if (!s->bgzf) {
        size_t off = 0;
        while (off < len) {
            size_t rem = len - off;
            if (s->raw_used == 0 && rem >= s->raw_cap) {
                if (fwrite(data + off, 1, rem, s->fp) != rem) {
                    sink_record_io_errno(s);
                    return -2;
                }
                break;
            }
            size_t space = s->raw_cap - s->raw_used;
            size_t take = rem < space ? rem : space;
            memcpy(s->raw_buf + s->raw_used, data + off, take);
            s->raw_used += take;
            off += take;
            if (s->raw_used == s->raw_cap) {
                if (fwrite(s->raw_buf, 1, s->raw_used, s->fp) != s->raw_used) {
                    sink_record_io_errno(s);
                    return -2;
                }
                s->raw_used = 0;
            }
        }
        return 0;
    }

    size_t off = 0;
    while (off < len) {
        size_t space = BGZF_BLOCK_SIZE - s->cur_used;
        size_t rem = len - off;
        size_t take = rem < space ? rem : space;
        memcpy(s->in_buf + (size_t)s->cur_slot * BGZF_BLOCK_SIZE + s->cur_used, data + off, take);
        s->cur_used += take;
        off += take;
        if (s->cur_used == BGZF_BLOCK_SIZE) {
            s->in_lens[s->cur_slot] = BGZF_BLOCK_SIZE;
            s->cur_slot++;
            s->cur_used = 0;
            if (s->cur_slot == s->max_slots) {
                int rc = sink_flush_bgzf_slots(s, s->cur_slot);
                if (rc < 0) {
                    return rc;
                }
                s->cur_slot = 0;
            }
        }
    }
    return 0;
}

static int
sink_finish(OutputSink *s)
{
    int rc = 0;
    if (s->fp == NULL) {
        return 0;
    }
    if (!s->bgzf) {
        if (s->raw_used > 0) {
            if (fwrite(s->raw_buf, 1, s->raw_used, s->fp) != s->raw_used) {
                sink_record_io_errno(s);
                rc = -2;
            }
            s->raw_used = 0;
        }
    } else {
        if (s->cur_used > 0) {
            s->in_lens[s->cur_slot] = s->cur_used;
            s->cur_slot++;
            s->cur_used = 0;
        }
        if (s->cur_slot > 0) {
            rc = sink_flush_bgzf_slots(s, s->cur_slot);
            s->cur_slot = 0;
        }
        if (rc == 0) {
            if (fwrite(BGZF_EOF_BLOCK, 1, sizeof(BGZF_EOF_BLOCK), s->fp) != sizeof(BGZF_EOF_BLOCK)) {
                sink_record_io_errno(s);
                rc = -2;
            }
        }
    }
    if (fclose(s->fp) != 0) {
        sink_record_io_errno(s);
        if (rc == 0) {
            rc = -2;
        }
    }
    s->fp = NULL;
    return rc;
}

static inline unsigned char *
append_uint64(unsigned char *dst, uint64_t u)
{
    unsigned char tmp[24];
    int n = 0;
    if (u == 0) {
        *dst++ = '0';
        return dst;
    }
    while (u > 0) {
        tmp[n++] = (unsigned char)('0' + (u % 10u));
        u /= 10u;
    }
    while (n > 0) {
        *dst++ = tmp[--n];
    }
    return dst;
}

static inline unsigned char *
append_gt_allele(unsigned char *dst, int is_neg, uint64_t mag)
{
    if (is_neg) {
        *dst++ = '.';
        return dst;
    }
    return append_uint64(dst, mag);
}

static inline unsigned char *
append_signed_mag(unsigned char *dst, int is_neg, uint64_t mag)
{
    if (is_neg) {
        *dst++ = '-';
    }
    return append_uint64(dst, mag);
}

static inline void
read_int_elem(
    const char *p,
    int itemsize,
    int is_unsigned,
    int bswap,
    int *is_neg,
    uint64_t *mag
)
{
    if (itemsize == 1) {
        if (is_unsigned) {
            *is_neg = 0;
            *mag = (uint8_t)p[0];
        } else {
            int8_t v = (int8_t)p[0];
            if (v < 0) {
                *is_neg = 1;
                *mag = (uint64_t)(uint8_t)(0u - (uint8_t)v);
            } else {
                *is_neg = 0;
                *mag = (uint64_t)v;
            }
        }
    } else if (itemsize == 2) {
        uint16_t u;
        memcpy(&u, p, 2);
        if (bswap) {
            u = bswap16_u(u);
        }
        if (is_unsigned) {
            *is_neg = 0;
            *mag = u;
        } else {
            int16_t v = (int16_t)u;
            if (v < 0) {
                *is_neg = 1;
                *mag = (uint64_t)(uint16_t)(0u - u);
            } else {
                *is_neg = 0;
                *mag = (uint64_t)v;
            }
        }
    } else if (itemsize == 4) {
        uint32_t u;
        memcpy(&u, p, 4);
        if (bswap) {
            u = bswap32_u(u);
        }
        if (is_unsigned) {
            *is_neg = 0;
            *mag = u;
        } else {
            int32_t v = (int32_t)u;
            if (v < 0) {
                *is_neg = 1;
                *mag = (uint64_t)(uint32_t)(0u - u);
            } else {
                *is_neg = 0;
                *mag = (uint64_t)v;
            }
        }
    } else {
        uint64_t u;
        memcpy(&u, p, 8);
        if (bswap) {
            u = bswap64_u(u);
        }
        if (is_unsigned) {
            *is_neg = 0;
            *mag = u;
        } else {
            int64_t v = (int64_t)u;
            if (v < 0) {
                *is_neg = 1;
                *mag = 0ull - u;
            } else {
                *is_neg = 0;
                *mag = u;
            }
        }
    }
}

static size_t
format_flare_samples_row(
    unsigned char *dst,
    Py_ssize_t v,
    Py_ssize_t n_samples,
    const char *gt_base,
    int gt_itemsize,
    int gt_unsigned,
    int gt_bswap,
    const char *lai_base,
    int lai_itemsize,
    int lai_unsigned,
    int lai_bswap
)
{
    unsigned char *start = dst;
    if (gt_itemsize == 1 && !gt_unsigned && lai_itemsize == 1 && lai_unsigned) {
        const int8_t *gt_row = (const int8_t *)(gt_base + v * n_samples * 2);
        const uint8_t *lai_row = (const uint8_t *)(lai_base + v * n_samples * 2);
        for (Py_ssize_t s = 0; s < n_samples; s++) {
            int g0 = gt_row[2 * s];
            int g1 = gt_row[2 * s + 1];
            uint8_t an1 = lai_row[2 * s];
            uint8_t an2 = lai_row[2 * s + 1];
            if (g0 >= -1 && g0 <= 9 && g1 >= -1 && g1 <= 9 && an1 <= 9u && an2 <= 9u) {
                dst[0] = g0 < 0 ? '.' : (unsigned char)('0' + g0);
                dst[1] = '|';
                dst[2] = g1 < 0 ? '.' : (unsigned char)('0' + g1);
                dst[3] = ':';
                dst[4] = (unsigned char)('0' + an1);
                dst[5] = ':';
                dst[6] = (unsigned char)('0' + an2);
                dst[7] = '\t';
                dst += 8;
            } else {
                dst = append_gt_allele(dst, g0 < 0, g0 < 0 ? 0u : (uint64_t)g0);
                *dst++ = '|';
                dst = append_gt_allele(dst, g1 < 0, g1 < 0 ? 0u : (uint64_t)g1);
                *dst++ = ':';
                dst = append_uint64(dst, (uint64_t)an1);
                *dst++ = ':';
                dst = append_uint64(dst, (uint64_t)an2);
                *dst++ = '\t';
            }
        }
    } else {
        const char *gt_row = gt_base + v * n_samples * 2 * gt_itemsize;
        const char *lai_row = lai_base + v * n_samples * 2 * lai_itemsize;
        for (Py_ssize_t s = 0; s < n_samples; s++) {
            int g0_neg, g1_neg, a1_neg, a2_neg;
            uint64_t g0_mag, g1_mag, a1_mag, a2_mag;
            read_int_elem(gt_row + (2 * s) * gt_itemsize, gt_itemsize, gt_unsigned, gt_bswap, &g0_neg, &g0_mag);
            read_int_elem(gt_row + (2 * s + 1) * gt_itemsize, gt_itemsize, gt_unsigned, gt_bswap, &g1_neg, &g1_mag);
            read_int_elem(lai_row + (2 * s) * lai_itemsize, lai_itemsize, lai_unsigned, lai_bswap, &a1_neg, &a1_mag);
            read_int_elem(lai_row + (2 * s + 1) * lai_itemsize, lai_itemsize, lai_unsigned, lai_bswap, &a2_neg, &a2_mag);

            if ((g0_neg || g0_mag <= 9u) && (g1_neg || g1_mag <= 9u) &&
                !a1_neg && a1_mag <= 9u && !a2_neg && a2_mag <= 9u) {
                dst[0] = g0_neg ? '.' : (unsigned char)('0' + g0_mag);
                dst[1] = '|';
                dst[2] = g1_neg ? '.' : (unsigned char)('0' + g1_mag);
                dst[3] = ':';
                dst[4] = (unsigned char)('0' + a1_mag);
                dst[5] = ':';
                dst[6] = (unsigned char)('0' + a2_mag);
                dst[7] = '\t';
                dst += 8;
            } else {
                dst = append_gt_allele(dst, g0_neg, g0_mag);
                *dst++ = '|';
                dst = append_gt_allele(dst, g1_neg, g1_mag);
                *dst++ = ':';
                dst = append_signed_mag(dst, a1_neg, a1_mag);
                *dst++ = ':';
                dst = append_signed_mag(dst, a2_neg, a2_mag);
                *dst++ = '\t';
            }
        }
    }
    dst[-1] = '\n';
    return (size_t)(dst - start);
}

static PyObject *
write_vcf_records(PyObject *self, PyObject *args)
{
    const char *filename;
    Py_buffer header_view = {0};
    Py_buffer prefix_view = {0};
    Py_buffer offsets_view = {0};
    Py_buffer gt_view = {0};
    PyObject *offsets_obj;
    PyObject *gt_obj;
    int phased;
    int bgzf;
    int threads;
    int have_offsets = 0;
    int have_gt = 0;

    (void)self;

    if (!PyArg_ParseTuple(
            args,
            "sy*y*OOiii",
            &filename,
            &header_view,
            &prefix_view,
            &offsets_obj,
            &gt_obj,
            &phased,
            &bgzf,
            &threads)) {
        return NULL;
    }

    if (PyObject_GetBuffer(offsets_obj, &offsets_view, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        goto fail_buffers;
    }
    have_offsets = 1;
    Py_ssize_t n_variants = 0;
    if (validate_offsets_buffer(&offsets_view, &n_variants) < 0) {
        goto fail_buffers;
    }

    Py_ssize_t n_samples = 0;
    int gt_itemsize = 0;
    int gt_unsigned = 0;
    int gt_bswap = 0;
    if (gt_obj != Py_None) {
        if (PyObject_GetBuffer(gt_obj, &gt_view, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
            goto fail_buffers;
        }
        have_gt = 1;
        if (gt_view.ndim != 3 || gt_view.shape[0] != n_variants || gt_view.shape[2] != 2) {
            PyErr_SetString(PyExc_ValueError, "genotypes must have shape (n_variants, n_samples, 2).");
            goto fail_buffers;
        }
        if (parse_int_buffer_format(&gt_view, "genotypes", &gt_itemsize, &gt_unsigned, &gt_bswap) < 0) {
            goto fail_buffers;
        }
        n_samples = gt_view.shape[1];
    }

    OutputSink sink;
    if (sink_init(&sink, filename, bgzf, threads) < 0) {
        goto fail_buffers;
    }

    uint32_t lut[256];
    memset(lut, 0, sizeof(lut));
    unsigned char sep_ch = phased ? '|' : '/';
    unsigned char allele_chars[11] = {'.', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
    for (int i0 = 0; i0 < 11; i0++) {
        for (int i1 = 0; i1 < 11; i1++) {
            unsigned char cell[4] = {allele_chars[i0], sep_ch, allele_chars[i1], '\t'};
            uint32_t word;
            memcpy(&word, cell, 4);
            lut[(i0 << 4) | i1] = word;
        }
    }

    size_t row_cap = (size_t)n_samples * 44u + 64u;
    unsigned char *row_buf = NULL;
    if (n_samples > 0) {
        row_buf = (unsigned char *)malloc(row_cap);
        if (row_buf == NULL) {
            sink_cleanup(&sink);
            PyErr_NoMemory();
            goto fail_buffers;
        }
    }

    const unsigned char *hdr_ptr = (const unsigned char *)header_view.buf;
    size_t hdr_len = (size_t)header_view.len;
    const unsigned char *pref_ptr = (const unsigned char *)prefix_view.buf;
    size_t pref_total = (size_t)prefix_view.len;
    const int64_t *offsets = (const int64_t *)offsets_view.buf;
    const char *gt_base = have_gt ? (const char *)gt_view.buf : NULL;

    int status = 0;

    Py_BEGIN_ALLOW_THREADS
    status = sink_write(&sink, hdr_ptr, hdr_len);
    for (Py_ssize_t v = 0; v < n_variants && status == 0; v++) {
        int64_t p_start = offsets[v];
        int64_t p_end = offsets[v + 1];
        if (p_start < 0 || p_end < p_start || (size_t)p_end > pref_total) {
            status = -3;
            break;
        }
        status = sink_write(&sink, pref_ptr + p_start, (size_t)(p_end - p_start));
        if (status < 0 || n_samples == 0) {
            continue;
        }

        unsigned char *dst = row_buf;
        if (gt_itemsize == 1 && !gt_unsigned) {
            const int8_t *row8 = (const int8_t *)(gt_base + v * n_samples * 2);
            for (Py_ssize_t s = 0; s < n_samples; s++) {
                int a0 = row8[2 * s];
                int a1 = row8[2 * s + 1];
                if ((unsigned)(a0 + 1) <= 10u && (unsigned)(a1 + 1) <= 10u) {
                    uint32_t w = lut[((a0 + 1) << 4) | (a1 + 1)];
                    memcpy(dst, &w, 4);
                    dst += 4;
                } else if (a1 == -2) {
                    dst = append_gt_allele(dst, a0 < 0, a0 < 0 ? 0u : (uint64_t)a0);
                    *dst++ = '\t';
                } else {
                    dst = append_gt_allele(dst, a0 < 0, a0 < 0 ? 0u : (uint64_t)a0);
                    *dst++ = sep_ch;
                    dst = append_gt_allele(dst, a1 < 0, a1 < 0 ? 0u : (uint64_t)a1);
                    *dst++ = '\t';
                }
            }
        } else {
            const char *gt_row = gt_base + v * n_samples * 2 * gt_itemsize;
            for (Py_ssize_t s = 0; s < n_samples; s++) {
                int a0_neg, a1_neg;
                uint64_t a0_mag, a1_mag;
                read_int_elem(gt_row + (2 * s) * gt_itemsize, gt_itemsize, gt_unsigned, gt_bswap, &a0_neg, &a0_mag);
                read_int_elem(gt_row + (2 * s + 1) * gt_itemsize, gt_itemsize, gt_unsigned, gt_bswap, &a1_neg, &a1_mag);
                if (a1_neg && a1_mag == 2u) {
                    dst = append_gt_allele(dst, a0_neg, a0_mag);
                    *dst++ = '\t';
                } else if ((a0_neg || a0_mag <= 9u) && (a1_neg || a1_mag <= 9u)) {
                    int idx0 = a0_neg ? 0 : (int)(a0_mag + 1u);
                    int idx1 = a1_neg ? 0 : (int)(a1_mag + 1u);
                    uint32_t w = lut[(idx0 << 4) | idx1];
                    memcpy(dst, &w, 4);
                    dst += 4;
                } else {
                    dst = append_gt_allele(dst, a0_neg, a0_mag);
                    *dst++ = sep_ch;
                    dst = append_gt_allele(dst, a1_neg, a1_mag);
                    *dst++ = '\t';
                }
            }
        }
        dst[-1] = '\n';
        status = sink_write(&sink, row_buf, (size_t)(dst - row_buf));
    }
    if (status == 0) {
        status = sink_finish(&sink);
    }
    Py_END_ALLOW_THREADS

    int saved_errno = sink.io_errno;
    free(row_buf);
    sink_cleanup(&sink);
    if (have_gt) {
        PyBuffer_Release(&gt_view);
    }
    PyBuffer_Release(&offsets_view);
    PyBuffer_Release(&prefix_view);
    PyBuffer_Release(&header_view);

    if (status == -2) {
        errno = saved_errno;
        PyErr_SetFromErrnoWithFilename(PyExc_OSError, filename);
        return NULL;
    }
    if (status == -3) {
        PyErr_SetString(PyExc_ValueError, "Invalid prefix_offsets slice in VCF writer.");
        return NULL;
    }
    if (status < 0) {
        PyErr_SetString(PyExc_RuntimeError, "BGZF compression failed while writing VCF.");
        return NULL;
    }
    Py_RETURN_NONE;

fail_buffers:
    if (have_gt) {
        PyBuffer_Release(&gt_view);
    }
    if (have_offsets) {
        PyBuffer_Release(&offsets_view);
    }
    PyBuffer_Release(&prefix_view);
    PyBuffer_Release(&header_view);
    return NULL;
}

static PyObject *
write_flare_vcf(PyObject *self, PyObject *args)
{
    const char *filename;
    Py_buffer header_view = {0};
    Py_buffer prefix_view = {0};
    Py_buffer offsets_view = {0};
    PyObject *offsets_obj;
    PyObject *gt_obj;
    PyObject *lai_obj;
    Py_buffer gt_view = {0};
    Py_buffer lai_view = {0};
    int bgzf;
    int threads;
    int have_offsets = 0;
    int have_gt = 0;
    int have_lai = 0;

    (void)self;

    if (!PyArg_ParseTuple(
            args,
            "sy*y*OOOii",
            &filename,
            &header_view,
            &prefix_view,
            &offsets_obj,
            &gt_obj,
            &lai_obj,
            &bgzf,
            &threads)) {
        return NULL;
    }

    if (PyObject_GetBuffer(offsets_obj, &offsets_view, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        goto fail_flare;
    }
    have_offsets = 1;
    Py_ssize_t n_variants = 0;
    if (validate_offsets_buffer(&offsets_view, &n_variants) < 0) {
        goto fail_flare;
    }

    if (PyObject_GetBuffer(gt_obj, &gt_view, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        goto fail_flare;
    }
    have_gt = 1;
    if (PyObject_GetBuffer(lai_obj, &lai_view, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        goto fail_flare;
    }
    have_lai = 1;

    if (gt_view.ndim != 3 || gt_view.shape[0] != n_variants || gt_view.shape[2] != 2) {
        PyErr_SetString(PyExc_ValueError, "FLARE genotypes must have shape (n_windows, n_samples, 2).");
        goto fail_flare;
    }
    Py_ssize_t n_samples = gt_view.shape[1];
    if (lai_view.ndim != 2 || lai_view.shape[0] != n_variants || lai_view.shape[1] != 2 * n_samples) {
        PyErr_SetString(PyExc_ValueError, "FLARE lai must have shape (n_windows, 2 * n_samples).");
        goto fail_flare;
    }

    int gt_itemsize = 0, gt_unsigned = 0, gt_bswap = 0;
    int lai_itemsize = 0, lai_unsigned = 0, lai_bswap = 0;
    if (parse_int_buffer_format(&gt_view, "FLARE genotypes", &gt_itemsize, &gt_unsigned, &gt_bswap) < 0) {
        goto fail_flare;
    }
    if (parse_int_buffer_format(&lai_view, "FLARE lai", &lai_itemsize, &lai_unsigned, &lai_bswap) < 0) {
        goto fail_flare;
    }

    OutputSink sink;
    if (sink_init(&sink, filename, bgzf, threads) < 0) {
        goto fail_flare;
    }

    size_t row_cap = (size_t)n_samples * 96u + 64u;
    unsigned char *row_buf = NULL;
    if (n_samples > 0) {
        row_buf = (unsigned char *)malloc(row_cap);
        if (row_buf == NULL) {
            sink_cleanup(&sink);
            PyErr_NoMemory();
            goto fail_flare;
        }
    }

    const unsigned char *hdr_ptr = (const unsigned char *)header_view.buf;
    size_t hdr_len = (size_t)header_view.len;
    const unsigned char *pref_ptr = (const unsigned char *)prefix_view.buf;
    size_t pref_total = (size_t)prefix_view.len;
    const int64_t *offsets = (const int64_t *)offsets_view.buf;
    const char *gt_base = (const char *)gt_view.buf;
    const char *lai_base = (const char *)lai_view.buf;

    int status = 0;

    Py_BEGIN_ALLOW_THREADS
    status = sink_write(&sink, hdr_ptr, hdr_len);
    for (Py_ssize_t v = 0; v < n_variants && status == 0; v++) {
        int64_t p_start = offsets[v];
        int64_t p_end = offsets[v + 1];
        if (p_start < 0 || p_end < p_start || (size_t)p_end > pref_total) {
            status = -3;
            break;
        }
        status = sink_write(&sink, pref_ptr + p_start, (size_t)(p_end - p_start));
        if (status < 0 || n_samples == 0) {
            continue;
        }

        size_t row_len = format_flare_samples_row(
            row_buf,
            v,
            n_samples,
            gt_base,
            gt_itemsize,
            gt_unsigned,
            gt_bswap,
            lai_base,
            lai_itemsize,
            lai_unsigned,
            lai_bswap
        );
        status = sink_write(&sink, row_buf, row_len);
    }
    if (status == 0) {
        status = sink_finish(&sink);
    }
    Py_END_ALLOW_THREADS

    int saved_errno = sink.io_errno;
    free(row_buf);
    sink_cleanup(&sink);
    PyBuffer_Release(&lai_view);
    PyBuffer_Release(&gt_view);
    PyBuffer_Release(&offsets_view);
    PyBuffer_Release(&prefix_view);
    PyBuffer_Release(&header_view);

    if (status == -2) {
        errno = saved_errno;
        PyErr_SetFromErrnoWithFilename(PyExc_OSError, filename);
        return NULL;
    }
    if (status == -3) {
        PyErr_SetString(PyExc_ValueError, "Invalid prefix_offsets slice in FLARE writer.");
        return NULL;
    }
    if (status < 0) {
        PyErr_SetString(PyExc_RuntimeError, "BGZF compression failed while writing FLARE VCF.");
        return NULL;
    }
    Py_RETURN_NONE;

fail_flare:
    if (have_lai) {
        PyBuffer_Release(&lai_view);
    }
    if (have_gt) {
        PyBuffer_Release(&gt_view);
    }
    if (have_offsets) {
        PyBuffer_Release(&offsets_view);
    }
    PyBuffer_Release(&prefix_view);
    PyBuffer_Release(&header_view);
    return NULL;
}

static PyObject *
encode_flare_chunk(PyObject *self, PyObject *args)
{
    Py_buffer prefix_view = {0};
    Py_buffer offsets_view = {0};
    Py_buffer gt_view = {0};
    Py_buffer lai_view = {0};
    PyObject *offsets_obj;
    PyObject *gt_obj;
    PyObject *lai_obj;
    Py_ssize_t row_start;
    Py_ssize_t row_stop;
    int have_offsets = 0;
    int have_gt = 0;
    int have_lai = 0;

    (void)self;

    if (!PyArg_ParseTuple(
            args,
            "y*OOOnn",
            &prefix_view,
            &offsets_obj,
            &gt_obj,
            &lai_obj,
            &row_start,
            &row_stop)) {
        return NULL;
    }

    if (PyObject_GetBuffer(offsets_obj, &offsets_view, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        goto fail_chunk;
    }
    have_offsets = 1;
    Py_ssize_t n_variants = 0;
    if (validate_offsets_buffer(&offsets_view, &n_variants) < 0) {
        goto fail_chunk;
    }
    if (row_start < 0 || row_stop < row_start || row_stop > n_variants) {
        PyErr_SetString(PyExc_ValueError, "Invalid row_start/row_stop slice in encode_flare_chunk.");
        goto fail_chunk;
    }

    if (PyObject_GetBuffer(gt_obj, &gt_view, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        goto fail_chunk;
    }
    have_gt = 1;
    if (PyObject_GetBuffer(lai_obj, &lai_view, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        goto fail_chunk;
    }
    have_lai = 1;

    if (gt_view.ndim != 3 || gt_view.shape[0] != n_variants || gt_view.shape[2] != 2) {
        PyErr_SetString(PyExc_ValueError, "FLARE genotypes must have shape (n_windows, n_samples, 2).");
        goto fail_chunk;
    }
    Py_ssize_t n_samples = gt_view.shape[1];
    if (lai_view.ndim != 2 || lai_view.shape[0] != n_variants || lai_view.shape[1] != 2 * n_samples) {
        PyErr_SetString(PyExc_ValueError, "FLARE lai must have shape (n_windows, 2 * n_samples).");
        goto fail_chunk;
    }

    int gt_itemsize = 0, gt_unsigned = 0, gt_bswap = 0;
    int lai_itemsize = 0, lai_unsigned = 0, lai_bswap = 0;
    if (parse_int_buffer_format(&gt_view, "FLARE genotypes", &gt_itemsize, &gt_unsigned, &gt_bswap) < 0) {
        goto fail_chunk;
    }
    if (parse_int_buffer_format(&lai_view, "FLARE lai", &lai_itemsize, &lai_unsigned, &lai_bswap) < 0) {
        goto fail_chunk;
    }

    if (row_start == row_stop) {
        PyBuffer_Release(&lai_view);
        PyBuffer_Release(&gt_view);
        PyBuffer_Release(&offsets_view);
        PyBuffer_Release(&prefix_view);
        return PyBytes_FromStringAndSize("", 0);
    }

    const unsigned char *pref_ptr = (const unsigned char *)prefix_view.buf;
    size_t pref_total = (size_t)prefix_view.len;
    const int64_t *offsets = (const int64_t *)offsets_view.buf;
    int64_t p_first = offsets[row_start];
    int64_t p_last = offsets[row_stop];
    if (p_first < 0 || p_last < p_first || (size_t)p_last > pref_total) {
        PyErr_SetString(PyExc_ValueError, "Invalid prefix_offsets slice in encode_flare_chunk.");
        goto fail_chunk;
    }

    size_t n_rows = (size_t)(row_stop - row_start);
    size_t max_bytes = (size_t)(p_last - p_first) + n_rows * ((size_t)n_samples * 96u + 16u);
    unsigned char *buf = (unsigned char *)malloc(max_bytes);
    if (buf == NULL) {
        PyErr_NoMemory();
        goto fail_chunk;
    }

    const char *gt_base = (const char *)gt_view.buf;
    const char *lai_base = (const char *)lai_view.buf;
    size_t used = 0;
    size_t row_max_bytes = (size_t)n_samples * 96u + 16u;
    int64_t prev_end = p_first;
    int bad_offsets = 0;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t v = row_start; v < row_stop; v++) {
        int64_t p_start = offsets[v];
        int64_t p_end = offsets[v + 1];
        if (p_start != prev_end || p_end < p_start || p_end > p_last || (size_t)p_end > pref_total) {
            bad_offsets = 1;
            break;
        }
        prev_end = p_end;
        size_t plen = (size_t)(p_end - p_start);
        if (plen > max_bytes - used || (n_samples > 0 && row_max_bytes > max_bytes - used - plen)) {
            bad_offsets = 1;
            break;
        }
        memcpy(buf + used, pref_ptr + p_start, plen);
        used += plen;
        if (n_samples > 0) {
            used += format_flare_samples_row(
                buf + used,
                v,
                n_samples,
                gt_base,
                gt_itemsize,
                gt_unsigned,
                gt_bswap,
                lai_base,
                lai_itemsize,
                lai_unsigned,
                lai_bswap
            );
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&lai_view);
    PyBuffer_Release(&gt_view);
    PyBuffer_Release(&offsets_view);
    PyBuffer_Release(&prefix_view);

    if (bad_offsets) {
        free(buf);
        PyErr_SetString(PyExc_ValueError, "Invalid prefix_offsets slice in encode_flare_chunk.");
        return NULL;
    }

    PyObject *res = PyBytes_FromStringAndSize((const char *)buf, (Py_ssize_t)used);
    free(buf);
    return res;

fail_chunk:
    if (have_lai) {
        PyBuffer_Release(&lai_view);
    }
    if (have_gt) {
        PyBuffer_Release(&gt_view);
    }
    if (have_offsets) {
        PyBuffer_Release(&offsets_view);
    }
    PyBuffer_Release(&prefix_view);
    return NULL;
}

static PyMethodDef VcfWriteMethods[] = {
    {
        "write_vcf_records",
        write_vcf_records,
        METH_VARARGS,
        "Write plain or BGZF-compressed VCF records directly from contiguous buffers."
    },
    {
        "write_flare_vcf",
        write_flare_vcf,
        METH_VARARGS,
        "Write plain or BGZF-compressed FLARE local-ancestry VCF records from contiguous buffers."
    },
    {
        "encode_flare_chunk",
        encode_flare_chunk,
        METH_VARARGS,
        "Encode a contiguous slice of FLARE VCF records into UTF-8 bytes."
    },
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef vcfwritemodule = {
    PyModuleDef_HEAD_INIT,
    "_vcf",
    NULL,
    -1,
    VcfWriteMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC
PyInit__vcf(void)
{
    return PyModule_Create(&vcfwritemodule);
}
