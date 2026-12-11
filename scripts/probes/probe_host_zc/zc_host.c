#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <musa_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

static const size_t SIZES[] = {4096, 65536, 1048576, 16777216};
static const char *SIZE_NAMES[] = {"4KiB", "64KiB", "1MiB", "16MiB"};
static const int NUM_SIZES = 4;

#define WARMUP_ITERS 10
#define BENCH_ITERS 120
#define ROW_BYTES 264
#define TABLE_ROWS 500000

static inline double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b) {
  double da = *(const double *)a;
  double db = *(const double *)b;
  return (da > db) - (da < db);
}

static inline uint32_t pat1(size_t i) {
  return 0x13579BDFu ^ (uint32_t)(i * 2654435761u);
}

static inline uint32_t pat2(size_t i) {
  return 0x2468ACE0u ^ (uint32_t)(i * 2246822519u);
}

static void fill_pat(uint32_t *buf, size_t n, int round) {
  if (round == 1) {
    for (size_t i = 0; i < n; ++i) buf[i] = pat1(i);
  } else {
    for (size_t i = 0; i < n; ++i) buf[i] = pat2(i);
  }
}

static size_t verify_pat(const uint32_t *buf, size_t n, int round) {
  size_t bad = 0;
  if (round == 1) {
    for (size_t i = 0; i < n; ++i) {
      if (buf[i] != pat1(i)) ++bad;
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      if (buf[i] != pat2(i)) ++bad;
    }
  }
  return bad;
}

__global__ void k_copy_words(const uint32_t *__restrict__ src,
                             uint32_t *__restrict__ dst, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    dst[i] = src[i];
  }
}

__global__ void k_gather_rows(const uint8_t *__restrict__ table,
                              const int64_t *__restrict__ indices,
                              uint8_t *__restrict__ out, int K, int row_bytes) {
  int row = blockIdx.x;
  if (row >= K) return;
  int words = row_bytes / 4;
  const uint32_t *src =
      (const uint32_t *)(table + (size_t)indices[row] * (size_t)row_bytes);
  uint32_t *dst = (uint32_t *)(out + (size_t)row * (size_t)row_bytes);
  for (int w = threadIdx.x; w < words; w += blockDim.x) {
    dst[w] = src[w];
  }
}

static void launch_copy(const void *src, void *dst, size_t n,
                        musaStream_t stream) {
  int block = 256;
  int grid = (int)((n + (size_t)block - 1) / (size_t)block);
  if (grid < 1) grid = 1;
  if (grid > 240) grid = 240;
  k_copy_words<<<grid, block, 0, stream>>>((const uint32_t *)src,
                                           (uint32_t *)dst, n);
}

static int init_device(int set_map_flag) {
  if (set_map_flag) {
    musaError_t ef = musaSetDeviceFlags(musaDeviceMapHost);
    if (ef != musaSuccess) {
      fprintf(stderr, "WARN: musaSetDeviceFlags(musaDeviceMapHost) rc=%d (%s)\n",
              (int)ef, musaGetErrorString(ef));
    }
  }
  musaError_t ed = musaSetDevice(0);
  if (ed != musaSuccess) {
    fprintf(stderr, "ERR: musaSetDevice(0) rc=%d (%s)\n", (int)ed,
            musaGetErrorString(ed));
    return -1;
  }
  return 0;
}

typedef struct {
  int ok;
  musaError_t err;
  size_t bad1;
  size_t bad2;
  double med_us;
  double p95_us;
  double gbps;
} BenchRes;

static BenchRes run_kernel_read_bench(void *h_cpu, const void *dev_src,
                                      void *d_buf, uint32_t *h_verify,
                                      size_t sz, musaStream_t stream,
                                      int iters) {
  BenchRes r = {0, musaSuccess, 0, 0, 0.0, 0.0, 0.0};
  size_t n = sz / sizeof(uint32_t);
  musaError_t e;

  // Round 1
  e = musaMemset(d_buf, 0xEF, sz);
  if (e != musaSuccess) { r.err = e; return r; }
  fill_pat((uint32_t *)h_cpu, n, 1);
  __sync_synchronize();
  launch_copy(dev_src, d_buf, n, stream);
  e = musaGetLastError();
  if (e != musaSuccess) { r.err = e; return r; }
  e = musaStreamSynchronize(stream);
  if (e != musaSuccess) { r.err = e; return r; }
  e = musaMemcpy(h_verify, d_buf, sz, musaMemcpyDeviceToHost);
  if (e != musaSuccess) { r.err = e; return r; }
  r.bad1 = verify_pat(h_verify, n, 1);

  // Round 2
  e = musaMemset(d_buf, 0xAA, sz);
  if (e != musaSuccess) { r.err = e; return r; }
  fill_pat((uint32_t *)h_cpu, n, 2);
  __sync_synchronize();
  launch_copy(dev_src, d_buf, n, stream);
  e = musaGetLastError();
  if (e != musaSuccess) { r.err = e; return r; }
  e = musaStreamSynchronize(stream);
  if (e != musaSuccess) { r.err = e; return r; }
  e = musaMemcpy(h_verify, d_buf, sz, musaMemcpyDeviceToHost);
  if (e != musaSuccess) { r.err = e; return r; }
  r.bad2 = verify_pat(h_verify, n, 2);

  if (r.bad1 != 0 || r.bad2 != 0) return r;
  r.ok = 1;

  for (int i = 0; i < WARMUP_ITERS; ++i) {
    launch_copy(dev_src, d_buf, n, stream);
    e = musaStreamSynchronize(stream);
    if (e != musaSuccess) { r.ok = 0; r.err = e; return r; }
  }

  double *samples = (double *)malloc((size_t)iters * sizeof(double));
  for (int i = 0; i < iters; ++i) {
    double t0 = now_us();
    launch_copy(dev_src, d_buf, n, stream);
    e = musaStreamSynchronize(stream);
    double t1 = now_us();
    if (e != musaSuccess) {
      free(samples);
      r.ok = 0;
      r.err = e;
      return r;
    }
    samples[i] = t1 - t0;
  }
  qsort(samples, (size_t)iters, sizeof(double), cmp_double);
  r.med_us = samples[iters / 2];
  r.p95_us = samples[(int)(iters * 0.95)];
  r.gbps = (double)sz / (r.med_us * 1e3);
  free(samples);
  return r;
}

static BenchRes run_kernel_write_bench(void *h_cpu, void *dev_dst, void *d_buf,
                                       uint32_t *h_stage, size_t sz,
                                       musaStream_t stream, int iters) {
  BenchRes r = {0, musaSuccess, 0, 0, 0.0, 0.0, 0.0};
  size_t n = sz / sizeof(uint32_t);
  musaError_t e;

  // Round 1
  for (size_t i = 0; i < n; ++i) ((uint32_t *)h_cpu)[i] = 0xCAFEBABEu;
  __sync_synchronize();
  fill_pat(h_stage, n, 1);
  e = musaMemcpy(d_buf, h_stage, sz, musaMemcpyHostToDevice);
  if (e != musaSuccess) { r.err = e; return r; }
  launch_copy(d_buf, dev_dst, n, stream);
  e = musaGetLastError();
  if (e != musaSuccess) { r.err = e; return r; }
  e = musaStreamSynchronize(stream);
  if (e != musaSuccess) { r.err = e; return r; }
  r.bad1 = verify_pat((const uint32_t *)h_cpu, n, 1);

  // Round 2
  for (size_t i = 0; i < n; ++i) ((uint32_t *)h_cpu)[i] = 0xFEEDFACEu;
  __sync_synchronize();
  fill_pat(h_stage, n, 2);
  e = musaMemcpy(d_buf, h_stage, sz, musaMemcpyHostToDevice);
  if (e != musaSuccess) { r.err = e; return r; }
  launch_copy(d_buf, dev_dst, n, stream);
  e = musaGetLastError();
  if (e != musaSuccess) { r.err = e; return r; }
  e = musaStreamSynchronize(stream);
  if (e != musaSuccess) { r.err = e; return r; }
  r.bad2 = verify_pat((const uint32_t *)h_cpu, n, 2);

  if (r.bad1 != 0 || r.bad2 != 0) return r;
  r.ok = 1;

  for (int i = 0; i < WARMUP_ITERS; ++i) {
    launch_copy(d_buf, dev_dst, n, stream);
    e = musaStreamSynchronize(stream);
    if (e != musaSuccess) { r.ok = 0; r.err = e; return r; }
  }

  double *samples = (double *)malloc((size_t)iters * sizeof(double));
  for (int i = 0; i < iters; ++i) {
    double t0 = now_us();
    launch_copy(d_buf, dev_dst, n, stream);
    e = musaStreamSynchronize(stream);
    double t1 = now_us();
    if (e != musaSuccess) {
      free(samples);
      r.ok = 0;
      r.err = e;
      return r;
    }
    samples[i] = t1 - t0;
  }
  qsort(samples, (size_t)iters, sizeof(double), cmp_double);
  r.med_us = samples[iters / 2];
  r.p95_us = samples[(int)(iters * 0.95)];
  r.gbps = (double)sz / (r.med_us * 1e3);
  free(samples);
  return r;
}

static void print_res(const char *case_name, const char *dir, const char *sz_name,
                      const BenchRes *r) {
  if (r->ok) {
    printf("RESULT|%s|%s|%s|PASS|rc=0|bad=%zu,%zu|med_us=%.2f|p95_us=%.2f|gbps=%.3f\n",
           case_name, dir, sz_name, r->bad1, r->bad2, r->med_us, r->p95_us, r->gbps);
  } else {
    printf("RESULT|%s|%s|%s|FAIL|rc=%d(%s)|bad=%zu,%zu|med_us=-|p95_us=-|gbps=-\n",
           case_name, dir, sz_name, (int)r->err, musaGetErrorString(r->err),
           r->bad1, r->bad2);
  }
  fflush(stdout);
}

static int case_props(void) {
  if (init_device(1) != 0) return 1;
  struct musaDeviceProp p;
  musaError_t e = musaGetDeviceProperties(&p, 0);
  printf("PROPS|rc=%d|name=%s|arch=%d.%d|totalMemMiB=%.1f|mp=%d|canMapHost=%d|"
         "unified=%d|managed=%d|pageable=%d|canUseHostPtrForReg=%d|"
         "concurrentManaged=%d|hostNativeAtomic=%d\n",
         (int)e, p.name, p.major, p.minor, p.totalGlobalMem / (1024.0 * 1024.0),
         p.multiProcessorCount, p.canMapHostMemory, p.unifiedAddressing,
         p.managedMemory, p.pageableMemoryAccess,
         p.canUseHostPointerForRegisteredMem, p.concurrentManagedAccess,
         p.hostNativeAtomicSupported);
  return 0;
}

static void print_ptr_attrs(const char *tag, void *h_ptr, void *d_ptr) {
  struct musaPointerAttributes ah, ad;
  memset(&ah, 0, sizeof(ah));
  memset(&ad, 0, sizeof(ad));
  musaError_t eh = musaPointerGetAttributes(&ah, h_ptr);
  musaError_t ed = d_ptr ? musaPointerGetAttributes(&ad, d_ptr) : musaSuccess;
  printf("PTR|%s|h=%p|d=%p|same=%d|attr_h_rc=%d(type=%d,dev=%d)|attr_d_rc=%d(type=%d,dev=%d)\n",
         tag, h_ptr, d_ptr, (h_ptr == d_ptr), (int)eh, (int)ah.type, ah.device,
         (int)ed, (int)ad.type, ad.device);
  fflush(stdout);
}

static int run_registered_family(const char *case_name, int mode) {
  // mode: 0=reg_mapped_devptr, 1=reg_mapped_hostptr, 2=reg_default_devptr,
  //       3=hostalloc_mapped, 4=mmap_reg_mapped, 5=unreg_malloc, 6=unreg_mmap
  if (init_device(1) != 0) return 1;
  musaStream_t stream;
  if (musaStreamCreate(&stream) != musaSuccess) return 1;

  size_t max_sz = SIZES[NUM_SIZES - 1];
  void *d_buf = NULL;
  uint32_t *h_stage = NULL;
  if (musaMalloc(&d_buf, max_sz) != musaSuccess) return 1;
  if (posix_memalign((void **)&h_stage, 4096, max_sz) != 0) return 1;

  for (int si = 0; si < NUM_SIZES; ++si) {
    size_t sz = SIZES[si];
    void *h_mem = NULL;
    void *dev_ptr = NULL;
    int used_mmap = 0;
    int registered = 0;

    if (mode == 3) {
      musaError_t e = musaHostAlloc(&h_mem, sz, musaHostAllocMapped);
      if (e != musaSuccess) {
        BenchRes r = {0, e, 0, 0, 0, 0, 0};
        print_res(case_name, "READ", SIZE_NAMES[si], &r);
        print_res(case_name, "WRITE", SIZE_NAMES[si], &r);
        continue;
      }
      memset(h_mem, 0, sz);
      e = musaHostGetDevicePointer(&dev_ptr, h_mem, 0);
      if (si == 0) print_ptr_attrs(case_name, h_mem, dev_ptr);
      if (e != musaSuccess) {
        BenchRes r = {0, e, 0, 0, 0, 0, 0};
        print_res(case_name, "READ", SIZE_NAMES[si], &r);
        print_res(case_name, "WRITE", SIZE_NAMES[si], &r);
        musaFreeHost(h_mem);
        continue;
      }
    } else if (mode == 4 || mode == 6) {
      h_mem = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (h_mem == MAP_FAILED) return 1;
      used_mmap = 1;
      memset(h_mem, 0, sz);
      if (mode == 4) {
        musaError_t e = musaHostRegister(h_mem, sz, musaHostRegisterMapped);
        if (e != musaSuccess) {
          BenchRes r = {0, e, 0, 0, 0, 0, 0};
          print_res(case_name, "READ", SIZE_NAMES[si], &r);
          print_res(case_name, "WRITE", SIZE_NAMES[si], &r);
          munmap(h_mem, sz);
          continue;
        }
        registered = 1;
        e = musaHostGetDevicePointer(&dev_ptr, h_mem, 0);
        if (si == 0) print_ptr_attrs(case_name, h_mem, dev_ptr);
        if (e != musaSuccess) {
          BenchRes r = {0, e, 0, 0, 0, 0, 0};
          print_res(case_name, "READ", SIZE_NAMES[si], &r);
          print_res(case_name, "WRITE", SIZE_NAMES[si], &r);
          musaHostUnregister(h_mem);
          munmap(h_mem, sz);
          continue;
        }
      } else {
        dev_ptr = h_mem;
        if (si == 0) print_ptr_attrs(case_name, h_mem, dev_ptr);
      }
    } else {
      if (mode == 5) {
        h_mem = malloc(sz);
      } else {
        if (posix_memalign(&h_mem, 4096, sz) != 0) h_mem = NULL;
      }
      if (!h_mem) return 1;
      memset(h_mem, 0, sz);
      if (mode == 0 || mode == 1 || mode == 2) {
        unsigned int flags = (mode == 2) ? musaHostRegisterDefault : musaHostRegisterMapped;
        musaError_t e = musaHostRegister(h_mem, sz, flags);
        if (e != musaSuccess) {
          BenchRes r = {0, e, 0, 0, 0, 0, 0};
          print_res(case_name, "READ", SIZE_NAMES[si], &r);
          print_res(case_name, "WRITE", SIZE_NAMES[si], &r);
          free(h_mem);
          continue;
        }
        registered = 1;
        if (mode == 1) {
          dev_ptr = h_mem;
          if (si == 0) print_ptr_attrs(case_name, h_mem, dev_ptr);
        } else {
          e = musaHostGetDevicePointer(&dev_ptr, h_mem, 0);
          if (si == 0) print_ptr_attrs(case_name, h_mem, dev_ptr);
          if (e != musaSuccess) {
            BenchRes r = {0, e, 0, 0, 0, 0, 0};
            print_res(case_name, "READ", SIZE_NAMES[si], &r);
            print_res(case_name, "WRITE", SIZE_NAMES[si], &r);
            musaHostUnregister(h_mem);
            free(h_mem);
            continue;
          }
        }
      } else {
        dev_ptr = h_mem;
        if (si == 0) print_ptr_attrs(case_name, h_mem, dev_ptr);
      }
    }

    BenchRes rr = run_kernel_read_bench(h_mem, dev_ptr, d_buf, h_stage, sz,
                                        stream, BENCH_ITERS);
    print_res(case_name, "READ", SIZE_NAMES[si], &rr);

    // If READ failed due to device fault, skip WRITE in same process to report cleanly
    if (!rr.ok && rr.err != musaSuccess) {
      BenchRes rw = {0, rr.err, 0, 0, 0, 0, 0};
      print_res(case_name, "WRITE", SIZE_NAMES[si], &rw);
    } else {
      BenchRes rw = run_kernel_write_bench(h_mem, dev_ptr, d_buf, h_stage, sz,
                                           stream, BENCH_ITERS);
      print_res(case_name, "WRITE", SIZE_NAMES[si], &rw);
    }

    if (mode == 3) {
      musaFreeHost(h_mem);
    } else {
      if (registered) musaHostUnregister(h_mem);
      if (used_mmap) munmap(h_mem, sz);
      else free(h_mem);
    }
    if (!rr.ok && rr.err != musaSuccess) {
      // Context may be poisoned after illegal access; stop remaining sizes
      break;
    }
  }

  free(h_stage);
  musaFree(d_buf);
  musaStreamDestroy(stream);
  return 0;
}

static int case_memcpy_pinned(void) {
  if (init_device(0) != 0) return 1;
  musaStream_t stream;
  if (musaStreamCreate(&stream) != musaSuccess) return 1;
  size_t max_sz = SIZES[NUM_SIZES - 1];
  void *d_buf = NULL;
  void *h_pin = NULL;
  uint32_t *h_stage = NULL;
  if (musaMalloc(&d_buf, max_sz) != musaSuccess) return 1;
  if (musaHostAlloc(&h_pin, max_sz, musaHostAllocDefault) != musaSuccess) return 1;
  if (posix_memalign((void **)&h_stage, 4096, max_sz) != 0) return 1;
  memset(h_pin, 0, max_sz);

  for (int si = 0; si < NUM_SIZES; ++si) {
    size_t sz = SIZES[si];
    size_t n = sz / sizeof(uint32_t);
    musaError_t e;

    // H2D validate
    BenchRes r_h2d = {0, musaSuccess, 0, 0, 0, 0, 0};
    musaMemset(d_buf, 0xEF, sz);
    fill_pat((uint32_t *)h_pin, n, 1);
    e = musaMemcpyAsync(d_buf, h_pin, sz, musaMemcpyHostToDevice, stream);
    if (e == musaSuccess) e = musaStreamSynchronize(stream);
    if (e == musaSuccess) e = musaMemcpy(h_stage, d_buf, sz, musaMemcpyDeviceToHost);
    if (e != musaSuccess) { r_h2d.err = e; print_res("memcpy_pinned", "H2D", SIZE_NAMES[si], &r_h2d); continue; }
    r_h2d.bad1 = verify_pat(h_stage, n, 1);

    musaMemset(d_buf, 0xAA, sz);
    fill_pat((uint32_t *)h_pin, n, 2);
    e = musaMemcpyAsync(d_buf, h_pin, sz, musaMemcpyHostToDevice, stream);
    if (e == musaSuccess) e = musaStreamSynchronize(stream);
    if (e == musaSuccess) e = musaMemcpy(h_stage, d_buf, sz, musaMemcpyDeviceToHost);
    if (e != musaSuccess) { r_h2d.err = e; print_res("memcpy_pinned", "H2D", SIZE_NAMES[si], &r_h2d); continue; }
    r_h2d.bad2 = verify_pat(h_stage, n, 2);

    if (r_h2d.bad1 == 0 && r_h2d.bad2 == 0) {
      r_h2d.ok = 1;
      for (int i = 0; i < WARMUP_ITERS; ++i) {
        musaMemcpyAsync(d_buf, h_pin, sz, musaMemcpyHostToDevice, stream);
        musaStreamSynchronize(stream);
      }
      double samples[BENCH_ITERS];
      for (int i = 0; i < BENCH_ITERS; ++i) {
        double t0 = now_us();
        musaMemcpyAsync(d_buf, h_pin, sz, musaMemcpyHostToDevice, stream);
        musaStreamSynchronize(stream);
        double t1 = now_us();
        samples[i] = t1 - t0;
      }
      qsort(samples, BENCH_ITERS, sizeof(double), cmp_double);
      r_h2d.med_us = samples[BENCH_ITERS / 2];
      r_h2d.p95_us = samples[(int)(BENCH_ITERS * 0.95)];
      r_h2d.gbps = (double)sz / (r_h2d.med_us * 1e3);
    }
    print_res("memcpy_pinned", "H2D", SIZE_NAMES[si], &r_h2d);

    // D2H validate
    BenchRes r_d2h = {0, musaSuccess, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i) ((uint32_t *)h_pin)[i] = 0xCAFEBABEu;
    fill_pat(h_stage, n, 1);
    musaMemcpy(d_buf, h_stage, sz, musaMemcpyHostToDevice);
    e = musaMemcpyAsync(h_pin, d_buf, sz, musaMemcpyDeviceToHost, stream);
    if (e == musaSuccess) e = musaStreamSynchronize(stream);
    if (e != musaSuccess) { r_d2h.err = e; print_res("memcpy_pinned", "D2H", SIZE_NAMES[si], &r_d2h); continue; }
    r_d2h.bad1 = verify_pat((const uint32_t *)h_pin, n, 1);

    for (size_t i = 0; i < n; ++i) ((uint32_t *)h_pin)[i] = 0xFEEDFACEu;
    fill_pat(h_stage, n, 2);
    musaMemcpy(d_buf, h_stage, sz, musaMemcpyHostToDevice);
    e = musaMemcpyAsync(h_pin, d_buf, sz, musaMemcpyDeviceToHost, stream);
    if (e == musaSuccess) e = musaStreamSynchronize(stream);
    if (e != musaSuccess) { r_d2h.err = e; print_res("memcpy_pinned", "D2H", SIZE_NAMES[si], &r_d2h); continue; }
    r_d2h.bad2 = verify_pat((const uint32_t *)h_pin, n, 2);

    if (r_d2h.bad1 == 0 && r_d2h.bad2 == 0) {
      r_d2h.ok = 1;
      for (int i = 0; i < WARMUP_ITERS; ++i) {
        musaMemcpyAsync(h_pin, d_buf, sz, musaMemcpyDeviceToHost, stream);
        musaStreamSynchronize(stream);
      }
      double samples[BENCH_ITERS];
      for (int i = 0; i < BENCH_ITERS; ++i) {
        double t0 = now_us();
        musaMemcpyAsync(h_pin, d_buf, sz, musaMemcpyDeviceToHost, stream);
        musaStreamSynchronize(stream);
        double t1 = now_us();
        samples[i] = t1 - t0;
      }
      qsort(samples, BENCH_ITERS, sizeof(double), cmp_double);
      r_d2h.med_us = samples[BENCH_ITERS / 2];
      r_d2h.p95_us = samples[(int)(BENCH_ITERS * 0.95)];
      r_d2h.gbps = (double)sz / (r_d2h.med_us * 1e3);
    }
    print_res("memcpy_pinned", "D2H", SIZE_NAMES[si], &r_d2h);
  }

  free(h_stage);
  musaFreeHost(h_pin);
  musaFree(d_buf);
  musaStreamDestroy(stream);
  return 0;
}

static int case_managed(int host_dirty) {
  if (init_device(0) != 0) return 1;
  musaStream_t stream;
  if (musaStreamCreate(&stream) != musaSuccess) return 1;
  size_t max_sz = SIZES[NUM_SIZES - 1];
  void *d_buf = NULL;
  uint32_t *h_stage = NULL;
  if (musaMalloc(&d_buf, max_sz) != musaSuccess) return 1;
  if (posix_memalign((void **)&h_stage, 4096, max_sz) != 0) return 1;

  const char *cname = host_dirty ? "managed_host_dirty" : "managed_steady";

  for (int si = 0; si < NUM_SIZES; ++si) {
    size_t sz = SIZES[si];
    void *m_ptr = NULL;
    musaError_t e = musaMallocManaged(&m_ptr, sz, musaMemAttachGlobal);
    if (e != musaSuccess) {
      BenchRes r = {0, e, 0, 0, 0, 0, 0};
      print_res(cname, "READ", SIZE_NAMES[si], &r);
      if (!host_dirty) print_res(cname, "WRITE", SIZE_NAMES[si], &r);
      continue;
    }
    memset(m_ptr, 0, sz);

    if (!host_dirty) {
      BenchRes rr = run_kernel_read_bench(m_ptr, m_ptr, d_buf, h_stage, sz,
                                          stream, BENCH_ITERS);
      print_res(cname, "READ", SIZE_NAMES[si], &rr);
      BenchRes rw = run_kernel_write_bench(m_ptr, m_ptr, d_buf, h_stage, sz,
                                           stream, BENCH_ITERS);
      print_res(cname, "WRITE", SIZE_NAMES[si], &rw);
    } else {
      // First validate 2 rounds
      BenchRes rr = run_kernel_read_bench(m_ptr, m_ptr, d_buf, h_stage, sz,
                                          stream, 5);
      if (!rr.ok) {
        print_res(cname, "READ_DIRTY", SIZE_NAMES[si], &rr);
        musaFree(m_ptr);
        continue;
      }
      int iters = (sz >= 16777216) ? 30 : 100;
      double *samples = (double *)malloc((size_t)iters * sizeof(double));
      size_t n = sz / sizeof(uint32_t);
      volatile uint32_t *vp = (volatile uint32_t *)m_ptr;
      for (int i = 0; i < 3; ++i) {
        for (size_t off = 0; off < n; off += 1024) vp[off] = (uint32_t)(i + off);
        __sync_synchronize();
        launch_copy(m_ptr, d_buf, n, stream);
        musaStreamSynchronize(stream);
      }
      for (int i = 0; i < iters; ++i) {
        for (size_t off = 0; off < n; off += 1024) vp[off] = (uint32_t)(i + off);
        __sync_synchronize();
        double t0 = now_us();
        launch_copy(m_ptr, d_buf, n, stream);
        e = musaStreamSynchronize(stream);
        double t1 = now_us();
        if (e != musaSuccess) { rr.ok = 0; rr.err = e; break; }
        samples[i] = t1 - t0;
      }
      if (rr.ok) {
        qsort(samples, (size_t)iters, sizeof(double), cmp_double);
        rr.med_us = samples[iters / 2];
        rr.p95_us = samples[(int)(iters * 0.95)];
        rr.gbps = (double)sz / (rr.med_us * 1e3);
      }
      free(samples);
      print_res(cname, "READ_DIRTY", SIZE_NAMES[si], &rr);
    }
    musaFree(m_ptr);
  }

  free(h_stage);
  musaFree(d_buf);
  musaStreamDestroy(stream);
  return 0;
}

static int case_engram_gather_c(void) {
  if (init_device(1) != 0) return 1;
  musaStream_t stream;
  if (musaStreamCreate(&stream) != musaSuccess) return 1;

  const size_t table_bytes = (size_t)TABLE_ROWS * ROW_BYTES; // ~132 MB
  uint8_t *h_table = NULL;
  if (posix_memalign((void **)&h_table, 4096, table_bytes) != 0) return 1;
  // Touch and fill pattern 1
  for (size_t r = 0; r < TABLE_ROWS; ++r) {
    uint32_t *rp = (uint32_t *)(h_table + r * ROW_BYTES);
    uint32_t base = (uint32_t)(r * 2654435761u) ^ 0xA5A50001u;
    for (int w = 0; w < ROW_BYTES / 4; ++w) rp[w] = base + (uint32_t)w;
  }

  void *d_table_alias = NULL;
  musaError_t e_reg = musaHostRegister(h_table, table_bytes, musaHostRegisterMapped);
  musaError_t e_ptr = musaSuccess;
  if (e_reg == musaSuccess) {
    e_ptr = musaHostGetDevicePointer(&d_table_alias, h_table, 0);
  }
  printf("ENGRAM_TABLE|rows=%d|row_bytes=%d|mb=%.2f|reg_rc=%d|getptr_rc=%d\n",
         TABLE_ROWS, ROW_BYTES, table_bytes / (1024.0 * 1024.0), (int)e_reg,
         (int)e_ptr);
  fflush(stdout);

  const int Ks[] = {8, 16, 32, 64};
  const int maxK = 64;
  uint8_t *h_pin_stage = NULL;
  uint8_t *h_verify = NULL;
  int64_t *h_idx = (int64_t *)malloc((size_t)maxK * sizeof(int64_t));
  int64_t *d_idx = NULL;
  uint8_t *d_out = NULL;
  musaHostAlloc((void **)&h_pin_stage, (size_t)maxK * ROW_BYTES, musaHostAllocDefault);
  h_verify = (uint8_t *)malloc((size_t)maxK * ROW_BYTES);
  musaMalloc((void **)&d_idx, (size_t)maxK * sizeof(int64_t));
  musaMalloc((void **)&d_out, (size_t)maxK * ROW_BYTES);

  // Two distinct index sets for validation
  for (int ki = 0; ki < 4; ++ki) {
    int K = Ks[ki];
    size_t pay = (size_t)K * ROW_BYTES;
    int zc_ok = (e_reg == musaSuccess && e_ptr == musaSuccess);

    // Path 1: Zero-copy kernel gather
    if (zc_ok) {
      int ok = 1;
      musaError_t err = musaSuccess;
      size_t bad[2] = {0, 0};
      for (int round = 0; round < 2; ++round) {
        uint32_t seed = (round == 0) ? 1337u : 99991u;
        for (int i = 0; i < K; ++i) {
          seed = seed * 1664525u + 1013904223u;
          h_idx[i] = (int64_t)(seed % TABLE_ROWS);
        }
        // Mutate selected rows in round 2 to guarantee fresh read
        if (round == 1) {
          for (int i = 0; i < K; ++i) {
            uint32_t *rp = (uint32_t *)(h_table + (size_t)h_idx[i] * ROW_BYTES);
            for (int w = 0; w < ROW_BYTES / 4; ++w) rp[w] ^= 0x55AA55AAu;
          }
          __sync_synchronize();
        }
        musaMemset(d_out, 0xCC, pay);
        musaMemcpy(d_idx, h_idx, (size_t)K * sizeof(int64_t), musaMemcpyHostToDevice);
        k_gather_rows<<<K, 64, 0, stream>>>((const uint8_t *)d_table_alias, d_idx,
                                            d_out, K, ROW_BYTES);
        err = musaGetLastError();
        if (err == musaSuccess) err = musaStreamSynchronize(stream);
        if (err != musaSuccess) { ok = 0; break; }
        musaMemcpy(h_verify, d_out, pay, musaMemcpyDeviceToHost);
        for (int i = 0; i < K; ++i) {
          if (memcmp(h_verify + (size_t)i * ROW_BYTES,
                     h_table + (size_t)h_idx[i] * ROW_BYTES, ROW_BYTES) != 0) {
            ++bad[round];
          }
        }
      }
      if (ok && bad[0] == 0 && bad[1] == 0) {
        for (int w = 0; w < WARMUP_ITERS; ++w) {
          k_gather_rows<<<K, 64, 0, stream>>>((const uint8_t *)d_table_alias,
                                              d_idx, d_out, K, ROW_BYTES);
          musaStreamSynchronize(stream);
        }
        double samples[BENCH_ITERS];
        uint32_t s = 4242u + (uint32_t)K;
        for (int it = 0; it < BENCH_ITERS; ++it) {
          for (int i = 0; i < K; ++i) {
            s = s * 1664525u + 1013904223u;
            h_idx[i] = (int64_t)(s % TABLE_ROWS);
          }
          musaMemcpyAsync(d_idx, h_idx, (size_t)K * sizeof(int64_t),
                          musaMemcpyHostToDevice, stream);
          musaStreamSynchronize(stream);
          double t0 = now_us();
          k_gather_rows<<<K, 64, 0, stream>>>((const uint8_t *)d_table_alias,
                                              d_idx, d_out, K, ROW_BYTES);
          err = musaStreamSynchronize(stream);
          double t1 = now_us();
          if (err != musaSuccess) { ok = 0; break; }
          samples[it] = t1 - t0;
        }
        if (ok) {
          qsort(samples, BENCH_ITERS, sizeof(double), cmp_double);
          printf("ENGRAM_C|zc_kernel|K=%d|bytes=%zu|PASS|med_us=%.2f|p95_us=%.2f\n",
                 K, pay, samples[BENCH_ITERS / 2], samples[(int)(BENCH_ITERS * 0.95)]);
        } else {
          printf("ENGRAM_C|zc_kernel|K=%d|bytes=%zu|FAIL|rc=%d\n", K, pay, (int)err);
        }
      } else {
        printf("ENGRAM_C|zc_kernel|K=%d|bytes=%zu|FAIL|rc=%d|bad=%zu,%zu\n",
               K, pay, (int)err, bad[0], bad[1]);
      }
      fflush(stdout);
    }

    // Path 2: CPU gather into pinned staging + musaMemcpyAsync H2D
    {
      int ok = 1;
      musaError_t err = musaSuccess;
      size_t bad[2] = {0, 0};
      for (int round = 0; round < 2; ++round) {
        uint32_t seed = (round == 0) ? 7777u : 88888u;
        for (int i = 0; i < K; ++i) {
          seed = seed * 1664525u + 1013904223u;
          h_idx[i] = (int64_t)(seed % TABLE_ROWS);
        }
        if (round == 1) {
          for (int i = 0; i < K; ++i) {
            uint32_t *rp = (uint32_t *)(h_table + (size_t)h_idx[i] * ROW_BYTES);
            for (int w = 0; w < ROW_BYTES / 4; ++w) rp[w] ^= 0x11223344u;
          }
        }
        musaMemset(d_out, 0xCC, pay);
        for (int i = 0; i < K; ++i) {
          memcpy(h_pin_stage + (size_t)i * ROW_BYTES,
                 h_table + (size_t)h_idx[i] * ROW_BYTES, ROW_BYTES);
        }
        err = musaMemcpyAsync(d_out, h_pin_stage, pay, musaMemcpyHostToDevice, stream);
        if (err == musaSuccess) err = musaStreamSynchronize(stream);
        if (err != musaSuccess) { ok = 0; break; }
        musaMemcpy(h_verify, d_out, pay, musaMemcpyDeviceToHost);
        for (int i = 0; i < K; ++i) {
          if (memcmp(h_verify + (size_t)i * ROW_BYTES,
                     h_table + (size_t)h_idx[i] * ROW_BYTES, ROW_BYTES) != 0) {
            ++bad[round];
          }
        }
      }
      if (ok && bad[0] == 0 && bad[1] == 0) {
        for (int w = 0; w < WARMUP_ITERS; ++w) {
          for (int i = 0; i < K; ++i) {
            memcpy(h_pin_stage + (size_t)i * ROW_BYTES,
                   h_table + (size_t)h_idx[i] * ROW_BYTES, ROW_BYTES);
          }
          musaMemcpyAsync(d_out, h_pin_stage, pay, musaMemcpyHostToDevice, stream);
          musaStreamSynchronize(stream);
        }
        double s_cpu[BENCH_ITERS], s_h2d[BENCH_ITERS], s_tot[BENCH_ITERS];
        uint32_t s = 5151u + (uint32_t)K;
        for (int it = 0; it < BENCH_ITERS; ++it) {
          for (int i = 0; i < K; ++i) {
            s = s * 1664525u + 1013904223u;
            h_idx[i] = (int64_t)(s % TABLE_ROWS);
          }
          double t0 = now_us();
          for (int i = 0; i < K; ++i) {
            memcpy(h_pin_stage + (size_t)i * ROW_BYTES,
                   h_table + (size_t)h_idx[i] * ROW_BYTES, ROW_BYTES);
          }
          double t1 = now_us();
          err = musaMemcpyAsync(d_out, h_pin_stage, pay, musaMemcpyHostToDevice, stream);
          if (err == musaSuccess) err = musaStreamSynchronize(stream);
          double t2 = now_us();
          if (err != musaSuccess) { ok = 0; break; }
          s_cpu[it] = t1 - t0;
          s_h2d[it] = t2 - t1;
          s_tot[it] = t2 - t0;
        }
        if (ok) {
          qsort(s_cpu, BENCH_ITERS, sizeof(double), cmp_double);
          qsort(s_h2d, BENCH_ITERS, sizeof(double), cmp_double);
          qsort(s_tot, BENCH_ITERS, sizeof(double), cmp_double);
          printf("ENGRAM_C|cpu_pin_h2d|K=%d|bytes=%zu|PASS|cpu_med_us=%.2f|"
                 "h2d_med_us=%.2f|tot_med_us=%.2f|tot_p95_us=%.2f\n",
                 K, pay, s_cpu[BENCH_ITERS / 2], s_h2d[BENCH_ITERS / 2],
                 s_tot[BENCH_ITERS / 2], s_tot[(int)(BENCH_ITERS * 0.95)]);
        } else {
          printf("ENGRAM_C|cpu_pin_h2d|K=%d|bytes=%zu|FAIL|rc=%d\n", K, pay, (int)err);
        }
      } else {
        printf("ENGRAM_C|cpu_pin_h2d|K=%d|bytes=%zu|FAIL|rc=%d|bad=%zu,%zu\n",
               K, pay, (int)err, bad[0], bad[1]);
      }
      fflush(stdout);
    }
  }

  if (e_reg == musaSuccess) musaHostUnregister(h_table);
  free(h_table);
  free(h_idx);
  free(h_verify);
  musaFreeHost(h_pin_stage);
  musaFree(d_idx);
  musaFree(d_out);
  musaStreamDestroy(stream);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 3 || strcmp(argv[1], "--case") != 0) {
    fprintf(stderr, "Usage: %s --case <name>\n", argv[0]);
    return 2;
  }
  const char *c = argv[2];
  if (strcmp(c, "props") == 0) return case_props();
  if (strcmp(c, "reg_mapped_devptr") == 0) return run_registered_family(c, 0);
  if (strcmp(c, "reg_mapped_hostptr") == 0) return run_registered_family(c, 1);
  if (strcmp(c, "reg_default_devptr") == 0) return run_registered_family(c, 2);
  if (strcmp(c, "hostalloc_mapped") == 0) return run_registered_family(c, 3);
  if (strcmp(c, "mmap_reg_mapped") == 0) return run_registered_family(c, 4);
  if (strcmp(c, "unreg_malloc") == 0) return run_registered_family(c, 5);
  if (strcmp(c, "unreg_mmap") == 0) return run_registered_family(c, 6);
  if (strcmp(c, "memcpy_pinned") == 0) return case_memcpy_pinned();
  if (strcmp(c, "managed_steady") == 0) return case_managed(0);
  if (strcmp(c, "managed_host_dirty") == 0) return case_managed(1);
  if (strcmp(c, "engram_gather_c") == 0) return case_engram_gather_c();
  fprintf(stderr, "Unknown case: %s\n", c);
  return 2;
}
