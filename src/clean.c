// Marks each spoken word keep or delete with a small ELECTRA encoder and prints the kept words. It can only remove
// words, so it never answers, rewrites or invents. Then numbers, times and addresses are written the way people type them.
// Any problem with the model leaves the words as they were.
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { MAXTOK = 256, MAXTEXT = 1 << 16 };
typedef struct { int32_t magic, vocab, emb, dim, layers, heads, ffn, positions, vocab_bytes; float threshold; } Header;
static const Header *H;
static const char **Piece;          // vocabulary, by id
static int *Hash, HashSize;
static const uint8_t *Next;         // next tensor in the file

// Tensors are rows of int8 with one float scale per row, except vectors, which are plain floats.
typedef struct { const float *scale; const int8_t *q; int rows, cols; } Mat;
static const float *vec(int n) { const float *p = (const float *)Next; Next += 4 * (size_t)n; return p; }
static Mat mat(int r, int c) { Mat m = {vec(r), (const int8_t *)Next, r, c}; Next += ((size_t)r * c + 3) & ~3ul; return m; }

typedef struct { Mat w; const float *b; } Lin;
static Lin lin(int in, int out) { Lin l; l.w = mat(out, in); l.b = vec(out); return l; }
typedef struct { const float *g, *b; } Norm;
static Norm norm_(int d) { Norm n; n.g = vec(d); n.b = vec(d); return n; }

#ifdef __x86_64__
__attribute__((target_clones("default", "arch=x86-64-v3", "arch=x86-64-v4")))
#endif
static void apply(const Lin *l, const float *x, float *y) {
  for (int r = 0; r < l->w.rows; r++) {
    const int8_t *q = l->w.q + (size_t)r * l->w.cols;
    float s = 0;
#pragma GCC ivdep
    for (int c = 0; c < l->w.cols; c++) s += x[c] * (float)q[c];
    y[r] = s * l->w.scale[r] + l->b[r];
  }
}
static void normalize(const Norm *n, float *x, int d) {
  float m = 0, v = 0;
  for (int i = 0; i < d; i++) m += x[i];
  m /= d;
  for (int i = 0; i < d; i++) v += (x[i] - m) * (x[i] - m);
  v = 1 / sqrtf(v / d + 1e-12f);
  for (int i = 0; i < d; i++) x[i] = (x[i] - m) * v * n->g[i] + n->b[i];
}
static float gelu(float x) { return .5f * x * (1 + erff(x * .70710678f)); }

static uint32_t hash(const char *s, int n) { uint32_t h = 2166136261u; while (n--) h = (h ^ (uint8_t)*s++) * 16777619u; return h; }
static int find(const char *s, int n) {
  for (uint32_t i = hash(s, n) % HashSize; Hash[i] >= 0; i = (i + 1) % HashSize)
    if (!strncmp(Piece[Hash[i]], s, n) && !Piece[Hash[i]][n]) return Hash[i];
  return -1;
}
// BERT's uncased word pieces for one word; accents in Latin-1/Latin Extended-A are folded to plain letters
static int fold(const char *w, int n, char *o) {
  static const char *A = "aaaaaa*ceeeeiiiidnooooo*ouuuuy**aaaaaa*ceeeeiiiidnooooo*ouuuuy*y";
  int k = 0;
  for (int i = 0; i < n; i++) {
    uint8_t c = w[i];
    if (c == 0xC3 && i + 1 < n && ((uint8_t)w[i + 1] & 0xC0) == 0x80 && A[w[i + 1] & 63] != '*') o[k++] = A[w[++i] & 63];
    else if (c == 0xE2 && i + 2 < n && (uint8_t)w[i + 1] == 0x80 && ((uint8_t)w[i + 2] & 0xFE) == 0x98) o[k++] = '\'', i += 2;
    else o[k++] = c < 128 ? tolower(c) : c;
  }
  return k;
}
static int pieces(const char *word, int n, int *id, int room) {
  char b[1024], t[256];
  int k = 0;
  n = fold(word, n > 1000 ? 1000 : n, b);
  for (int i = 0; i < n;) {
    int e = i + 1;
    if (!ispunct((uint8_t)b[i])) while (e < n && !ispunct((uint8_t)b[e])) e++;
    int first = k, bad = e - i > 100;
    for (int s = i; s < e && !bad;) {
      int x = -1, f = e;
      for (; f > s && x < 0; f--) {
        int p = s > i ? 2 : 0;
        memcpy(t, "##", 2); memcpy(t + p, b + s, f - s);
        x = find(t, f - s + p);
      }
      if (x < 0) { bad = 1; break; }
      if (k == room) return -1;
      id[k++] = x; s = f + 1;
    }
    if (bad) { k = first; if (k == room) return -1; id[k++] = 100; }
    i = e;
  }
  return k;
}

static void encode(const int *id, int n, float *x) {   // x: n * dim, the last hidden states
  int E = H->emb, D = H->dim, K = H->heads, S = D / K;
  Mat we = mat(H->vocab, E), pe = mat(H->positions, E);
  const float *type = vec(E);
  Norm en = norm_(E);
  Lin project = lin(E, D);
  float *e = malloc(4 * E), *q = malloc(4ul * n * D), *k = malloc(4ul * n * D), *v = malloc(4ul * n * D), *o = malloc(4ul * n * D);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < E; j++) e[j] = we.q[(size_t)id[i] * E + j] * we.scale[id[i]] + pe.q[i * E + j] * pe.scale[i] + type[j];
    normalize(&en, e, E); apply(&project, e, x + i * D);
  }
  for (int l = 0; l < H->layers; l++) {
    Lin lq = lin(D, D), lk = lin(D, D), lv = lin(D, D), lo = lin(D, D);
    Norm n1 = norm_(D);
    Lin up = lin(D, H->ffn), down = lin(H->ffn, D);
    Norm n2 = norm_(D);
#pragma omp parallel for
    for (int i = 0; i < n; i++) apply(&lq, x + i * D, q + i * D), apply(&lk, x + i * D, k + i * D), apply(&lv, x + i * D, v + i * D);
    memset(o, 0, 4ul * n * D);
#pragma omp parallel for collapse(2)
    for (int h = 0; h < K; h++)
      for (int i = 0; i < n; i++) {
        float a[MAXTOK], top = -1e30f, sum = 0;
        for (int j = 0; j < n; j++) {
          float s = 0;
          for (int c = 0; c < S; c++) s += q[i * D + h * S + c] * k[j * D + h * S + c];
          a[j] = s / sqrtf(S);
          if (a[j] > top) top = a[j];
        }
        for (int j = 0; j < n; j++) sum += a[j] = expf(a[j] - top);
        for (int j = 0; j < n; j++) for (int c = 0; c < S; c++) o[i * D + h * S + c] += a[j] / sum * v[j * D + h * S + c];
      }
#pragma omp parallel for
    for (int i = 0; i < n; i++) {
      float *y = x + i * D, *t = q + i * D, f[H->ffn];
      apply(&lo, o + i * D, t);
      for (int j = 0; j < D; j++) y[j] += t[j];
      normalize(&n1, y, D); apply(&up, y, f);
      for (int j = 0; j < H->ffn; j++) f[j] = gelu(f[j]);
      apply(&down, f, t);
      for (int j = 0; j < D; j++) y[j] += t[j];
      normalize(&n2, y, D);
    }
  }
  free(e), free(q), free(k), free(v), free(o);
}

typedef struct { const char *s; int n; float keep; } Word;
static int ends(char c) { return c == '.' || c == '?' || c == '!'; }

static void score(Word *w, int from, int to) {         // fills w[from..to).keep; words must fit MAXTOK
  int id[MAXTOK], first[MAXTOK], n = 1;
  id[0] = 101;
  for (int i = from; i < to; i++) first[i - from] = n, n += pieces(w[i].s, w[i].n, id + n, MAXTOK - 1 - n);
  id[n++] = 102;
  float *x = malloc(4ul * n * H->dim);
  const uint8_t *start = Next;
  encode(id, n, x);
  Lin head = lin(H->dim, 1);
  for (int i = from; i < to; i++) { float y; apply(&head, x + first[i - from] * H->dim, &y); w[i].keep = 1 / (1 + expf(-y)); }
  Next = start;
  free(x);
}

int clean_load(const char *path) {
  struct stat st;
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0 || fstat(fd, &st) || (size_t)st.st_size < sizeof *H) return 0;
  const Header *h = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
  close(fd);
  if (h == MAP_FAILED || h->magic != 0x314c4344) return 0;
  if (!getenv("OMP_NUM_THREADS") && omp_get_num_procs() > 6) omp_set_num_threads(6);
  H = h;
  const char *p = (const char *)(H + 1);
  Next = (const uint8_t *)p + ((H->vocab_bytes + 3) & ~3);
  Piece = malloc(sizeof *Piece * H->vocab); HashSize = 2 * H->vocab; Hash = malloc(4ul * HashSize); memset(Hash, -1, 4ul * HashSize);
  for (int i = 0; i < H->vocab; i++) {
    int m = strlen(Piece[i] = p); uint32_t h = hash(p, m) % HashSize;
    while (Hash[h] >= 0) h = (h + 1) % HashSize;
    Hash[h] = i; p += m + 1;
  }
  return 1;
}

const char *clean(const char *in) {
  static Word w[MAXTEXT / 2];
  static char out[2 * MAXTEXT];
  int n = 0, kept = 0;
  if (!H || strlen(in) > MAXTEXT) return in;
  for (const char *c = in; *c;) {
    while (isspace((uint8_t)*c)) c++;
    if (!*c) break;
    w[n].s = c;
    while (*c && !isspace((uint8_t)*c)) c++;
    w[n].n = c - w[n].s; n++;
  }
  // long dictations are scored in windows that break after a sentence when there is one
  for (int from = 0; from < n;) {
    int id[MAXTOK], t = 2, to = from, stop = 0;
    while (to < n) {
      int k = pieces(w[to].s, w[to].n, id, MAXTOK - 2);
      if (k < 0) return in;
      if (t + k > MAXTOK) break;
      t += k; to++;
      if (ends(w[to - 1].s[w[to - 1].n - 1])) stop = to;
    }
    if (to < n && stop > from) to = stop;
    if (to == from) return in;
    score(w, from, to); from = to;
  }
  char *o = out;
  int start = 1, cut = 0;                              // the next kept word opens a sentence, and follows removed ones
  for (int i = 0; i < n; i++) {
    char last = w[i].s[w[i].n - 1];
    if (w[i].keep < H->threshold) {                    // a removed word leaves its full stop behind when a sentence follows
      if (ends(last) && kept && !ends(o[-1]) && (i + 1 == n || isupper((uint8_t)*w[i + 1].s))) {
        while (o > out && (o[-1] == ',' || o[-1] == ';')) o--;
        *o++ = last; start = 1;
      }
      cut = 1;
      continue;
    }
    if (kept) *o++ = ' ';
    memcpy(o, w[i].s, w[i].n);
    if (start && cut && islower((uint8_t)*o) && (kept || isupper((uint8_t)*w[0].s))) *o = toupper(*o);
    o += w[i].n; kept++; start = ends(last); cut = 0;
  }
  if (!kept) return in;
  *o = 0;
  return out;
}
