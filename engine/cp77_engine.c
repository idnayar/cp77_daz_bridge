/* CP77 DAZ Bridge engine: closest points on a triangle surface, on every processor core.
   Built as cp77_engine.dll (Windows) or .so (Linux); the add-on falls back to Blender's
   own BVH when it cannot load it. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#ifdef _WIN32
#include <windows.h>
#define EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#include <unistd.h>
#define EXPORT __attribute__((visibility("default")))
#endif

typedef struct { float lo[3], hi[3]; int left, count; } Node; /* count>0: leaf, left = first tri */
typedef struct {
    double *co; int nv;
    int *tris; int nt;
    int *order;          /* triangle order in the tree */
    Node *nodes; int nn;
} Tree;

static void tri_box(const Tree *t, int f, float *lo, float *hi) {
    int k, j;
    for (j = 0; j < 3; j++) { lo[j] = FLT_MAX; hi[j] = -FLT_MAX; }
    for (k = 0; k < 3; k++) {
        const double *p = t->co + 3 * t->tris[3 * f + k];
        for (j = 0; j < 3; j++) {
            if (p[j] < lo[j]) lo[j] = (float)p[j];
            if (p[j] > hi[j]) hi[j] = (float)p[j];
        }
    }
}

static double *cent;
/* Reorder so that a[k] has the k-th smallest centre along the axis, smaller ones before it,
   larger ones after it (quickselect): far cheaper than sorting at every level. */
static void select_median(int *a, int n, int k, int axis) {
    int lo = 0, hi = n - 1;
    while (hi > lo) {
        double pivot = cent[3 * a[(lo + hi) / 2] + axis];
        int i = lo, j = hi, tmp;
        while (i <= j) {
            while (cent[3 * a[i] + axis] < pivot) i++;
            while (cent[3 * a[j] + axis] > pivot) j--;
            if (i <= j) { tmp = a[i]; a[i] = a[j]; a[j] = tmp; i++; j--; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return;
    }
}

static int build_node(Tree *t, int first, int count) {
    int me = t->nn++, i, j, axis = 0, half;
    Node *n = &t->nodes[me];
    float lo[3], hi[3], clo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, chi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (j = 0; j < 3; j++) { n->lo[j] = FLT_MAX; n->hi[j] = -FLT_MAX; }
    for (i = first; i < first + count; i++) {
        int f = t->order[i];
        tri_box(t, f, lo, hi);
        for (j = 0; j < 3; j++) {
            if (lo[j] < n->lo[j]) n->lo[j] = lo[j];
            if (hi[j] > n->hi[j]) n->hi[j] = hi[j];
            if (cent[3 * f + j] < clo[j]) clo[j] = (float)cent[3 * f + j];
            if (cent[3 * f + j] > chi[j]) chi[j] = (float)cent[3 * f + j];
        }
    }
    for (j = 0; j < 3; j++) { /* a little wider: float boxes must never cut off the true nearest */
        float pad = 1e-6f + 1e-6f * (fabsf(n->lo[j]) + fabsf(n->hi[j]));
        n->lo[j] -= pad; n->hi[j] += pad;
    }
    if (count <= 4) { n->left = first; n->count = count; return me; }
    for (j = 1; j < 3; j++) if (chi[j] - clo[j] > chi[axis] - clo[axis]) axis = j;
    half = count / 2;
    select_median(t->order + first, count, half, axis);
    n->count = 0;
    build_node(t, first, half);              /* left child is me + 1 */
    t->nodes[me].left = build_node(t, first + half, count - half);
    return me;
}

EXPORT int cp77_version(void) { return 2; }

EXPORT void *cp77_build(const double *co, int nv, const int *tris, int nt) {
    Tree *t = (Tree *)calloc(1, sizeof(Tree));
    int i, k, j;
    t->nv = nv; t->nt = nt;
    t->co = (double *)malloc(sizeof(double) * 3 * nv);
    t->tris = (int *)malloc(sizeof(int) * 3 * nt);
    t->order = (int *)malloc(sizeof(int) * (nt > 0 ? nt : 1));
    t->nodes = (Node *)malloc(sizeof(Node) * (2 * nt + 1));
    memcpy(t->co, co, sizeof(double) * 3 * nv);
    memcpy(t->tris, tris, sizeof(int) * 3 * nt);
    cent = (double *)malloc(sizeof(double) * 3 * (nt > 0 ? nt : 1));
    for (i = 0; i < nt; i++) {
        t->order[i] = i;
        for (j = 0; j < 3; j++) {
            double s = 0;
            for (k = 0; k < 3; k++) s += co[3 * tris[3 * i + k] + j];
            cent[3 * i + j] = s / 3;
        }
    }
    if (nt > 0) build_node(t, 0, nt);
    free(cent);
    cent = NULL;
    return t;
}

EXPORT void cp77_free(void *handle) {
    Tree *t = (Tree *)handle;
    if (!t) return;
    free(t->co); free(t->tris); free(t->order); free(t->nodes); free(t);
}

/* Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5). */
static void closest_tri(const double *p, const double *a, const double *b, const double *c, double *out) {
    double ab[3], ac[3], ap[3], bp[3], cp[3], d1, d2, d3, d4, d5, d6, va, vb, vc, v, w, den;
    int j;
    for (j = 0; j < 3; j++) { ab[j] = b[j] - a[j]; ac[j] = c[j] - a[j]; ap[j] = p[j] - a[j]; }
    d1 = ab[0]*ap[0] + ab[1]*ap[1] + ab[2]*ap[2];
    d2 = ac[0]*ap[0] + ac[1]*ap[1] + ac[2]*ap[2];
    if (d1 <= 0 && d2 <= 0) { memcpy(out, a, 3 * sizeof(double)); return; }
    for (j = 0; j < 3; j++) bp[j] = p[j] - b[j];
    d3 = ab[0]*bp[0] + ab[1]*bp[1] + ab[2]*bp[2];
    d4 = ac[0]*bp[0] + ac[1]*bp[1] + ac[2]*bp[2];
    if (d3 >= 0 && d4 <= d3) { memcpy(out, b, 3 * sizeof(double)); return; }
    vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        v = d1 / (d1 - d3);
        for (j = 0; j < 3; j++) out[j] = a[j] + v * ab[j];
        return;
    }
    for (j = 0; j < 3; j++) cp[j] = p[j] - c[j];
    d5 = ab[0]*cp[0] + ab[1]*cp[1] + ab[2]*cp[2];
    d6 = ac[0]*cp[0] + ac[1]*cp[1] + ac[2]*cp[2];
    if (d6 >= 0 && d5 <= d6) { memcpy(out, c, 3 * sizeof(double)); return; }
    vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        w = d2 / (d2 - d6);
        for (j = 0; j < 3; j++) out[j] = a[j] + w * ac[j];
        return;
    }
    va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        for (j = 0; j < 3; j++) out[j] = b[j] + w * (c[j] - b[j]);
        return;
    }
    den = 1.0 / (va + vb + vc);
    v = vb * den; w = vc * den;
    for (j = 0; j < 3; j++) out[j] = a[j] + ab[j] * v + ac[j] * w;
}

static double box_dist2(const Node *n, const double *p) {
    double d = 0, e;
    int j;
    for (j = 0; j < 3; j++) {
        if (p[j] < n->lo[j]) { e = n->lo[j] - p[j]; d += e * e; }
        else if (p[j] > n->hi[j]) { e = p[j] - n->hi[j]; d += e * e; }
    }
    return d;
}

static void query(const Tree *t, const double *p, double *hit, int *face) {
    int stack[128], top = 0, i, best_face = -1;
    double best = DBL_MAX, q[3], d;
    if (t->nt == 0) { memcpy(hit, p, 3 * sizeof(double)); *face = 0; return; }
    stack[top++] = 0;
    while (top) {
        const Node *n = &t->nodes[stack[--top]];
        if (box_dist2(n, p) >= best) continue;
        if (n->count) {
            for (i = n->left; i < n->left + n->count; i++) {
                int f = t->order[i];
                closest_tri(p, t->co + 3 * t->tris[3 * f], t->co + 3 * t->tris[3 * f + 1],
                            t->co + 3 * t->tris[3 * f + 2], q);
                d = (q[0]-p[0])*(q[0]-p[0]) + (q[1]-p[1])*(q[1]-p[1]) + (q[2]-p[2])*(q[2]-p[2]);
                if (d < best) { best = d; best_face = f; memcpy(hit, q, 3 * sizeof(double)); }
            }
        } else {
            int a = (int)(n - t->nodes) + 1, b = n->left;
            double da = box_dist2(&t->nodes[a], p), db = box_dist2(&t->nodes[b], p);
            if (top > 124) continue;
            if (da < db) { stack[top++] = b; stack[top++] = a; }   /* nearer one first */
            else { stack[top++] = a; stack[top++] = b; }
        }
    }
    *face = best_face;
}

typedef struct { const Tree *t; const double *pts; double *hit; int *face; int from, to; } Job;

#ifdef _WIN32
static DWORD WINAPI run_job(LPVOID arg) {
#else
static void *run_job(void *arg) {
#endif
    Job *j = (Job *)arg;
    int i;
    for (i = j->from; i < j->to; i++) query(j->t, j->pts + 3 * i, j->hit + 3 * i, j->face + i);
    return 0;
}

static int cores(void) {
#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return (int)info.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

EXPORT void cp77_nearest(void *handle, const double *pts, int n, double *hit, int *face, int threads) {
    const Tree *t = (const Tree *)handle;
    Job jobs[64];
    int k, count;
    if (threads <= 0) threads = cores();
    if (threads > 64) threads = 64;
    if (n < 2048) threads = 1;
    count = threads;
    for (k = 0; k < count; k++) {
        jobs[k].t = t; jobs[k].pts = pts; jobs[k].hit = hit; jobs[k].face = face;
        jobs[k].from = (int)((long long)n * k / count);
        jobs[k].to = (int)((long long)n * (k + 1) / count);
    }
    if (count == 1) { run_job(&jobs[0]); return; }
#ifdef _WIN32
    {
        HANDLE th[64];
        for (k = 0; k < count; k++) th[k] = CreateThread(NULL, 0, run_job, &jobs[k], 0, NULL);
        WaitForMultipleObjects(count, th, TRUE, INFINITE);
        for (k = 0; k < count; k++) CloseHandle(th[k]);
    }
#else
    {
        pthread_t th[64];
        for (k = 0; k < count; k++) pthread_create(&th[k], NULL, run_job, &jobs[k]);
        for (k = 0; k < count; k++) pthread_join(th[k], NULL);
    }
#endif
}

/* ---- smoothing along mesh edges; neighbours in compressed rows (start[n + 1], next[]) ---- */

/* Each round: every vertex with neighbours moves 'strength' of the way to their mean. */
EXPORT void cp77_smooth(int n, int k, const int *start, const int *next, double *values, int rounds,
                        double strength) {
    size_t size = sizeof(double) * (size_t)n * k;
    double *now = (double *)malloc(size), *after = (double *)malloc(size), *swap;
    int r, v, e, c;
    if (!now || !after) { free(now); free(after); return; }
    memcpy(now, values, size);
    for (r = 0; r < rounds; r++) {
        for (v = 0; v < n; v++) {
            int count = start[v + 1] - start[v];
            for (c = 0; c < k; c++) {
                size_t at = (size_t)v * k + c;
                double sum = 0;
                if (!count) { after[at] = now[at]; continue; }
                for (e = start[v]; e < start[v + 1]; e++) sum += now[(size_t)next[e] * k + c];
                after[at] = now[at] + strength * (sum / count - now[at]);
            }
        }
        swap = now; now = after; after = swap;
    }
    memcpy(values, now, size);
    free(now);
    free(after);
}

/* Free vertices become a smooth transition between the fixed ones (with momentum). Returns rounds. */
EXPORT int cp77_fill(int n, int k, const int *start, const int *next, double *values,
                     const unsigned char *free_vertex, int rounds, double tolerance) {
    size_t size = sizeof(double) * (size_t)n * k;
    double *previous = (double *)malloc(size), *now = (double *)malloc(size), *after = (double *)malloc(size);
    double *swap;
    int r, v, e, c, used = rounds;
    if (!previous || !now || !after) { free(previous); free(now); free(after); return 0; }
    memcpy(previous, values, size);
    memcpy(now, values, size);
    for (r = 0; r < rounds; r++) {
        double pace = (double)r / (r + 3), change = 0;
        if (pace > 0.97) pace = 0.97;
        for (v = 0; v < n; v++) {
            int count = start[v + 1] - start[v];
            for (c = 0; c < k; c++) {
                size_t at = (size_t)v * k + c;
                double sum = 0, value;
                if (!free_vertex[v] || !count) { after[at] = now[at]; continue; }
                for (e = start[v]; e < start[v + 1]; e++) sum += now[(size_t)next[e] * k + c];
                value = sum / count + pace * (now[at] - previous[at]) * 0.9;
                if (fabs(value - now[at]) > change) change = fabs(value - now[at]);
                after[at] = value;
            }
        }
        swap = previous; previous = now; now = after; after = swap;
        if (change < tolerance) { used = r + 1; break; }
    }
    memcpy(values, now, size);
    free(previous);
    free(now);
    free(after);
    return used;
}
