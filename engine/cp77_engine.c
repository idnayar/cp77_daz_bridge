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
    float *box;          /* per triangle: lo[3], hi[3] */
    double *centre;      /* per triangle */
    double *flat;        /* per triangle: unit face normal */
} Tree;


/* Reorder so that a[k] has the k-th smallest centre along the axis, smaller ones before it,
   larger ones after it (quickselect): far cheaper than sorting at every level. */
static void select_median(const double *c, int *a, int n, int k, int axis) {
    int lo = 0, hi = n - 1;
    while (hi > lo) {
        double pivot = c[3 * a[(lo + hi) / 2] + axis];
        int i = lo, j = hi, tmp;
        while (i <= j) {
            while (c[3 * a[i] + axis] < pivot) i++;
            while (c[3 * a[j] + axis] > pivot) j--;
            if (i <= j) { tmp = a[i]; a[i] = a[j]; a[j] = tmp; i++; j--; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return;
    }
}

/* Node 'me' covers order[first .. first+count); a subtree of c triangles uses at most 2c-1 nodes,
   so the left child is me+1 and the right child me+2*half: subtrees never share nodes and can
   be built at the same time. */
static void build_node(Tree *t, int me, int first, int count);

typedef struct { Tree *t; int me, first, count; } Task;

#ifdef _WIN32
static DWORD WINAPI build_task(LPVOID arg) {
#else
static void *build_task(void *arg) {
#endif
    Task *k = (Task *)arg;
    build_node(k->t, k->me, k->first, k->count);
    return 0;
}

static void box_of(Tree *t, Node *n, int first, int count, float *clo, float *chi) {
    int i, j;
    for (j = 0; j < 3; j++) { n->lo[j] = FLT_MAX; n->hi[j] = -FLT_MAX; clo[j] = FLT_MAX; chi[j] = -FLT_MAX; }
    for (i = first; i < first + count; i++) {
        int f = t->order[i];
        const float *b = t->box + 6 * f;
        for (j = 0; j < 3; j++) {
            float c = (float)t->centre[3 * f + j];
            if (b[j] < n->lo[j]) n->lo[j] = b[j];
            if (b[3 + j] > n->hi[j]) n->hi[j] = b[3 + j];
            if (c < clo[j]) clo[j] = c;
            if (c > chi[j]) chi[j] = c;
        }
    }
}

static void build_node(Tree *t, int me, int first, int count) {
    Node *n = &t->nodes[me];
    float clo[3], chi[3];
    int j, axis = 0, half;
    box_of(t, n, first, count, clo, chi);
    if (count <= 4) { n->left = first; n->count = count; return; }
    for (j = 1; j < 3; j++) if (chi[j] - clo[j] > chi[axis] - clo[axis]) axis = j;
    half = count / 2;
    select_median(t->centre, t->order + first, count, half, axis);
    n->count = 0;
    n->left = me + 2 * half;  /* right child */
    build_node(t, me + 1, first, half);
    build_node(t, me + 2 * half, first + half, count - half);
}

/* The top levels are split on one thread, then the parts are built on all cores. */
static void build_tree(Tree *t) {
    Task tasks[16];
    int count = 0, level, k, j, axis;
    float clo[3], chi[3];
    tasks[count].t = t; tasks[count].me = 0; tasks[count].first = 0; tasks[count].count = t->nt; count++;
    for (level = 0; level < 3 && t->nt > 20000; level++) {
        int made = 0;
        Task next[16];
        for (k = 0; k < count; k++) {
            Task *task = &tasks[k];
            Node *n = &t->nodes[task->me];
            int half = task->count / 2;
            box_of(t, n, task->first, task->count, clo, chi);
            axis = 0;
            for (j = 1; j < 3; j++) if (chi[j] - clo[j] > chi[axis] - clo[axis]) axis = j;
            select_median(t->centre, t->order + task->first, task->count, half, axis);
            n->count = 0;
            n->left = task->me + 2 * half;
            next[made].t = t; next[made].me = task->me + 1; next[made].first = task->first; next[made].count = half; made++;
            next[made].t = t; next[made].me = task->me + 2 * half; next[made].first = task->first + half;
            next[made].count = task->count - half; made++;
        }
        memcpy(tasks, next, sizeof(Task) * made);
        count = made;
    }
    if (count == 1) { build_node(t, 0, 0, t->nt); return; }
#ifdef _WIN32
    {
        HANDLE th[16];
        for (k = 0; k < count; k++) th[k] = CreateThread(NULL, 0, build_task, &tasks[k], 0, NULL);
        WaitForMultipleObjects(count, th, TRUE, INFINITE);
        for (k = 0; k < count; k++) CloseHandle(th[k]);
    }
#else
    {
        pthread_t th[16];
        for (k = 0; k < count; k++) pthread_create(&th[k], NULL, build_task, &tasks[k]);
        for (k = 0; k < count; k++) pthread_join(th[k], NULL);
    }
#endif
}

EXPORT int cp77_version(void) { return 6; }

EXPORT void *cp77_build(const double *co, int nv, const int *tris, int nt) {
    Tree *t = (Tree *)calloc(1, sizeof(Tree));
    int i, k, j, m = nt > 0 ? nt : 1;
    t->nv = nv; t->nt = nt;
    t->co = (double *)malloc(sizeof(double) * 3 * (nv > 0 ? nv : 1));
    t->tris = (int *)malloc(sizeof(int) * 3 * m);
    t->order = (int *)malloc(sizeof(int) * m);
    t->nodes = (Node *)calloc(2 * m + 1, sizeof(Node));
    t->box = (float *)malloc(sizeof(float) * 6 * m);
    t->centre = (double *)malloc(sizeof(double) * 3 * m);
    t->flat = (double *)malloc(sizeof(double) * 3 * m);
    memcpy(t->co, co, sizeof(double) * 3 * nv);
    memcpy(t->tris, tris, sizeof(int) * 3 * nt);
    for (i = 0; i < nt; i++) {
        const double *a = co + 3 * tris[3 * i], *b = co + 3 * tris[3 * i + 1], *c = co + 3 * tris[3 * i + 2];
        double u[3], v[3], len;
        t->order[i] = i;
        for (j = 0; j < 3; j++) {
            double lo = a[j], hi = a[j];
            if (b[j] < lo) lo = b[j];
            if (c[j] < lo) lo = c[j];
            if (b[j] > hi) hi = b[j];
            if (c[j] > hi) hi = c[j];
            /* a little wider: float boxes must never cut off the true nearest */
            t->box[6 * i + j] = (float)lo - 1e-6f - 1e-6f * (float)fabs(lo);
            t->box[6 * i + 3 + j] = (float)hi + 1e-6f + 1e-6f * (float)fabs(hi);
            t->centre[3 * i + j] = (a[j] + b[j] + c[j]) / 3;
            u[j] = b[j] - a[j];
            v[j] = c[j] - a[j];
        }
        t->flat[3 * i] = u[1] * v[2] - u[2] * v[1];
        t->flat[3 * i + 1] = u[2] * v[0] - u[0] * v[2];
        t->flat[3 * i + 2] = u[0] * v[1] - u[1] * v[0];
        len = sqrt(t->flat[3 * i] * t->flat[3 * i] + t->flat[3 * i + 1] * t->flat[3 * i + 1] +
                   t->flat[3 * i + 2] * t->flat[3 * i + 2]);
        for (k = 0; k < 3; k++) t->flat[3 * i + k] = len > 1e-30 ? t->flat[3 * i + k] / len : 0;
    }
    if (nt > 0) build_tree(t);
    return t;
}

EXPORT void cp77_free(void *handle) {
    Tree *t = (Tree *)handle;
    if (!t) return;
    free(t->co); free(t->tris); free(t->order); free(t->nodes);
    free(t->box); free(t->centre); free(t->flat); free(t);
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

/* Triangles within 'reach' of p that face the way of 'normal' and have p in front of them: the best
   'keep' by distance * (2 - agreement). For weights when the closest point is on the wrong limb. */
static void facing(const Tree *t, const double *p, const double *normal, double reach, int keep,
                   int *faces, double *scores) {
    int stack[128], top = 0, i, k, found = 0;
    double q[3], d, r2 = reach * reach;
    for (k = 0; k < keep; k++) { faces[k] = -1; scores[k] = DBL_MAX; }
    if (t->nt == 0) return;
    stack[top++] = 0;
    while (top) {
        const Node *n = &t->nodes[stack[--top]];
        if (box_dist2(n, p) > r2) continue;
        if (!n->count) {
            if (top > 125) continue;
            stack[top++] = n->left;
            stack[top++] = (int)(n - t->nodes) + 1;
            continue;
        }
        for (i = n->left; i < n->left + n->count; i++) {
            int f = t->order[i];
            const double *fl = t->flat + 3 * f, *c = t->centre + 3 * f;
            double match = fl[0] * normal[0] + fl[1] * normal[1] + fl[2] * normal[2], score;
            if (match <= 0.5) continue;
            if ((p[0] - c[0]) * normal[0] + (p[1] - c[1]) * normal[1] + (p[2] - c[2]) * normal[2] <= 0) continue;
            closest_tri(p, t->co + 3 * t->tris[3 * f], t->co + 3 * t->tris[3 * f + 1],
                        t->co + 3 * t->tris[3 * f + 2], q);
            d = (q[0]-p[0])*(q[0]-p[0]) + (q[1]-p[1])*(q[1]-p[1]) + (q[2]-p[2])*(q[2]-p[2]);
            if (d > r2) continue;
            score = sqrt(d) * (2 - match);
            if (found < keep) found++;
            else if (score >= scores[keep - 1]) continue;
            for (k = found - 1; k > 0 && scores[k - 1] > score; k--) { scores[k] = scores[k - 1]; faces[k] = faces[k - 1]; }
            scores[k] = score;
            faces[k] = f;
        }
    }
}

typedef struct {
    const Tree *t; const double *pts; double *hit; int *face; int from, to;
    const double *normals; const double *reach; int keep; double *scores;
} Job;

#ifdef _WIN32
static DWORD WINAPI run_job(LPVOID arg) {
#else
static void *run_job(void *arg) {
#endif
    Job *j = (Job *)arg;
    int i;
    for (i = j->from; i < j->to; i++) {
        if (j->normals)
            facing(j->t, j->pts + 3 * i, j->normals + 3 * i, j->reach[i], j->keep,
                   j->face + (size_t)i * j->keep, j->scores + (size_t)i * j->keep);
        else
            query(j->t, j->pts + 3 * i, j->hit + 3 * i, j->face + i);
    }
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

static void run_jobs(Job *base, int n, int threads) {
    Job jobs[64];
    int k, count;
    if (threads <= 0) threads = cores();
    if (threads > 64) threads = 64;
    if (n < 2048) threads = 1;
    count = threads;
    for (k = 0; k < count; k++) {
        jobs[k] = *base;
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

EXPORT void cp77_nearest(void *handle, const double *pts, int n, double *hit, int *face, int threads) {
    Job job;
    memset(&job, 0, sizeof(job));
    job.t = (const Tree *)handle; job.pts = pts; job.hit = hit; job.face = face;
    run_jobs(&job, n, threads);
}

EXPORT void cp77_facing(void *handle, const double *pts, const double *normals, const double *reach, int n,
                        int keep, int *faces, double *scores, int threads) {
    Job job;
    memset(&job, 0, sizeof(job));
    job.t = (const Tree *)handle; job.pts = pts; job.normals = normals; job.reach = reach;
    job.keep = keep; job.face = faces; job.scores = scores;
    run_jobs(&job, n, threads);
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

/* ---- k nearest points (exact), on a uniform grid ---- */
typedef struct { long long key; int first, count; } Cell;
typedef struct {
    const double *ref; int nref; double size; long long *keys; int *order; Cell *table; int slots;
    const double *query; int k; int *index; double *dist; int from, to;
} Knn;

static long long cell_key(long long x, long long y, long long z) {
    return ((x + 1048576) << 42) | ((y + 1048576) << 21) | (z + 1048576);
}

static int find_cell(const Knn *g, long long key) {
    unsigned long long h = (unsigned long long)key * 11400714819323198485ull;
    int at = (int)(h % (unsigned long long)g->slots);
    while (g->table[at].count) {
        if (g->table[at].key == key) return at;
        at = (at + 1) % g->slots;
    }
    return -1;
}

#ifdef _WIN32
static DWORD WINAPI knn_job(LPVOID arg) {
#else
static void *knn_job(void *arg) {
#endif
    Knn *g = (Knn *)arg;
    int q, i, r, k = g->k;
    for (q = g->from; q < g->to; q++) {
        const double *p = g->query + 3 * q;
        int *best = g->index + (size_t)q * k, found = 0;
        double *bd = g->dist + (size_t)q * k;
        long long cx = (long long)floor(p[0] / g->size), cy = (long long)floor(p[1] / g->size),
                  cz = (long long)floor(p[2] / g->size);
        for (i = 0; i < k; i++) { best[i] = -1; bd[i] = DBL_MAX; }
        for (r = 0; r < 64; r++) {
            long long x, y, z;
            /* every point outside the rings searched so far is at least (r - 1) * size away */
            if (found == k && (r - 1) * g->size > sqrt(bd[k - 1])) break;
            if (found == 0 && r > 40) break;
            for (x = cx - r; x <= cx + r; x++)
                for (y = cy - r; y <= cy + r; y++)
                    for (z = cz - r; z <= cz + r; z++) {
                        int c, e;
                        if (x != cx - r && x != cx + r && y != cy - r && y != cy + r && z != cz - r && z != cz + r)
                            continue; /* only the shell of this ring */
                        c = find_cell(g, cell_key(x, y, z));
                        if (c < 0) continue;
                        for (e = g->table[c].first; e < g->table[c].first + g->table[c].count; e++) {
                            int v = g->order[e], m;
                            const double *s = g->ref + 3 * v;
                            double d = (s[0]-p[0])*(s[0]-p[0]) + (s[1]-p[1])*(s[1]-p[1]) + (s[2]-p[2])*(s[2]-p[2]);
                            if (found < k) found++;
                            else if (d >= bd[k - 1]) continue;
                            for (m = found - 1; m > 0 && bd[m - 1] > d; m--) { bd[m] = bd[m - 1]; best[m] = best[m - 1]; }
                            bd[m] = d;
                            best[m] = v;
                        }
                    }
        }
        for (i = 0; i < k; i++) bd[i] = best[i] >= 0 ? sqrt(bd[i]) : -1;
    }
    return 0;
}

static long long *sort_keys;
static int cmp_key(const void *a, const void *b) {
    long long x = sort_keys[*(const int *)a], y = sort_keys[*(const int *)b];
    return (x > y) - (x < y);
}

/* For each query point the k nearest reference points: index (or -1) and distance. 'size' is the
   grid step, about the spacing of the reference points. */
EXPORT void cp77_knn(const double *ref, int nref, const double *query, int nq, int k, double size,
                     int *index, double *dist, int threads) {
    Knn g, jobs[64];
    int i, start, count, t;
    memset(&g, 0, sizeof(g));
    g.ref = ref; g.nref = nref; g.size = size > 0 ? size : 0.004; g.query = query; g.k = k;
    g.index = index; g.dist = dist;
    g.keys = (long long *)malloc(sizeof(long long) * (nref > 0 ? nref : 1));
    g.order = (int *)malloc(sizeof(int) * (nref > 0 ? nref : 1));
    g.slots = 2 * nref + 1;
    g.table = (Cell *)calloc(g.slots, sizeof(Cell));
    for (i = 0; i < nref; i++) {
        g.keys[i] = cell_key((long long)floor(ref[3 * i] / g.size), (long long)floor(ref[3 * i + 1] / g.size),
                             (long long)floor(ref[3 * i + 2] / g.size));
        g.order[i] = i;
    }
    sort_keys = g.keys;
    qsort(g.order, nref, sizeof(int), cmp_key);
    for (start = 0; start < nref; start = count) {
        long long key = g.keys[g.order[start]];
        unsigned long long h = (unsigned long long)key * 11400714819323198485ull;
        int at = (int)(h % (unsigned long long)g.slots);
        for (count = start; count < nref && g.keys[g.order[count]] == key; count++) {}
        while (g.table[at].count) at = (at + 1) % g.slots;
        g.table[at].key = key; g.table[at].first = start; g.table[at].count = count - start;
    }
    if (threads <= 0) threads = cores();
    if (threads > 64) threads = 64;
    if (nq < 4096) threads = 1;
    for (t = 0; t < threads; t++) {
        jobs[t] = g;
        jobs[t].from = (int)((long long)nq * t / threads);
        jobs[t].to = (int)((long long)nq * (t + 1) / threads);
    }
    if (threads == 1) knn_job(&jobs[0]);
    else {
#ifdef _WIN32
        HANDLE th[64];
        for (t = 0; t < threads; t++) th[t] = CreateThread(NULL, 0, knn_job, &jobs[t], 0, NULL);
        WaitForMultipleObjects(threads, th, TRUE, INFINITE);
        for (t = 0; t < threads; t++) CloseHandle(th[t]);
#else
        pthread_t th[64];
        for (t = 0; t < threads; t++) pthread_create(&th[t], NULL, knn_job, &jobs[t]);
        for (t = 0; t < threads; t++) pthread_join(th[t], NULL);
#endif
    }
    free(g.keys); free(g.order); free(g.table);
}

/* ---- weighted averaging over a graph: cells = sum(share * cells[next]) / sum(share), each round ---- */
EXPORT void cp77_spread(int n, int k, const int *start, const int *next, const double *share, double *values,
                        int rounds) {
    size_t size = sizeof(double) * (size_t)n * k;
    double *now = (double *)malloc(size), *after = (double *)malloc(size), *swap;
    int r, v, e, c;
    if (!now || !after) { free(now); free(after); return; }
    memcpy(now, values, size);
    for (r = 0; r < rounds; r++) {
        for (v = 0; v < n; v++) {
            double total = 0;
            for (e = start[v]; e < start[v + 1]; e++) total += share[e];
            for (c = 0; c < k; c++) {
                double sum = 0;
                if (total <= 0) { after[(size_t)v * k + c] = now[(size_t)v * k + c]; continue; }
                for (e = start[v]; e < start[v + 1]; e++) sum += share[e] * now[(size_t)next[e] * k + c];
                after[(size_t)v * k + c] = sum / total;
            }
        }
        swap = now; now = after; after = swap;
    }
    memcpy(values, now, size);
    free(now);
    free(after);
}

/* ---- all pairs of points closer than 'reach' (each point with itself too) ----
   Writes up to 'room' pairs; returns how many there are (call again with more room if larger). */
EXPORT long long cp77_pairs(const double *pts, int n, double reach, int *first, int *second, double *away,
                            long long room) {
    Knn g;
    long long total = 0;
    int i, start, count;
    double r2 = reach * reach;
    memset(&g, 0, sizeof(g));
    g.size = reach > 0 ? reach : 0.01;
    g.keys = (long long *)malloc(sizeof(long long) * (n > 0 ? n : 1));
    g.order = (int *)malloc(sizeof(int) * (n > 0 ? n : 1));
    g.slots = 2 * n + 1;
    g.table = (Cell *)calloc(g.slots, sizeof(Cell));
    for (i = 0; i < n; i++) {
        g.keys[i] = cell_key((long long)floor(pts[3 * i] / g.size), (long long)floor(pts[3 * i + 1] / g.size),
                             (long long)floor(pts[3 * i + 2] / g.size));
        g.order[i] = i;
    }
    sort_keys = g.keys;
    qsort(g.order, n, sizeof(int), cmp_key);
    for (start = 0; start < n; start = count) {
        long long key = g.keys[g.order[start]];
        unsigned long long h = (unsigned long long)key * 11400714819323198485ull;
        int at = (int)(h % (unsigned long long)g.slots);
        for (count = start; count < n && g.keys[g.order[count]] == key; count++) {}
        while (g.table[at].count) at = (at + 1) % g.slots;
        g.table[at].key = key; g.table[at].first = start; g.table[at].count = count - start;
    }
    for (i = 0; i < n; i++) {
        const double *p = pts + 3 * i;
        long long cx = (long long)floor(p[0] / g.size), cy = (long long)floor(p[1] / g.size),
                  cz = (long long)floor(p[2] / g.size), x, y, z;
        for (x = cx - 1; x <= cx + 1; x++)
            for (y = cy - 1; y <= cy + 1; y++)
                for (z = cz - 1; z <= cz + 1; z++) {
                    int c = find_cell(&g, cell_key(x, y, z)), e;
                    if (c < 0) continue;
                    for (e = g.table[c].first; e < g.table[c].first + g.table[c].count; e++) {
                        int v = g.order[e];
                        const double *s = pts + 3 * v;
                        double d = (s[0]-p[0])*(s[0]-p[0]) + (s[1]-p[1])*(s[1]-p[1]) + (s[2]-p[2])*(s[2]-p[2]);
                        if (d >= r2) continue;
                        if (total < room) { first[total] = i; second[total] = v; away[total] = sqrt(d); }
                        total++;
                    }
                }
    }
    free(g.keys); free(g.order); free(g.table);
    return total;
}


/* Give edges their rest length back, a little at a time (Jacobi rounds, so the order does not matter).
   place: n x 3, changed in place. Each vertex moves by the mean of the fixes of its edges. */
EXPORT void cp77_relax(int n, int m, const int *a, const int *b, const double *rest, double *place,
                       int rounds) {
    double *step = (double *)malloc(sizeof(double) * 3 * (size_t)n);
    int *many = (int *)calloc((size_t)n, sizeof(int));
    if (!step || !many) { free(step); free(many); return; }
    for (int e = 0; e < m; e++) { many[a[e]]++; many[b[e]]++; }
    for (int r = 0; r < rounds; r++) {
        memset(step, 0, sizeof(double) * 3 * (size_t)n);
        for (int e = 0; e < m; e++) {
            const double *p = place + 3 * (size_t)a[e], *q = place + 3 * (size_t)b[e];
            double d0 = q[0] - p[0], d1 = q[1] - p[1], d2 = q[2] - p[2];
            double len = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
            if (len < 1e-12) continue;
            double f = 0.5 * (len - rest[e]) / len;
            double *sp = step + 3 * (size_t)a[e], *sq = step + 3 * (size_t)b[e];
            sp[0] += f * d0; sp[1] += f * d1; sp[2] += f * d2;
            sq[0] -= f * d0; sq[1] -= f * d1; sq[2] -= f * d2;
        }
        for (int v = 0; v < n; v++) {
            if (!many[v]) continue;
            double k = 0.9 / many[v];
            place[3 * v] += k * step[3 * v];
            place[3 * v + 1] += k * step[3 * v + 1];
            place[3 * v + 2] += k * step[3 * v + 2];
        }
    }
    free(step); free(many);
}
