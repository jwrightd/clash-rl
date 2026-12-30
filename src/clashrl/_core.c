/* The simulator's inner loops in C: the path search of pathing.py and the
   scans over units of world.py.

   Optional. core.py compiles this file with the system's C compiler the first
   time the simulator is imported and falls back to the Python versions beside
   the callers when it cannot. Both give the same results to the last bit:
     - doubles everywhere, no fused multiply-add (-ffp-contract=off);
     - a Python `x ** 2` is pow(x, 2.0) here, which is not always x * x;
     - the search takes heap entries in the order of (estimate, cost, cell),
       a total order, so any heap takes them in the same order. */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define STEP 0.5
static double DIAG;                 /* STEP * sqrt(2), as pathing.py works it out */
#define INF Py_HUGE_VAL
#define REFOCUS 4

static inline double num(PyObject *o)
{
    if (PyFloat_CheckExact(o))
        return PyFloat_AS_DOUBLE(o);
    return PyFloat_AsDouble(o);
}

static inline double sq(double x) { return pow(x, 2.0); }

/* ------------------------------------------------------------ path fields */

typedef struct { double f, g; int i; } Entry;

typedef struct {
    PyObject_HEAD
    int n;
    double *dist;
    int *parent;
    Entry *heap;
    int len, cap;
    int fx, fy;
    PyObject *goals, *plans;
    Py_ssize_t seen;
} Field;

static inline int before(const Entry *a, const Entry *b)
{
    if (a->f != b->f) return a->f < b->f;
    if (a->g != b->g) return a->g < b->g;
    return a->i < b->i;
}

static void sift_down(Entry *h, int len, int k)
{
    Entry e = h[k];
    for (;;) {
        int c = 2 * k + 1;
        if (c >= len) break;
        if (c + 1 < len && before(&h[c + 1], &h[c])) c++;
        if (!before(&h[c], &e)) break;
        h[k] = h[c];
        k = c;
    }
    h[k] = e;
}

static int push(Field *fd, double f, double g, int i)
{
    if (fd->len == fd->cap) {
        int cap = fd->cap ? 2 * fd->cap : 256;
        Entry *h = realloc(fd->heap, cap * sizeof(Entry));
        if (!h) { PyErr_NoMemory(); return -1; }
        fd->heap = h;
        fd->cap = cap;
    }
    Entry *h = fd->heap, e = {f, g, i};
    int k = fd->len++;
    while (k > 0) {
        int p = (k - 1) / 2;
        if (!before(&e, &h[p])) break;
        h[k] = h[p];
        k = p;
    }
    h[k] = e;
    return 0;
}

static inline double estimate(int ax, int ay)
{
    double k = DIAG - STEP;
    return ax > ay ? ax * STEP + ay * k : ay * STEP + ax * k;
}

static int Field_init(Field *self, PyObject *args, PyObject *kw)
{
    static char *names[] = {"template", "goals", "seen", NULL};
    PyObject *blank, *goals;
    Py_ssize_t seen = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O!O!|n", names, &PyList_Type, &blank, &PyList_Type, &goals, &seen))
        return -1;
    int n = (int)PyList_GET_SIZE(blank);
    free(self->dist); free(self->parent); free(self->heap);
    self->heap = NULL; self->len = self->cap = 0;
    self->dist = malloc(n * sizeof(double) + 1);
    self->parent = malloc(n * sizeof(int) + 1);
    if (!self->dist || !self->parent) { PyErr_NoMemory(); return -1; }
    self->n = n;
    for (int i = 0; i < n; i++) {
        self->dist[i] = num(PyList_GET_ITEM(blank, i));
        self->parent[i] = -1;
    }
    if (PyErr_Occurred()) return -1;
    for (Py_ssize_t k = 0; k < PyList_GET_SIZE(goals); k++) {
        long g = PyLong_AsLong(PyList_GET_ITEM(goals, k));
        if (g < 0 || g >= n) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_IndexError, "goal off the grid");
            return -1;
        }
        self->dist[g] = 0.0;
    }
    Py_XSETREF(self->goals, Py_NewRef(goals));
    PyObject *plans = PyDict_New();
    if (!plans) return -1;
    Py_XSETREF(self->plans, plans);
    self->seen = seen;
    self->fx = self->fy = -1;
    return 0;
}

static int Field_traverse(Field *self, visitproc visit, void *arg)
{
    Py_VISIT(self->goals);
    Py_VISIT(self->plans);
    return 0;
}

static int Field_clear(Field *self)
{
    Py_CLEAR(self->goals);
    Py_CLEAR(self->plans);
    return 0;
}

static void Field_dealloc(Field *self)
{
    PyObject_GC_UnTrack(self);
    Field_clear(self);
    free(self->dist); free(self->parent); free(self->heap);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *Field_dist(Field *self, void *_)
{
    PyObject *out = PyList_New(self->n);
    for (int i = 0; out && i < self->n; i++) {
        PyObject *v = PyFloat_FromDouble(self->dist[i]);
        if (!v) { Py_CLEAR(out); break; }
        PyList_SET_ITEM(out, i, v);
    }
    return out;
}

static PyObject *Field_parent(Field *self, void *_)
{
    PyObject *out = PyList_New(self->n);
    for (int i = 0; out && i < self->n; i++) {
        PyObject *v = PyLong_FromLong(self->parent[i]);
        if (!v) { Py_CLEAR(out); break; }
        PyList_SET_ITEM(out, i, v);
    }
    return out;
}

static PyGetSetDef Field_getset[] = {
    {"dist", (getter)Field_dist, NULL, "a copy of the costs", NULL},
    {"parent", (getter)Field_parent, NULL, "a copy of the next cells", NULL},
    {NULL}
};

static PyMemberDef Field_members[] = {
    {"seen", T_PYSSIZET, offsetof(Field, seen), 0, NULL},
    {"plans", T_OBJECT_EX, offsetof(Field, plans), READONLY, NULL},
    {"goals", T_OBJECT_EX, offsetof(Field, goals), READONLY, NULL},
    {"fx", T_INT, offsetof(Field, fx), READONLY, NULL},
    {"fy", T_INT, offsetof(Field, fy), READONLY, NULL},
    {NULL}
};

static PyTypeObject FieldType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "clashrl._core.Field",
    .tp_basicsize = sizeof(Field),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)Field_init,
    .tp_dealloc = (destructor)Field_dealloc,
    .tp_traverse = (traverseproc)Field_traverse,
    .tp_clear = (inquiry)Field_clear,
    .tp_members = Field_members,
    .tp_getset = Field_getset,
};

/* pathing._aim */
static int aim(Field *fd, int s, int qx, int qy)
{
    if (fd->fx < 0) {
        fd->len = 0;
        for (Py_ssize_t k = 0; k < PyList_GET_SIZE(fd->goals); k++) {
            int i = (int)PyLong_AsLong(PyList_GET_ITEM(fd->goals, k));
            if (push(fd, estimate(abs(i / s - qx), abs(i % s - qy)), 0.0, i) < 0) return -1;
        }
    } else {
        Entry *h = fd->heap;
        int m = 0;
        for (int k = 0; k < fd->len; k++) {
            Entry e = h[k];
            if (e.g <= fd->dist[e.i]) {
                e.f = e.g + estimate(abs(e.i / s - qx), abs(e.i % s - qy));
                h[m++] = e;
            }
        }
        fd->len = m;
        for (int k = m / 2 - 1; k >= 0; k--)
            sift_down(h, m, k);
    }
    fd->fx = qx;
    fd->fy = qy;
    return 0;
}

static int grid_arg(Field *fd, PyObject *list, const char *what)
{
    if (!PyList_CheckExact(list) || PyList_GET_SIZE(list) != fd->n) {
        PyErr_Format(PyExc_TypeError, "%s has to be a list as long as the field's grid", what);
        return -1;
    }
    return 0;
}

/* pathing.settle: the search itself. Returns NaN with an exception set on an error. */
static double run_search(Field *fd, PyObject *extra, int s, int q)
{
    double *dist = fd->dist;
    int *parent = fd->parent;
    if (dist[q] < 0.0) return dist[q];
    int qx = q / s, qy = q % s, fx = fd->fx, fy = fd->fy;
    int dx = abs(qx - fx), dy = abs(qy - fy);
    double slack;
    if (fx < 0 || dx > REFOCUS || dy > REFOCUS) {
        if (aim(fd, s, qx, qy) < 0) return Py_NAN;
        fx = qx; fy = qy;
        slack = 0.0;
    } else {
        slack = estimate(dx, dy);
    }
    while (fd->len && fd->heap[0].f < dist[q] + slack) {
        Entry e = fd->heap[0];
        if (--fd->len) {
            fd->heap[0] = fd->heap[fd->len];
            sift_down(fd->heap, fd->len, 0);
        }
        int i = e.i;
        double cost = e.g;
        if (cost > dist[i]) continue;
        cost += num(PyList_GET_ITEM(extra, i));
        int x = i / s, y = i % s;
        double c = cost + STEP, d = cost + DIAG;
#define LOOK(DX, DY, C) do { \
            int j = i + (DX) * s + (DY); \
            if ((C) < dist[j]) { \
                dist[j] = (C); \
                parent[j] = i; \
                if (push(fd, (C) + estimate(abs(x + (DX) - fx), abs(y + (DY) - fy)), (C), j) < 0) return Py_NAN; \
            } } while (0)
        LOOK(1, 0, c); LOOK(-1, 0, c); LOOK(0, 1, c); LOOK(0, -1, c);
        LOOK(1, 1, d); LOOK(1, -1, d); LOOK(-1, 1, d); LOOK(-1, -1, d);
#undef LOOK
    }
    if (PyErr_Occurred()) return Py_NAN;
    return dist[q];
}

static PyObject *py_settle(PyObject *_, PyObject *args)
{
    Field *fd;
    PyObject *extra;
    int s, q;
    if (!PyArg_ParseTuple(args, "O!Oii", &FieldType, &fd, &extra, &s, &q)) return NULL;
    if (grid_arg(fd, extra, "extra") < 0) return NULL;
    if (q < 0 || q >= fd->n) return PyErr_Format(PyExc_IndexError, "cell %d is off the grid", q);
    double d = run_search(fd, extra, s, q);
    return PyErr_Occurred() ? NULL : PyFloat_FromDouble(d);
}

/* pathing.catch_up */
static PyObject *py_catch_up(PyObject *_, PyObject *args)
{
    Field *fd;
    PyObject *log;
    int s;
    if (!PyArg_ParseTuple(args, "O!O!i", &FieldType, &fd, &PyList_Type, &log, &s)) return NULL;
    double *dist = fd->dist;
    const int around[8] = {s, -s, 1, -1, s + 1, s - 1, -s + 1, -s - 1};
    int *again = NULL, n = 0, cap = 0;
    Py_ssize_t end = PyList_GET_SIZE(log);
    for (Py_ssize_t k = fd->seen; k < end; k++) {
        PyObject *item = PyList_GET_ITEM(log, k), *cells;
        int kind;
        if (!PyArg_ParseTuple(item, "iO!", &kind, &PyList_Type, &cells)) goto fail;
        Py_ssize_t m = PyList_GET_SIZE(cells);
        if (n + 8 * m > cap) {
            cap = 2 * (n + 8 * (int)m);
            int *more = realloc(again, cap * sizeof(int));
            if (!more) { PyErr_NoMemory(); goto fail; }
            again = more;
        }
        if (kind == 0) {                    /* OPENED */
            for (Py_ssize_t c = 0; c < m; c++) {
                int i = (int)PyLong_AsLong(PyList_GET_ITEM(cells, c));
                if (dist[i] < 0.0) dist[i] = INF;
            }
            for (Py_ssize_t c = 0; c < m; c++) {
                int i = (int)PyLong_AsLong(PyList_GET_ITEM(cells, c));
                for (int o = 0; o < 8; o++) {
                    int j = i + around[o];
                    if (0.0 <= dist[j] && dist[j] < INF) again[n++] = j;
                }
            }
        } else {
            for (Py_ssize_t c = 0; c < m; c++) {
                int i = (int)PyLong_AsLong(PyList_GET_ITEM(cells, c));
                if (0.0 <= dist[i] && dist[i] < INF) again[n++] = i;
            }
        }
    }
    fd->seen = end;
    PyDict_Clear(fd->plans);
    if (fd->fx >= 0)
        for (int k = 0; k < n; k++) {
            int i = again[k];
            double g = dist[i];
            if (push(fd, g + estimate(abs(i / s - fd->fx), abs(i % s - fd->fy)), g, i) < 0) goto fail;
        }
    free(again);
    Py_RETURN_NONE;
fail:
    free(again);
    return NULL;
}

/* pathing.trace */
static PyObject *py_trace(PyObject *_, PyObject *args)
{
    Field *fd;
    PyObject *extra, *terr, *occ;
    int s, q, pad, sub, ranged;
    double r, x0, x1, y0, y1;
    if (!PyArg_ParseTuple(args, "O!OOOiidiidddd", &FieldType, &fd, &extra, &terr, &occ, &s, &q, &r, &pad, &sub,
                          &x0, &x1, &y0, &y1)) return NULL;
    if (grid_arg(fd, extra, "extra") < 0 || grid_arg(fd, terr, "terr") < 0 || grid_arg(fd, occ, "occ") < 0)
        return NULL;
    if (q < 0 || q >= fd->n) return PyErr_Format(PyExc_IndexError, "cell %d is off the grid", q);
    double d = run_search(fd, extra, s, q);
    if (PyErr_Occurred()) return NULL;
    if (d == INF || d < 0.0) Py_RETURN_NONE;
    ranged = r > STEP;
    double length = 0.0, r2 = r * r;
    long walls = 0, last = -1, first = -1;
    PyObject *path = PyList_New(0);
    if (!path) return NULL;
    int i = q;
    for (;;) {
        int j = fd->parent[i];
        if (j < 0) break;
        int off = j - i;
        length += off == 1 || off == -1 || off == s || off == -s ? STEP : DIAG;
        if (fd->dist[j] == 0.0) break;              /* the next step is the building itself */
        if (PyLong_AsLong(PyList_GET_ITEM(terr, j)) == 1) {
            long wid = PyLong_AsLong(PyList_GET_ITEM(occ, j));
            if (wid != last) {
                walls++;
                last = wid;
                if (first < 0) first = wid;
            }
        } else {
            last = -1;
            if (first < 0) {
                PyObject *v = PyLong_FromLong(j);
                if (!v || PyList_Append(path, v) < 0) { Py_XDECREF(v); Py_DECREF(path); return NULL; }
                Py_DECREF(v);
            }
            if (ranged) {
                double cx = (j / s - pad + 0.5) / sub, cy = (j % s - pad + 0.5) / sub;
                double dx = x0 - cx, dy = y0 - cy;
                if (dx < 0.0) { dx = cx - x1; if (dx < 0.0) dx = 0.0; }
                if (dy < 0.0) { dy = cy - y1; if (dy < 0.0) dy = 0.0; }
                if (dx * dx + dy * dy < r2) break;
            }
        }
        i = j;
    }
    return Py_BuildValue("dllN", length, walls, first, path);
}

/* ------------------------------------------------------------ the world's units

   What follows plays the QUIET ticks of world.py's objects: the ones on which
   nothing happens but a timer running down or a unit moving on. Each loop
   goes through a list from a given place and returns the place of the first
   object whose tick is not quiet, WITHOUT HAVING TOUCHED it (-1: none left);
   world.py then plays that object's tick with its own rules and asks again
   from the next place. So every rule is written in world.py, and only there:
   when in doubt about an object, return it. */

static double TICK, EPS;
static int RING, SUB, PAD, CS, TS;
static PyObject *ARMED, *py_hypot;
static PyTypeObject *TroopT, *BuildingT, *TrapT, *ShotT;

#define TROOP_SLOTS(X) X(id) X(hp) X(x) X(y) X(target) X(engaged) X(search_at) X(last_search) X(blocking_wall) \
    X(waypoint) X(path) X(path_i) X(wake) X(fire_tick) X(speed_add) X(haste_add) X(chill) X(foe) X(foe_close) \
    X(home) X(leash2) X(sight2) X(cloak) X(frozen) X(under) X(egg) X(rejoin) X(owner) X(aim) X(heroic_until) \
    X(gem) X(shield) X(ward) X(ward_max) X(stats) X(mold)
#define BUILDING_SLOTS(X) X(hp) X(x) X(y) X(x1) X(y1) X(cooldown) X(target) X(stun) X(windup) X(search_at) X(cx) X(cy) X(kx0) X(ky0) \
    X(kx1) X(ky1) X(hidden) X(beams) X(stage) X(ready_at) X(dwell_from) X(spiky_from) X(pools) X(reach2) \
    X(min_reach2) X(stats) X(kind) X(most) X(judged)
#define TRAP_SLOTS(X) X(state) X(cx) X(cy) X(radius)
#define SHOT_SLOTS(X) X(x) X(y) X(target_x) X(target_y) X(speed) X(splash) X(homing) X(target)

#define DECLARE(name) Py_ssize_t name;
static struct { TROOP_SLOTS(DECLARE) } T;
static struct { BUILDING_SLOTS(DECLARE) } B;
static struct { TRAP_SLOTS(DECLARE) } P;
static struct { SHOT_SLOTS(DECLARE) } S;

#define AT(o, off) (*(PyObject **)((char *)(o) + (off)))
#define NUM(o, off) num(AT(o, off))
#define INT(o, off) PyLong_AsLongLong(AT(o, off))

static inline void put(PyObject *o, Py_ssize_t off, PyObject *v)      /* takes the reference */
{
    PyObject *old = AT(o, off);
    AT(o, off) = v;
    Py_XDECREF(old);
}

static inline int put_num(PyObject *o, Py_ssize_t off, double v)
{
    PyObject *f = PyFloat_FromDouble(v);
    if (!f) return -1;
    put(o, off, f);
    return 0;
}

static Py_ssize_t slot(PyTypeObject *type, const char *name)
{
    PyObject *d = PyObject_GetAttrString((PyObject *)type, name);
    if (!d) return -1;
    Py_ssize_t off = -1;
    if (Py_IS_TYPE(d, &PyMemberDescr_Type) && ((PyMemberDescrObject *)d)->d_member->type == T_OBJECT_EX)
        off = ((PyMemberDescrObject *)d)->d_member->offset;
    else
        PyErr_Format(PyExc_TypeError, "%s.%s is not a slot", type->tp_name, name);
    Py_DECREF(d);
    return off;
}

/* bind(Troop, Building, Trap, Projectile, ARMED, tick, eps, ring, sub, pad, cs, ts) */
static PyObject *py_bind(PyObject *_, PyObject *args)
{
    PyObject *t, *b, *p, *s, *armed;
    if (!PyArg_ParseTuple(args, "O!O!O!O!Oddiiiii", &PyType_Type, &t, &PyType_Type, &b, &PyType_Type, &p,
                          &PyType_Type, &s, &armed, &TICK, &EPS, &RING, &SUB, &PAD, &CS, &TS)) return NULL;
    PyTypeObject *type;
#define FIND(table, name) if ((table.name = slot(type, #name)) < 0) return NULL;
#define FT(name) FIND(T, name)
#define FB(name) FIND(B, name)
#define FP(name) FIND(P, name)
#define FS(name) FIND(S, name)
    type = (PyTypeObject *)t; TROOP_SLOTS(FT)
    type = (PyTypeObject *)b; BUILDING_SLOTS(FB)
    type = (PyTypeObject *)p; TRAP_SLOTS(FP)
    type = (PyTypeObject *)s; SHOT_SLOTS(FS)
    Py_XSETREF(TroopT, (PyTypeObject *)Py_NewRef(t));
    Py_XSETREF(BuildingT, (PyTypeObject *)Py_NewRef(b));
    Py_XSETREF(TrapT, (PyTypeObject *)Py_NewRef(p));
    Py_XSETREF(ShotT, (PyTypeObject *)Py_NewRef(s));
    Py_XSETREF(ARMED, Py_NewRef(armed));
    Py_RETURN_NONE;
}

/* twin(o): a new object of the same slotted class with the same values. */
static PyObject *py_twin(PyObject *_, PyObject *o)
{
    PyTypeObject *type = Py_TYPE(o);
    if (type != BuildingT && type != TrapT)
        return PyErr_Format(PyExc_TypeError, "twin() copies buildings and traps, not a %s", type->tp_name);
    PyObject *new = type->tp_alloc(type, 0);
    if (!new) return NULL;
    /* An object of a slotted class is its header and its slots. */
    for (Py_ssize_t off = sizeof(PyObject); off < type->tp_basicsize; off += sizeof(PyObject *))
        AT(new, off) = Py_XNewRef(AT(o, off));
    return new;
}

/* What the loops need of a unit's stats (World's `_mold`). */
typedef struct {
    PyObject_HEAD
    PyObject *stats;
    int flags, housing;
    double range, speed, hp;
} Mold;

enum { FLIES = 1, GOES = 2, FIGHTS = 4, PET = 8, WALLS = 16, BURROWS = 32, TRIPS = 64, JUMPS = 128, HUNTS = 256,
       HITS_AIR = 512, HITS_GROUND = 1024, RETURNS = 2048, SIEGE = 4096, HERO = 8192 };

static int Mold_init(Mold *m, PyObject *args, PyObject *kw)
{
    PyObject *stats;
    if (!PyArg_ParseTuple(args, "Oiiddd", &stats, &m->flags, &m->housing, &m->range, &m->speed, &m->hp)) return -1;
    Py_XSETREF(m->stats, Py_NewRef(stats));
    return 0;
}

static void Mold_dealloc(Mold *m)
{
    Py_XDECREF(m->stats);
    Py_TYPE(m)->tp_free((PyObject *)m);
}

static PyMemberDef Mold_members[] = {
    {"stats", T_OBJECT_EX, offsetof(Mold, stats), READONLY, NULL},
    {"flags", T_INT, offsetof(Mold, flags), READONLY, NULL},
    {NULL}
};

static PyTypeObject MoldType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "clashrl._core.Mold",
    .tp_basicsize = sizeof(Mold),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)Mold_init,
    .tp_dealloc = (destructor)Mold_dealloc,
    .tp_members = Mold_members,
};

/* The parts of a World that stay the same objects for the whole battle. */
typedef struct {
    PyObject_HEAD
    PyObject *ground, *air, *terr, *jterr, *ground_traps, *air_traps;
    double unit_bonus, air_bonus, forget, interval;
} Kit;

static int Kit_init(Kit *k, PyObject *args, PyObject *kw)
{
    PyObject *g, *a, *t, *j, *gt, *at;
    if (!PyArg_ParseTuple(args, "O!O!O!OOOdddd", &PyList_Type, &g, &PyList_Type, &a, &PyList_Type, &t, &j, &gt, &at,
                          &k->unit_bonus, &k->air_bonus, &k->forget, &k->interval)) return -1;
    if (PyList_GET_SIZE(t) != CS * CS || (j != Py_None && (!PyList_CheckExact(j) || PyList_GET_SIZE(j) != CS * CS))
        || (gt != Py_None && (!PyList_CheckExact(gt) || PyList_GET_SIZE(gt) != TS * TS))
        || (at != Py_None && (!PyList_CheckExact(at) || PyList_GET_SIZE(at) != TS * TS))) {
        PyErr_SetString(PyExc_ValueError, "a grid of the wrong size");
        return -1;
    }
    Py_XSETREF(k->ground, Py_NewRef(g));
    Py_XSETREF(k->air, Py_NewRef(a));
    Py_XSETREF(k->terr, Py_NewRef(t));
    Py_XSETREF(k->jterr, Py_NewRef(j));
    Py_XSETREF(k->ground_traps, Py_NewRef(gt));
    Py_XSETREF(k->air_traps, Py_NewRef(at));
    return 0;
}

static int Kit_traverse(Kit *k, visitproc visit, void *arg)
{
    Py_VISIT(k->ground); Py_VISIT(k->air); Py_VISIT(k->terr); Py_VISIT(k->jterr);
    Py_VISIT(k->ground_traps); Py_VISIT(k->air_traps);
    return 0;
}

static int Kit_clear(Kit *k)
{
    Py_CLEAR(k->ground); Py_CLEAR(k->air); Py_CLEAR(k->terr); Py_CLEAR(k->jterr);
    Py_CLEAR(k->ground_traps); Py_CLEAR(k->air_traps);
    return 0;
}

static void Kit_dealloc(Kit *k)
{
    PyObject_GC_UnTrack(k);
    Kit_clear(k);
    Py_TYPE(k)->tp_free((PyObject *)k);
}

static PyTypeObject KitType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "clashrl._core.Kit",
    .tp_basicsize = sizeof(Kit),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)Kit_init,
    .tp_dealloc = (destructor)Kit_dealloc,
    .tp_traverse = (traverseproc)Kit_traverse,
    .tp_clear = (inquiry)Kit_clear,
};

static inline Mold *mold(PyObject *t)
{
    PyObject *m = AT(t, T.mold);
    /* A unit given other stats since: world.py plays its ticks. */
    return m && Py_IS_TYPE(m, &MoldType) && ((Mold *)m)->stats == AT(t, T.stats) ? (Mold *)m : NULL;
}

static inline double dist2(PyObject *u, double x, double y) { return sq(NUM(u, T.x) - x) + sq(NUM(u, T.y) - y); }

/* math.hypot, which is not the C library's to the last bit. */
static double hypot2(double a, double b)
{
    PyObject *v[2] = {PyFloat_FromDouble(a), PyFloat_FromDouble(b)};
    PyObject *r = v[0] && v[1] ? PyObject_Vectorcall(py_hypot, v, 2, NULL) : NULL;
    double d = r ? PyFloat_AS_DOUBLE(r) : Py_NAN;
    Py_XDECREF(v[0]); Py_XDECREF(v[1]); Py_XDECREF(r);
    return d;
}

/* World._step_toward, on numbers */
static void step_toward(double *x, double *y, double gx, double gy, double dist)
{
    double dx = gx - *x, dy = gy - *y, d = hypot2(dx, dy);
    if (d < EPS) return;
    double f = dist / d;
    if (1.0 < f) f = 1.0;
    *x += dx * f;
    *y += dy * f;
}

/* pathing.line_clear on numbers; -1 off the grid. */
static int clear_line(PyObject *terr, int s, double x0, double y0, double x1, double y1)
{
    int ix = (int)x0, iy = (int)y0;
    int n = abs((int)x1 - ix) + abs((int)y1 - iy);
    double dx = x1 - x0, dy = y1 - y0, tx, ty, ddx, ddy;
    int sx, sy;
    if (dx > 0.0) { sx = s; tx = (ix + 1 - x0) / dx; ddx = 1.0 / dx; }
    else if (dx < 0.0) { sx = -s; tx = (ix - x0) / dx; ddx = -1.0 / dx; }
    else { sx = 0; tx = INF; ddx = 0.0; }
    if (dy > 0.0) { sy = 1; ty = (iy + 1 - y0) / dy; ddy = 1.0 / dy; }
    else if (dy < 0.0) { sy = -1; ty = (iy - y0) / dy; ddy = -1.0 / dy; }
    else { sy = 0; ty = INF; ddy = 0.0; }
    Py_ssize_t i = (Py_ssize_t)(ix + 1) * s + iy + 1, size = PyList_GET_SIZE(terr);
    while (n-- > 0) {
        if (tx < ty) { tx += ddx; i += sx; }
        else { ty += ddy; i += sy; }
        if (i < 0 || i >= size) return -1;
        PyObject *v = PyList_GET_ITEM(terr, i);
        if (PyObject_IsTrue(v)) return 0;
    }
    return 1;
}

static PyObject *py_line_clear(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 6 || !PyList_CheckExact(a[0])) {
        PyErr_SetString(PyExc_TypeError, "line_clear(terr, s, x0, y0, x1, y1)");
        return NULL;
    }
    int s = (int)PyLong_AsLong(a[1]);
    double x0 = num(a[2]), y0 = num(a[3]), x1 = num(a[4]), y1 = num(a[5]);
    if (PyErr_Occurred()) return NULL;
    int ok = clear_line(a[0], s, x0, y0, x1, y1);
    if (ok < 0) { PyErr_SetString(PyExc_IndexError, "list index out of range"); return NULL; }
    return PyBool_FromLong(ok);
}

/* World._line_clear on numbers */
static int walk_clear(PyObject *terr, double px, double py, double gx, double gy, double d, double r)
{
    double back = r > 0.1 ? r - 0.1 : 1e-6;
    if (d <= back) return 1;
    double f = (1.0 - back / d) * SUB;
    double x0 = (px + RING) * SUB, y0 = (py + RING) * SUB;
    return clear_line(terr, CS, x0, y0, x0 + (gx - px) * f, y0 + (gy - py) * f);
}

/* Could a unit that has moved to (x, y) set off a trap there? */
static int trapped(PyObject *grid, double x, double y)
{
    if (grid == Py_None) return 0;
    Py_ssize_t i = (Py_ssize_t)(int)(x + RING) * TS + (int)(y + RING);
    if (i < 0 || i >= PyList_GET_SIZE(grid)) return 1;
    PyObject *traps = PyList_GET_ITEM(grid, i);
    if (traps == Py_None) return 0;
    for (Py_ssize_t k = 0; k < PyList_GET_SIZE(traps); k++) {
        PyObject *p = PyList_GET_ITEM(traps, k);
        if (!Py_IS_TYPE(p, TrapT)) return 1;
        PyObject *state = AT(p, P.state);
        if (state != ARMED && PyUnicode_Compare(state, ARMED) != 0) continue;
        double r = NUM(p, P.radius);
        if (sq(x - NUM(p, P.cx)) + sq(y - NUM(p, P.cy)) <= r * r) return 1;
    }
    return 0;
}

static inline double pace(PyObject *t, Mold *m)       /* Troop.speed */
{
    double v = m->speed + NUM(t, T.speed_add) + NUM(t, T.haste_add), chill = NUM(t, T.chill);
    return chill != 0.0 ? v * (1.0 - chill) : v;
}

/* How far a point is from a building's core: dx, dy (0 inside). */
static inline void core_gap(PyObject *b, double px, double py, double *dx, double *dy)
{
    double a = NUM(b, B.kx0) - px;
    if (a < 0.0) { a = px - NUM(b, B.kx1); if (a < 0.0) a = 0.0; }
    *dx = a;
    a = NUM(b, B.ky0) - py;
    if (a < 0.0) { a = py - NUM(b, B.ky1); if (a < 0.0) a = 0.0; }
    *dy = a;
}

static inline double clamp(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }

static inline int moved(PyObject *t, double x, double y)
{
    return put_num(t, T.x, x) < 0 || put_num(t, T.y, y) < 0 ? -1 : 1;
}

/* World._fight. 1: played, 0: world.py's turn, -1: error */
static int quiet_fight(Kit *k, PyObject *t, Mold *m, PyObject *foe, long long tick)
{
    Mold *fm;
    if (!Py_IS_TYPE(foe, TroopT) || !(fm = mold(foe)) || NUM(foe, T.hp) <= 0) return 0;
    double x = NUM(t, T.x), y = NUM(t, T.y), fx = NUM(foe, T.x), fy = NUM(foe, T.y);
    double dx = fx - x, dy = fy - y, d2 = dx * dx + dy * dy, r = m->range + k->unit_bonus;
    if (d2 <= r * r)
        return AT(t, T.foe_close) == Py_True && tick < INT(t, T.fire_tick);
    if ((fm->flags & FLIES) && !(m->flags & HITS_AIR)) return 0;
    if (!(m->flags & FLIES)) {
        if (m->flags & HUNTS) return 0;
        if (clear_line(k->terr, CS, (x + RING) * SUB, (y + RING) * SUB, (fx + RING) * SUB, (fy + RING) * SUB) != 1)
            return 0;
    }
    int under = AT(t, T.under) == Py_True;
    if ((m->flags & BURROWS) && !under) return 0;
    step_toward(&x, &y, fx, fy, pace(t, m) * TICK);
    if ((m->flags & TRIPS) && !under && trapped(m->flags & FLIES ? k->air_traps : k->ground_traps, x, y)) return 0;
    put(t, T.foe_close, Py_NewRef(Py_False));
    return moved(t, x, y);
}

/* The quiet part of World._update_troop, with _walk. 1: played, 0: world.py's turn, -1: error */
static int quiet_troop(Kit *k, PyObject *t, long long tick, double now)
{
    if (INT(t, T.frozen) > tick) {
        put(t, T.wake, Py_NewRef(AT(t, T.frozen)));
        return 1;
    }
    Mold *m = mold(t);
    if (!m || !(m->flags & FIGHTS) || INT(t, T.egg) || AT(t, T.rejoin) != Py_False) return 0;
    if (m->flags & PET) {
        PyObject *h = AT(t, T.owner), *aim = Py_None;
        if (h != Py_None && NUM(h, T.hp) > 0) aim = AT(h, T.target);
        if (aim != AT(t, T.aim)) return 0;
    }
    PyObject *foe = AT(t, T.foe);
    if (foe != Py_None) return quiet_fight(k, t, m, foe, tick);
    if (!(m->flags & GOES) || AT(t, T.search_at) != Py_None) return 0;
    PyObject *target = AT(t, T.target), *wall = AT(t, T.blocking_wall);
    if (!Py_IS_TYPE(target, BuildingT) || NUM(target, B.hp) <= 0 || AT(target, B.hidden) != Py_False) return 0;
    PyObject *victim = target;
    if (wall != Py_None) {
        if (!Py_IS_TYPE(wall, BuildingT) || NUM(wall, B.hp) <= 0) return 0;
        victim = wall;
    }
    double x = NUM(t, T.x), y = NUM(t, T.y), dx, dy, r = m->range;
    int flies = m->flags & FLIES, in_range;
    if (flies) {
        r += k->air_bonus;
        dx = NUM(victim, B.cx) - x; dy = NUM(victim, B.cy) - y;
        in_range = dx * dx + dy * dy <= r * r;
    } else {
        core_gap(victim, x, y, &dx, &dy);
        in_range = dx * dx + dy * dy < r * r;
    }
    if (in_range) {
        if (AT(t, T.engaged) != victim || tick >= INT(t, T.fire_tick)) return 0;
        put(t, T.wake, Py_NewRef(AT(t, T.fire_tick)));
        return 1;
    }
    if (now - NUM(t, T.last_search) >= k->forget && !(m->flags & WALLS)) return 0;
    int under = AT(t, T.under) == Py_True, trips = (m->flags & TRIPS) && !under;
    double budget = pace(t, m) * TICK;
    if (flies) {
        step_toward(&x, &y, NUM(target, B.cx), NUM(target, B.cy), budget);
        if (trips && trapped(k->air_traps, x, y)) return 0;
        put(t, T.engaged, Py_NewRef(Py_None));
        return moved(t, x, y);
    }
    if ((m->flags & BURROWS) && !under) return 0;
    /* World._walk */
    double chill = NUM(t, T.chill);
    budget = (m->speed + NUM(t, T.speed_add) + NUM(t, T.haste_add)) * TICK;
    if (chill != 0.0) budget *= 1.0 - chill;
    double r2 = r * r, wx = 0.0, wy = 0.0;
    PyObject *path = AT(t, T.path);
    long long at = INT(t, T.path_i), start = at;
    int heading = 0, there = 0;
    if (path != Py_None && !PyList_CheckExact(path)) return 0;
    while (path != Py_None && budget > EPS) {
        if (at >= PyList_GET_SIZE(path)) { path = Py_None; break; }
        long c = PyLong_AsLong(PyList_GET_ITEM(path, at));
        wx = ((double)(c / CS - PAD) + 0.5) / SUB;
        wy = ((double)(c % CS - PAD) + 0.5) / SUB;
        dx = wx - x; dy = wy - y;
        double d = sqrt(dx * dx + dy * dy);
        if (d > budget) {
            double f = budget / d;
            x += dx * f;
            y += dy * f;
            heading = 1;
            break;
        }
        x = wx; y = wy;
        budget -= d;
        at++;
        core_gap(victim, wx, wy, &dx, &dy);
        double d2 = dx * dx + dy * dy;
        if (d2 < r2) { there = 1; break; }
        PyObject *terr = (m->flags & JUMPS) || INT(t, T.heroic_until) > tick ? k->jterr : k->terr;
        if (terr == Py_None) return 0;
        int ok = walk_clear(terr, wx, wy, clamp(wx, NUM(victim, B.kx0), NUM(victim, B.kx1)),
                            clamp(wy, NUM(victim, B.ky0), NUM(victim, B.ky1)), sqrt(d2), r);
        if (ok < 0) return 0;
        if (ok) path = Py_None;
    }
    if (!heading && !there && budget > EPS) {
        dx = clamp(x, NUM(victim, B.kx0), NUM(victim, B.kx1)) - x;
        dy = clamp(y, NUM(victim, B.ky0), NUM(victim, B.ky1)) - y;
        double d = hypot2(dx, dy);
        if (!(d < EPS)) {
            double f = budget / d;
            if (f > 1.0) f = 1.0;
            x = x + dx * f;
            y = y + dy * f;
        }
    }
    if (trips && trapped(k->ground_traps, x, y)) return 0;
    PyObject *way = heading ? Py_BuildValue("dd", wx, wy) : Py_NewRef(Py_None);
    if (!way) return -1;
    put(t, T.waypoint, way);
    put(t, T.engaged, Py_NewRef(Py_None));
    if (path != AT(t, T.path)) put(t, T.path, Py_NewRef(path));
    if (at != start) {
        PyObject *v = PyLong_FromLongLong(at);
        if (!v) return -1;
        put(t, T.path_i, v);
    }
    return moved(t, x, y);
}

/* The end of a loop over objects: the place of one for world.py, or an error. */
#define LEAVE(q, i) do { \
        if ((q) < 0 || PyErr_Occurred()) return NULL; \
        if (!(q)) return PyLong_FromSsize_t(i); } while (0)

/* troops(kit, live, start, tick, now) */
static PyObject *py_troops(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 5 || !Py_IS_TYPE(a[0], &KitType) || !PyList_CheckExact(a[1]) || !TroopT)
        return PyErr_Format(PyExc_TypeError, "troops(kit, live, start, tick, now)");
    PyObject *live = a[1];
    long long tick = PyLong_AsLongLong(a[3]);
    double now = num(a[4]);
    for (Py_ssize_t i = PyLong_AsSsize_t(a[2]); i < PyList_GET_SIZE(live); i++) {
        PyObject *t = PyList_GET_ITEM(live, i);
        if (!Py_IS_TYPE(t, TroopT)) return PyErr_Format(PyExc_TypeError, "not a Troop");
        if (INT(t, T.wake) > tick || !(NUM(t, T.hp) > 0)) continue;
        int q = quiet_troop((Kit *)a[0], t, tick, now);
        LEAVE(q, i);
    }
    return PyLong_FromLong(-1);
}

/* World._in_reach */
static int in_reach(PyObject *d, PyObject *t)
{
    PyObject *home = AT(d, T.home);
    double x = NUM(t, T.x), y = NUM(t, T.y);
    if (home != Py_None && sq(x - NUM(home, B.cx)) + sq(y - NUM(home, B.cy)) > NUM(d, T.leash2)) return 0;
    return sq(x - NUM(d, T.x)) + sq(y - NUM(d, T.y)) <= NUM(d, T.sight2);
}

/* The quiet part of World._update_defender */
static int quiet_defender(Kit *k, PyObject *d, long long tick, double now)
{
    if (INT(d, T.frozen) > tick) return 1;
    Mold *m = mold(d);
    if (!m) return 0;
    PyObject *home = AT(d, T.home), *foe = AT(d, T.foe);
    if (home != Py_None && !Py_IS_TYPE(home, BuildingT)) return 0;
    double x = NUM(d, T.x), y = NUM(d, T.y);
    if (foe == Py_None) {
        if (now + EPS >= NUM(d, T.search_at)) {
            for (int air = 0; air < 2; air++) {
                if (!(m->flags & (air ? HITS_AIR : HITS_GROUND))) continue;
                PyObject *pool = air ? k->air : k->ground;
                for (Py_ssize_t i = 0; i < PyList_GET_SIZE(pool); i++) {
                    PyObject *t = PyList_GET_ITEM(pool, i);
                    if (NUM(t, T.hp) > 0 && INT(t, T.cloak) <= tick && in_reach(d, t)) return 0;
                }
            }
            if (put_num(d, T.search_at, now + k->interval) < 0) return -1;
        }
        if (home != Py_None && ((m->flags & RETURNS) || NUM(home, B.hp) > 0)) {
            step_toward(&x, &y, NUM(home, B.cx), NUM(home, B.cy), pace(d, m) * TICK);
            return moved(d, x, y);
        }
        return 1;
    }
    if (NUM(foe, T.hp) <= 0 || !in_reach(d, foe)) return 0;
    double fx = NUM(foe, T.x), fy = NUM(foe, T.y), dx = fx - x, dy = fy - y, r = m->range + k->unit_bonus;
    if (dx * dx + dy * dy <= r * r)
        return AT(d, T.foe_close) == Py_True && tick < INT(d, T.fire_tick);
    put(d, T.foe_close, Py_NewRef(Py_False));
    step_toward(&x, &y, fx, fy, pace(d, m) * TICK);
    return moved(d, x, y);
}

/* defenders(kit, out, start, tick, now) */
static PyObject *py_defenders(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 5 || !Py_IS_TYPE(a[0], &KitType) || !PyList_CheckExact(a[1]) || !TroopT)
        return PyErr_Format(PyExc_TypeError, "defenders(kit, out, start, tick, now)");
    PyObject *out = a[1];
    long long tick = PyLong_AsLongLong(a[3]);
    double now = num(a[4]);
    for (Py_ssize_t i = PyLong_AsSsize_t(a[2]); i < PyList_GET_SIZE(out); i++) {
        PyObject *d = PyList_GET_ITEM(out, i);
        if (!Py_IS_TYPE(d, TroopT)) return PyErr_Format(PyExc_TypeError, "not a Troop");
        if (!(NUM(d, T.hp) > 0)) continue;
        int q = quiet_defender((Kit *)a[0], d, tick, now);
        LEAVE(q, i);
    }
    return PyLong_FromLong(-1);
}

/* The kinds of defenses (world._defense_kind). */
enum { OTHER = 0, PLAIN, BEAM, BEAMS, ARCHERS, VOLLEY, SWEEPER, EAGLE, TOWER, HIDER, SPIKY };

/* Is an attacking unit that a defense could take in reach of it? */
static int anyone(PyObject *b, int kind, long long tick, PyObject *beams)
{
    PyObject *pools = AT(b, B.pools);
    double cx = NUM(b, B.cx), cy = NUM(b, B.cy), rmax = NUM(b, B.reach2), rmin = NUM(b, B.min_reach2);
    for (Py_ssize_t p = 0; p < PyTuple_GET_SIZE(pools); p++) {
        PyObject *pool = PyTuple_GET_ITEM(pools, p);
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(pool); i++) {
            PyObject *t = PyList_GET_ITEM(pool, i);
            if (!(NUM(t, T.hp) > 0)) continue;
            double dx = NUM(t, T.x) - cx, dy = NUM(t, T.y) - cy;
            double d = kind == PLAIN || kind == SWEEPER ? dx * dx + dy * dy : sq(dx) + sq(dy);
            if (!(d <= rmax) || (d < rmin && kind != BEAM && kind != BEAMS && kind != SPIKY)) continue;
            if (kind == SPIKY) return 1;
            if (INT(t, T.cloak) > tick || (kind == VOLLEY && AT(t, T.under) == Py_True)) continue;
            int taken = 0;
            for (Py_ssize_t j = 0; beams && j < PyTuple_GET_SIZE(beams); j++)
                taken |= PyTuple_GET_ITEM(beams, j) == t;
            if (!taken) return 1;
        }
    }
    return 0;
}

/* target(building, tick): the unit a plain or single-beam defense takes, the
   nearest in reach and the first of equals (World._update_defense), or None */
static PyObject *py_target(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 2 || !Py_IS_TYPE(a[0], BuildingT)) return PyErr_Format(PyExc_TypeError, "target(building, tick)");
    PyObject *b = a[0], *pools = AT(b, B.pools), *best = Py_None;
    long long tick = PyLong_AsLongLong(a[1]);
    int plain = PyLong_AsLong(AT(b, B.kind)) != BEAM;
    double cx = NUM(b, B.cx), cy = NUM(b, B.cy), rmax = NUM(b, B.reach2), least = INF;
    double rmin = plain ? NUM(b, B.min_reach2) : 0.0;
    for (Py_ssize_t p = 0; p < PyTuple_GET_SIZE(pools); p++) {
        PyObject *pool = PyTuple_GET_ITEM(pools, p);
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(pool); i++) {
            PyObject *t = PyList_GET_ITEM(pool, i);
            if (!(NUM(t, T.hp) > 0)) continue;
            double dx = NUM(t, T.x) - cx, dy = NUM(t, T.y) - cy;
            double d = plain ? dx * dx + dy * dy : sq(dx) + sq(dy);
            if (d < least && rmin <= d && d <= rmax && INT(t, T.cloak) <= tick) { best = t; least = d; }
        }
    }
    return PyErr_Occurred() ? NULL : Py_NewRef(best);
}

/* foe(kit, defender, tick): the unit World._update_defender goes for, or None */
static PyObject *py_foe(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 3 || !Py_IS_TYPE(a[0], &KitType) || !Py_IS_TYPE(a[1], TroopT))
        return PyErr_Format(PyExc_TypeError, "foe(kit, defender, tick)");
    PyObject *d = a[1], *best = Py_None, *stats = AT(d, T.stats);
    Mold *m = mold(d);
    if (!m) return PyErr_Format(PyExc_ValueError, "no mold of %R", stats);
    long long tick = PyLong_AsLongLong(a[2]);
    double x = NUM(d, T.x), y = NUM(d, T.y), least = INF;
    for (int air = 0; air < 2; air++) {
        if (!(m->flags & (air ? HITS_AIR : HITS_GROUND))) continue;
        PyObject *pool = air ? ((Kit *)a[0])->air : ((Kit *)a[0])->ground;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(pool); i++) {
            PyObject *t = PyList_GET_ITEM(pool, i);
            if (!(NUM(t, T.hp) > 0)) continue;
            double q = dist2(t, x, y);
            if (q < least && INT(t, T.cloak) <= tick && in_reach(d, t)) { best = t; least = q; }
        }
    }
    return PyErr_Occurred() ? NULL : Py_NewRef(best);
}

/* The quiet part of World._update_defense */
static int quiet_defense(Kit *k, PyObject *b, long long tick, double now, int alive, int totems, double weight)
{
    long kind = PyLong_AsLong(AT(b, B.kind));
    if (INT(b, B.stage) == 0) return 1;
    if (kind == OTHER || AT(b, B.judged) != AT(b, B.stats) || !AT(b, B.pools) || !AT(b, B.reach2)) return 0;
    if (kind == SPIKY) return INT(b, B.spiky_from) >= 0 || !anyone(b, kind, tick, NULL);
    double before = NUM(b, B.cooldown), cd = before - TICK, stun = NUM(b, B.stun), windup = 0.0;
    int winds = 0, looks = 0;
    if (cd < EPS) cd = 0.0;
    PyObject *target = AT(b, B.target);
    if (stun > 0.0) {
        if (kind == BEAM || kind == BEAMS) return 0;
        if (put_num(b, B.stun, stun - TICK > EPS ? stun - TICK : 0.0) < 0) return -1;
        goto cool;
    }
    if (kind == HIDER) goto cool;
    if (kind == TOWER) {
        if (tick >= INT(b, B.ready_at) && alive) {
            if (totems || anyone(b, kind, tick, NULL)) return 0;
            if (INT(b, B.dwell_from) != -1) return 0;
        }
        goto cool;
    }
    if (kind == EAGLE) {
        if (weight < NUM(b, B.most) || cd > 0.0 || !alive) goto cool;
        return 0;
    }
    if (!alive && !totems && kind != SWEEPER) {
        if (target != Py_None || (AT(b, B.beams) != Py_None && PyTuple_GET_SIZE(AT(b, B.beams)))) return 0;
        goto cool;
    }
    if (kind == BEAMS || kind == ARCHERS) {
        PyObject *beams = AT(b, B.beams);
        Py_ssize_t n = PyTuple_GET_SIZE(beams);
        double cx = NUM(b, B.cx), cy = NUM(b, B.cy), rmax = NUM(b, B.reach2), rmin = NUM(b, B.min_reach2);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *t = PyTuple_GET_ITEM(beams, i);
            if (!(NUM(t, T.hp) > 0) || INT(t, T.cloak) > tick) return 0;
            double d = sq(NUM(t, T.x) - cx) + sq(NUM(t, T.y) - cy);
            if (!(d <= rmax) || (kind == ARCHERS && !(rmin <= d))) return 0;
        }
        if (n < NUM(b, B.most) && now + EPS >= NUM(b, B.search_at)) {
            if (totems || anyone(b, kind, tick, beams)) return 0;
            looks = 1;
        }
        if (target != (n ? PyTuple_GET_ITEM(beams, 0) : Py_None)) return 0;
        if (!n) goto cool;
    } else {
        if (target != Py_None && kind != VOLLEY) {
            if (kind == SWEEPER || !(NUM(target, T.hp) > 0)) return 0;
            double dx = NUM(target, T.x) - NUM(b, B.cx), dy = NUM(target, T.y) - NUM(b, B.cy);
            double d = kind == PLAIN ? dx * dx + dy * dy : sq(dx) + sq(dy);
            if (d > NUM(b, B.reach2) || (kind == PLAIN && d < NUM(b, B.min_reach2))) return 0;
        }
        if (target == Py_None) {
            if (!(now + EPS < NUM(b, B.search_at))) {
                if ((totems && kind != SWEEPER) || anyone(b, kind, tick, NULL)) return 0;
                looks = 1;
            }
            goto cool;
        }
    }
    /* On a target: winding up, or waiting for the next shot? */
    windup = NUM(b, B.windup);
    if (windup > 0.0) {
        windup -= TICK;
        if (!(windup > EPS)) return 0;
        winds = 1;
    } else if (!(cd > 0.0)) {
        return 0;
    }
cool:
    if (cd != before && put_num(b, B.cooldown, cd) < 0) return -1;
    if (winds && put_num(b, B.windup, windup) < 0) return -1;
    if (looks && put_num(b, B.search_at, now + k->interval) < 0) return -1;
    return 1;
}

/* defenses(kit, buildings, start, tick, now, someone alive?, totems?, deployed weight) */
static PyObject *py_defenses(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 8 || !Py_IS_TYPE(a[0], &KitType) || !PyTuple_CheckExact(a[1]) || !BuildingT)
        return PyErr_Format(PyExc_TypeError, "defenses(kit, buildings, start, tick, now, alive, totems, weight)");
    PyObject *all = a[1];
    long long tick = PyLong_AsLongLong(a[3]);
    double now = num(a[4]), weight = num(a[7]);
    int alive = PyObject_IsTrue(a[5]), totems = PyObject_IsTrue(a[6]);
    for (Py_ssize_t i = PyLong_AsSsize_t(a[2]); i < PyTuple_GET_SIZE(all); i++) {
        PyObject *b = PyTuple_GET_ITEM(all, i);
        if (!Py_IS_TYPE(b, BuildingT)) return PyErr_Format(PyExc_TypeError, "not a Building");
        if (!(NUM(b, B.hp) > 0)) continue;
        int q = quiet_defense((Kit *)a[0], b, tick, now, alive, totems, weight);
        LEAVE(q, i);
    }
    return PyLong_FromLong(-1);
}

/* shots(projectiles, start): the ones that fly on (World._update_projectiles) */
static PyObject *py_shots(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyList_CheckExact(a[0]) || !ShotT)
        return PyErr_Format(PyExc_TypeError, "shots(projectiles, start)");
    PyObject *all = a[0];
    for (Py_ssize_t i = PyLong_AsSsize_t(a[1]); i < PyList_GET_SIZE(all); i++) {
        PyObject *p = PyList_GET_ITEM(all, i);
        if (!Py_IS_TYPE(p, ShotT)) return PyErr_Format(PyExc_TypeError, "not a Projectile");
        PyObject *tgt = AT(p, S.target), *tx = AT(p, S.target_x), *ty = AT(p, S.target_y);
        double splash = NUM(p, S.splash);
        if (PyObject_IsTrue(AT(p, S.homing)) || splash <= 0.0) {
            if (!Py_IS_TYPE(tgt, TroopT)) LEAVE(0, i);
            if (NUM(tgt, T.hp) > 0) { tx = AT(tgt, T.x); ty = AT(tgt, T.y); }
            else if (splash <= 0.0) LEAVE(0, i);
        }
        double x = NUM(p, S.x), y = NUM(p, S.y), dx = num(tx) - x, dy = num(ty) - y;
        double d = sqrt(dx * dx + dy * dy), step = NUM(p, S.speed) * TICK;
        if (d <= step) LEAVE(0, i);
        double f = step / d;
        put(p, S.target_x, Py_NewRef(tx));
        put(p, S.target_y, Py_NewRef(ty));
        if (put_num(p, S.x, x + dx * f) < 0 || put_num(p, S.y, y + dy * f) < 0) return NULL;
        if (PyErr_Occurred()) return NULL;
    }
    return PyLong_FromLong(-1);
}

/* ------------------------------------------------------------ scans of world.py

   The same loops stand in world.py for a World without this module. */

/* A unit in an aura that has room for so much housing space: the biggest
   first, of equals the one deployed first. */
typedef struct { PyObject *u; long housing, id; int in; } Guest;

static int by_size(const void *p, const void *q)
{
    const Guest *a = p, *b = q;
    if (a->housing != b->housing) return a->housing > b->housing ? -1 : 1;
    return a->id < b->id ? -1 : a->id > b->id;
}

/* gems(live, gemmed, warden, radius^2, room, percent, cap): World._warden_aura
   for one Warden: the units with his life gem from now on (None, and nothing
   done, if one of them has no Mold of its stats). */
static PyObject *py_gems(PyObject *_, PyObject *args)
{
    PyObject *live, *gemmed, *w;
    double r2, pct, cap;
    long room, need = 0;
    if (!PyArg_ParseTuple(args, "O!O!O!dldd", &PyList_Type, &live, &PyList_Type, &gemmed, TroopT, &w, &r2, &room,
                          &pct, &cap)) return NULL;
    double x = NUM(w, T.x), y = NUM(w, T.y);
    Py_ssize_t n = 0, inside = 0, had = 0, old = PyList_GET_SIZE(gemmed);
    Guest *near = PyMem_Malloc((PyList_GET_SIZE(live) + 1) * sizeof(Guest));
    if (!near) return PyErr_NoMemory();
    PyObject *keep = NULL;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(live); i++) {
        PyObject *u = PyList_GET_ITEM(live, i);
        if (u == w || !(NUM(u, T.hp) > 0) || !(dist2(u, x, y) <= r2)) continue;
        Mold *m = mold(u);
        if (!m) { PyMem_Free(near); Py_RETURN_NONE; }
        near[n++] = (Guest){u, m->housing, PyLong_AsLong(AT(u, T.id)), 1};
        need += m->housing;
    }
    if (PyErr_Occurred()) goto done;
    if (need > room) qsort(near, n, sizeof(Guest), by_size);
    for (Py_ssize_t i = 0; i < n; i++) {
        if ((near[i].in = near[i].housing <= room)) {
            room -= near[i].housing;
            inside++;
            had += AT(near[i].u, T.gem) != Py_None;
        }
    }
    /* A unit has a gem if and only if it is in `gemmed`. */
    if (inside == had && had == old) { keep = Py_NewRef(gemmed); goto done; }
    if (!(keep = PyList_New(0))) goto done;
    for (Py_ssize_t i = 0; i < old; i++) {
        PyObject *u = PyList_GET_ITEM(gemmed, i);
        int in = 0;
        for (Py_ssize_t j = 0; j < n && !in; j++) in = near[j].in && near[j].u == u;
        if (in) {
            if (PyList_Append(keep, u) < 0) goto fail;
        } else {
            put(u, T.gem, Py_NewRef(Py_None));
            if (put_num(u, T.shield, 0.0) < 0) goto fail;
        }
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *u = near[i].u;
        if (!near[i].in || AT(u, T.gem) != Py_None) continue;
        double more = NUM(u, T.hp) * pct / 100.0;
        if (cap < more) more = cap;
        put(u, T.gem, Py_NewRef(w));
        if (put_num(u, T.shield, more) < 0 || PyList_Append(keep, u) < 0) goto fail;
    }
    if (!PyErr_Occurred()) goto done;
fail:
    Py_CLEAR(keep);
done:
    PyMem_Free(near);
    return keep;
}

/* wards(live, warded, [(apprentice, radius^2, percent)], [(warden, percent, cap)]):
   World._apprentice_aura: the units with extra hit points from now on (None,
   and nothing done, if one of them has no Mold of its stats). */
static PyObject *py_wards(PyObject *_, PyObject *args)
{
    PyObject *live, *warded, *auras, *gems;
    if (!PyArg_ParseTuple(args, "O!O!O!O!", &PyList_Type, &live, &PyList_Type, &warded, &PyList_Type, &auras,
                          &PyList_Type, &gems)) return NULL;
    struct { PyObject *w; double x, y, r2, pct; } aura[64];
    Py_ssize_t na = PyList_GET_SIZE(auras);
    if (na > 64) return PyErr_Format(PyExc_ValueError, "at most 64 apprentice wardens");
    for (Py_ssize_t j = 0; j < na; j++) {
        if (!PyArg_ParseTuple(PyList_GET_ITEM(auras, j), "O!dd", TroopT, &aura[j].w, &aura[j].r2, &aura[j].pct))
            return NULL;
        aura[j].x = NUM(aura[j].w, T.x);
        aura[j].y = NUM(aura[j].w, T.y);
    }
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(live); i++)
        if (!mold(PyList_GET_ITEM(live, i))) Py_RETURN_NONE;
    PyObject *keep = PyList_New(0);
    if (!keep) return NULL;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(warded); i++) {
        PyObject *u = PyList_GET_ITEM(warded, i);
        if (!(NUM(u, T.hp) > 0) && (put_num(u, T.ward, 0.0) < 0 || put_num(u, T.ward_max, 0.0) < 0)) goto fail;
    }
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(live); i++) {
        PyObject *u = PyList_GET_ITEM(live, i);
        if (!(NUM(u, T.hp) > 0)) continue;
        Mold *m = mold(u);
        double pct = 0.0, x = NUM(u, T.x), y = NUM(u, T.y);
        if (!(m->flags & SIEGE))
            for (Py_ssize_t j = 0; j < na; j++)
                if (aura[j].pct > pct && u != aura[j].w && sq(x - aura[j].x) + sq(y - aura[j].y) <= aura[j].r2)
                    pct = aura[j].pct;
        double want = m->hp * pct / 100.0, top = NUM(u, T.ward_max), ward = NUM(u, T.ward);
        PyObject *gem = AT(u, T.gem);
        if (gem != Py_None && want > 0.0)
            for (Py_ssize_t j = 0; j < PyList_GET_SIZE(gems); j++) {
                PyObject *w;
                double share, cap;
                if (!PyArg_ParseTuple(PyList_GET_ITEM(gems, j), "Odd", &w, &share, &cap)) goto fail;
                if (w != gem) continue;
                double has = m->hp * share / 100.0;
                if (cap < has) has = cap;
                want = want - has;
                if (!(want > 0.0)) want = 0.0;
                break;
            }
        double now = want > top ? ward + (want - top) : ward > want ? want : ward;
        if (now != ward && put_num(u, T.ward, now) < 0) goto fail;
        if (want != top && put_num(u, T.ward_max, want) < 0) goto fail;
        if (want > 0.0 && PyList_Append(keep, u) < 0) goto fail;
    }
    if (!PyErr_Occurred()) return keep;
fail:
    Py_DECREF(keep);
    return NULL;
}

/* near(units, x, y, radius^2): the live ones that near, in their order */
static PyObject *py_near(PyObject *_, PyObject *args)
{
    PyObject *units;
    double x, y, r2;
    if (!PyArg_ParseTuple(args, "O!ddd", &PyList_Type, &units, &x, &y, &r2)) return NULL;
    PyObject *out = PyList_New(0);
    for (Py_ssize_t i = 0; out && i < PyList_GET_SIZE(units); i++) {
        PyObject *u = PyList_GET_ITEM(units, i);
        if (NUM(u, T.hp) > 0 && dist2(u, x, y) <= r2 && PyList_Append(out, u) < 0) Py_CLEAR(out);
    }
    if (out && PyErr_Occurred()) Py_CLEAR(out);
    return out;
}

/* World._can_fight. -1: the line leaves the grid */
static int can_fight(Kit *k, PyObject *t, Mold *m, PyObject *d, Mold *dm, double d2)
{
    if ((dm->flags & FLIES) && !(m->flags & HITS_AIR)) return 0;
    if ((m->flags & HUNTS) && (dm->flags & HERO)) return 1;
    double r = m->range + k->unit_bonus;
    if ((m->flags & FLIES) || d2 <= r * r) return 1;
    return clear_line(k->terr, CS, (NUM(t, T.x) + RING) * SUB, (NUM(t, T.y) + RING) * SUB,
                      (NUM(d, T.x) + RING) * SUB, (NUM(d, T.y) + RING) * SUB);
}

/* rival(kit, unit, out, limit): the defending unit World._alert turns it on:
   the nearest within `limit` (squared) it can fight, the last of equals */
static PyObject *py_rival(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 4 || !Py_IS_TYPE(a[0], &KitType) || !Py_IS_TYPE(a[1], TroopT) || !PyList_CheckExact(a[2]))
        return PyErr_Format(PyExc_TypeError, "rival(kit, unit, out, limit)");
    PyObject *u = a[1], *out = a[2], *best = Py_None;
    Mold *m = mold(u), *dm;
    double x = NUM(u, T.x), y = NUM(u, T.y), least = num(a[3]);
    if (!m) return PyErr_Format(PyExc_ValueError, "a unit without a mold of its stats");
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(out); i++) {
        PyObject *d = PyList_GET_ITEM(out, i);
        if (!(NUM(d, T.hp) > 0)) continue;
        double q = dist2(d, x, y);
        if (!(q <= least)) continue;
        if (!(dm = mold(d))) return PyErr_Format(PyExc_ValueError, "a unit without a mold of its stats");
        int ok = can_fight((Kit *)a[0], u, m, d, dm, q);
        if (ok < 0) return PyErr_Format(PyExc_IndexError, "list index out of range");
        if (ok) { best = d; least = q; }
    }
    return PyErr_Occurred() ? NULL : Py_NewRef(best);
}

/* thickest(units, x, y, min^2, max^2, tick, radius^2): World._eagle_aim's choice */
static PyObject *py_thickest(PyObject *_, PyObject *args)
{
    PyObject *units, *best = Py_None;
    double x, y, lo, hi, r2, most = -1.0;
    long long tick;
    if (!PyArg_ParseTuple(args, "O!ddddLd", &PyList_Type, &units, &x, &y, &lo, &hi, &tick, &r2)) return NULL;
    Py_ssize_t n = PyList_GET_SIZE(units);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PyList_GET_ITEM(units, i);
        double d = dist2(t, x, y), score = 0.0;
        if (d < lo || d > hi || INT(t, T.cloak) > tick) continue;
        double tx = NUM(t, T.x), ty = NUM(t, T.y);
        for (Py_ssize_t j = 0; j < n; j++) {
            PyObject *u = PyList_GET_ITEM(units, j);
            double dx = NUM(u, T.x) - tx, dy = NUM(u, T.y) - ty, q = dx * dx + dy * dy;
            /* pow() only where it could matter */
            if (q > r2 * (1 + 1e-12) || (q >= r2 * (1 - 1e-12) && !(sq(dx) + sq(dy) <= r2))) continue;
            score += NUM(u, T.hp);
        }
        if (score > most) { best = t; most = score; }
    }
    return PyErr_Occurred() ? NULL : Py_NewRef(best);
}

/* nearest(buildings, x, y): World._nearest */
static PyObject *py_nearest(PyObject *_, PyObject *args)
{
    PyObject *pool, *best = Py_None;
    double x, y, least = INF;
    if (!PyArg_ParseTuple(args, "O!dd", &PyList_Type, &pool, &x, &y)) return NULL;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(pool); i++) {
        PyObject *b = PyList_GET_ITEM(pool, i);
        double dx = NUM(b, B.cx) - x, dy = NUM(b, B.cy) - y, d = dx * dx + dy * dy;
        if (d < least) { best = b; least = d; }
    }
    return PyErr_Occurred() ? NULL : Py_NewRef(best);
}

/* closer(buildings, x, y, d2, flies): is one of them as near as that
   (its center for a flying unit, its core for the others; World._pick_foe)? */
static PyObject *py_closer(PyObject *_, PyObject *args)
{
    PyObject *pool;
    double x, y, d2;
    int flies;
    if (!PyArg_ParseTuple(args, "O!dddp", &PyList_Type, &pool, &x, &y, &d2, &flies)) return NULL;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(pool); i++) {
        PyObject *b = PyList_GET_ITEM(pool, i);
        double dx, dy, d;
        if (flies) {
            d = sq(NUM(b, B.cx) - x) + sq(NUM(b, B.cy) - y);
        } else {
            core_gap(b, x, y, &dx, &dy);
            d = dx * dx + dy * dy;
        }
        if (d <= d2) Py_RETURN_TRUE;
    }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_FALSE;
}

/* footprints(occ, stride, size, buildings, x, y, r): World._buildings_near */
static PyObject *py_footprints(PyObject *_, PyObject *args)
{
    PyObject *occ, *buildings;
    int s, size, n = 0;
    double px, py, r;
    long ids[512];
    if (!PyArg_ParseTuple(args, "O!iiO!ddd", &PyList_Type, &occ, &s, &size, &PyList_Type, &buildings, &px, &py, &r))
        return NULL;
    if (PyList_GET_SIZE(occ) < (Py_ssize_t)s * (size + 1)) return PyErr_Format(PyExc_ValueError, "a grid too small");
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    int x0 = (int)(px - r), x1 = (int)(px + r), y0 = (int)(py - r), y1 = (int)(py + r);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > size - 1) x1 = size - 1;
    if (y1 > size - 1) y1 = size - 1;
    for (int x = x0; x <= x1; x++)
        for (int y = y0; y <= y1; y++) {
            long id = PyLong_AsLong(PyList_GET_ITEM(occ, (Py_ssize_t)(x + 1) * s + 1 + y));
            if (id < 0 || id >= PyList_GET_SIZE(buildings)) continue;
            int seen = 0;
            for (int k = n - 1; k >= 0 && !seen; k--) seen = ids[k] == id;
            if (seen) continue;
            if (n == 512) { PyErr_SetString(PyExc_ValueError, "too many buildings in one blast"); goto fail; }
            ids[n++] = id;
            PyObject *b = PyList_GET_ITEM(buildings, id);
            if (!(NUM(b, B.hp) > 0)) continue;
            double dx = NUM(b, B.x) - px, dy = NUM(b, B.y) - py, e = px - NUM(b, B.x1), f = py - NUM(b, B.y1);
            if (!(dx > 0.0)) dx = 0.0;
            if (e > dx) dx = e;
            if (!(dy > 0.0)) dy = 0.0;
            if (f > dy) dy = f;
            double q = dx * dx + dy * dy, r2 = r * r;
            /* math.hypot only where it could matter */
            if (q > r2 * (1 + 1e-9) || (q >= r2 * (1 - 1e-9) && !(hypot2(dx, dy) <= r))) continue;
            if (PyList_Append(out, b) < 0) goto fail;
        }
    if (!PyErr_Occurred()) return out;
fail:
    Py_DECREF(out);
    return NULL;
}

/* straight(terr, x, y, building, range): the way straight to a building's
   core if nothing stands in it, else None (the first part of World._plan) */
static PyObject *py_straight(PyObject *_, PyObject *const *a, Py_ssize_t nargs)
{
    if (nargs != 5 || !PyList_CheckExact(a[0]) || !Py_IS_TYPE(a[3], BuildingT))
        return PyErr_Format(PyExc_TypeError, "straight(terr, x, y, building, range)");
    PyObject *b = a[3];
    double x = num(a[1]), y = num(a[2]), r = num(a[4]);
    double gx = clamp(x, NUM(b, B.kx0), NUM(b, B.kx1)), gy = clamp(y, NUM(b, B.ky0), NUM(b, B.ky1));
    double d = sqrt(sq(gx - x) + sq(gy - y));
    int ok = walk_clear(a[0], x, y, gx, gy, d, r);
    if (PyErr_Occurred()) return NULL;
    if (ok < 0) return PyErr_Format(PyExc_IndexError, "list index out of range");
    if (!ok) Py_RETURN_NONE;
    return PyFloat_FromDouble(d);
}

/* ranked(boxes, x, y, k): (squared distance to the core, id, building) of the
   k nearest of World._boxes, nearest first, the lower id first of equals. */
static PyObject *py_ranked(PyObject *_, PyObject *args)
{
    PyObject *boxes;
    double px, py;
    int k, n = 0;
    if (!PyArg_ParseTuple(args, "O!ddi", &PyList_Type, &boxes, &px, &py, &k)) return NULL;
    struct { double d; long id; PyObject *box; } best[32];
    if (k > 32) return PyErr_Format(PyExc_ValueError, "at most 32");
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(boxes); i++) {
        PyObject *box = PyList_GET_ITEM(boxes, i);
        double dx = num(PyTuple_GET_ITEM(box, 0)) - px, dy;
        if (dx < 0.0) { dx = px - num(PyTuple_GET_ITEM(box, 1)); if (dx < 0.0) dx = 0.0; }
        dy = num(PyTuple_GET_ITEM(box, 2)) - py;
        if (dy < 0.0) { dy = py - num(PyTuple_GET_ITEM(box, 3)); if (dy < 0.0) dy = 0.0; }
        double d = dx * dx + dy * dy;
        if (n == k && (!k || d > best[n - 1].d)) continue;
        long id = PyLong_AsLong(PyTuple_GET_ITEM(box, 4));
        int j = n < k ? n++ : n;
        for (; j > 0 && (d < best[j - 1].d || (d == best[j - 1].d && id < best[j - 1].id)); j--)
            if (j < k) best[j] = best[j - 1];
        if (j < k) { best[j].d = d; best[j].id = id; best[j].box = box; }
    }
    if (PyErr_Occurred()) return NULL;
    PyObject *out = PyList_New(n);
    for (int j = 0; out && j < n; j++) {
        PyObject *e = Py_BuildValue("dOO", best[j].d, PyTuple_GET_ITEM(best[j].box, 4), PyTuple_GET_ITEM(best[j].box, 5));
        if (!e) { Py_CLEAR(out); break; }
        PyList_SET_ITEM(out, j, e);
    }
    return out;
}

static PyMethodDef methods[] = {
    {"settle", py_settle, METH_VARARGS, NULL},
    {"catch_up", py_catch_up, METH_VARARGS, NULL},
    {"trace", py_trace, METH_VARARGS, NULL},
#define FAST(name) {#name, (PyCFunction)(void (*)(void))py_##name, METH_FASTCALL, NULL}
    FAST(line_clear), FAST(troops), FAST(defenders), FAST(defenses), FAST(shots),
    {"bind", py_bind, METH_VARARGS, NULL},
    {"twin", py_twin, METH_O, NULL},
    FAST(straight), FAST(target), FAST(foe), FAST(rival),
#define ARGS(name) {#name, py_##name, METH_VARARGS, NULL}
    ARGS(gems), ARGS(wards), ARGS(near), ARGS(thickest), ARGS(nearest), ARGS(closer), ARGS(footprints),
    {"ranked", py_ranked, METH_VARARGS, NULL},
    {NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_core", NULL, -1, methods};

PyMODINIT_FUNC PyInit__core(void)
{
    DIAG = STEP * sqrt(2.0);
    PyObject *math = PyImport_ImportModule("math");
    if (!math) return NULL;
    Py_XSETREF(py_hypot, PyObject_GetAttrString(math, "hypot"));
    Py_DECREF(math);
    if (!py_hypot || PyType_Ready(&FieldType) < 0 || PyType_Ready(&MoldType) < 0 || PyType_Ready(&KitType) < 0)
        return NULL;
    PyObject *m = PyModule_Create(&module);
    if (m && (PyModule_AddObjectRef(m, "Field", (PyObject *)&FieldType) < 0
              || PyModule_AddObjectRef(m, "Mold", (PyObject *)&MoldType) < 0
              || PyModule_AddObjectRef(m, "Kit", (PyObject *)&KitType) < 0)) Py_CLEAR(m);
    return m;
}
