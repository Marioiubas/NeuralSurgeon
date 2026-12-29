/* Loaded into a training process with LD_PRELOAD. Before a thread changes or opens a file below GATE_ROOT, it asks the
 * coordinator (harness.py) and waits for the answer: go on, or fail with this error number. While the coordinator says
 * that the disk is full, every write below GATE_ROOT fails with ENOSPC. The wall clock is the coordinator's.
 *
 * It decides nothing itself. What a process asked and what the system answered is also written to GATE_LOG, which the
 * coordinator uses to look up afterwards where a fault struck.
 *
 * Each thread has a connection of its own. gate_say() is for worker.py, which announces the steps that touch no file. */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define FILES 4096

struct shared {
    _Atomic long long now_ns; /* what the wall clock shows */
    _Atomic int full;
};

static struct shared *shared;
static char root[PATH_MAX];
static size_t root_length;
static char socket_path[108];
static int log_file = -1;
static pid_t self;
/* Whether the write to this open file has been announced: a step is asked for once, at its first write. */
static _Atomic char announced[FILES];
static __thread int connection = -1;
static __thread int inside; /* our own calls are not the program's */

#define REAL(name) \
    static __typeof__(name) *real; \
    if (!real) real = (__typeof__(name) *)dlsym(RTLD_NEXT, #name)

static void die(const char *what) {
    char text[200];
    int n = snprintf(text, sizeof text, "gate: %s: %s\n", what, strerror(errno));
    syscall(SYS_write, 2, text, n);
    syscall(SYS_exit_group, 97);
}

static __attribute__((constructor)) void start(void) {
    const char *r = getenv("GATE_ROOT"), *s = getenv("GATE_SOCKET"), *m = getenv("GATE_SHARED"), *l = getenv("GATE_LOG");
    if (!r || !s || !m || !l) return; /* loaded, and not wanted */
    snprintf(root, sizeof root, "%s/", r);
    snprintf(socket_path, sizeof socket_path, "%s", s);
    int fd = syscall(SYS_openat, AT_FDCWD, m, O_RDWR | O_CLOEXEC, 0);
    if (fd < 0) die("shared page");
    shared = mmap(NULL, sizeof *shared, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (shared == MAP_FAILED) die("shared page");
    syscall(SYS_close, fd);
    log_file = syscall(SYS_openat, AT_FDCWD, l, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (log_file < 0) die("log");
    self = getpid();
    unsetenv("LD_PRELOAD"); /* nothing that it starts has it */
    root_length = strlen(root);
}

static int ours(void) {
    return root_length && !inside && getpid() == self;
}

/* The full name of what a call names, or 0 if that is not below the root. */
static int below(int dir, const char *path, char *full) {
    char base[PATH_MAX];
    if (path[0] == '/') {
        if (snprintf(full, PATH_MAX, "%s", path) >= PATH_MAX) return 0;
    } else {
        char link[64];
        if (dir == AT_FDCWD) snprintf(link, sizeof link, "/proc/self/cwd");
        else snprintf(link, sizeof link, "/proc/self/fd/%d", dir);
        ssize_t n = syscall(SYS_readlinkat, AT_FDCWD, link, base, sizeof base - 1);
        if (n < 0) return 0;
        base[n] = 0;
        if (snprintf(full, PATH_MAX, "%.*s/%s", (int)n, base, path) >= PATH_MAX) return 0;
    }
    return strncmp(full, root, root_length) == 0;
}

static int below_fd(int fd, char *full) {
    char link[64];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    ssize_t n = syscall(SYS_readlinkat, AT_FDCWD, link, full, PATH_MAX - 1);
    if (n < 0) return 0;
    full[n] = 0;
    return strncmp(full, root, root_length) == 0;
}

/* A thread may hold Python's lock here (torch.save does). Others have to be able to run while it waits. */
static int (*holds)(void);
static void *(*let_go)(void);
static void (*take_back)(void *);

static int ask(const char *line, size_t length) {
    int answer = 0;
    if (connection < 0) {
        struct sockaddr_un to = {.sun_family = AF_UNIX};
        strcpy(to.sun_path, socket_path);
        connection = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (connection < 0 || connect(connection, (struct sockaddr *)&to, sizeof to)) die("connect");
        char hello[64];
        int n = snprintf(hello, sizeof hello, "hello\t%d\t%ld", (int)self, (long)syscall(SYS_gettid));
        if (send(connection, hello, n, MSG_NOSIGNAL) != n) die("hello");
    }
    if (!let_go) {
        holds = (int (*)(void))dlsym(RTLD_DEFAULT, "PyGILState_Check");
        take_back = (void (*)(void *))dlsym(RTLD_DEFAULT, "PyEval_RestoreThread");
        let_go = (void *(*)(void))dlsym(RTLD_DEFAULT, "PyEval_SaveThread");
    }
    void *state = holds && holds() ? let_go() : NULL;
    if (send(connection, line, length, MSG_NOSIGNAL) != (ssize_t)length) die("ask");
    ssize_t n;
    while ((n = recv(connection, &answer, sizeof answer, 0)) < 0 && errno == EINTR) {}
    if (n != sizeof answer) syscall(SYS_exit_group, 98); /* the coordinator is gone */
    if (state) take_back(state);
    return answer;
}

int gate_say(const char *text) {
    if (!root_length) return 0;
    inside++;
    int answer = ask(text, strlen(text));
    inside--;
    return answer;
}

static int before(const char *what, const char *path, const char *to) {
    char line[2 * PATH_MAX + 32];
    int kept = errno;
    inside++;
    int n = snprintf(line, sizeof line, "%s\t%s\t%s", what, path + root_length, to ? to + root_length : "");
    int answer = ask(line, n < (int)sizeof line ? n : (int)sizeof line - 1);
    inside--;
    errno = answer ? answer : kept;
    return answer;
}

/* One line for each call: thread, call, name, and 0 or the error number. */
static void after(const char *what, const char *path, const char *to, int ok) {
    char line[2 * PATH_MAX + 64];
    int kept = errno;
    int n = snprintf(line, sizeof line, "%ld\t%s\t%s\t%s\t%d\n", (long)syscall(SYS_gettid), what, path + root_length,
                     to ? to + root_length : "", ok ? 0 : kept);
    syscall(SYS_write, log_file, line, n < (int)sizeof line ? n : (int)sizeof line - 1);
    errno = kept;
}

/* ---- opening ---- */

static const char *way(int flags) {
    return (flags & O_ACCMODE) == O_RDONLY ? "read" : "open";
}

#define OPEN(dir, path, flags, call) \
    char full[PATH_MAX]; \
    if (!ours() || !below(dir, path, full)) return call; \
    if (before(way(flags), full, NULL)) return -1; \
    int fd = call; \
    if (fd >= 0 && fd < FILES) announced[fd] = 0; \
    after(way(flags), full, NULL, fd >= 0); \
    return fd

#define MODE(flags) \
    mode_t mode = 0; \
    if ((flags) & (O_CREAT | __O_TMPFILE)) { \
        va_list rest; \
        va_start(rest, flags); \
        mode = va_arg(rest, mode_t); \
        va_end(rest); \
    }

int open(const char *path, int flags, ...) {
    MODE(flags)
    REAL(open);
    OPEN(AT_FDCWD, path, flags, real(path, flags, mode));
}

int open64(const char *path, int flags, ...) {
    MODE(flags)
    REAL(open64);
    OPEN(AT_FDCWD, path, flags, real(path, flags, mode));
}

int openat(int dir, const char *path, int flags, ...) {
    MODE(flags)
    REAL(openat);
    OPEN(dir, path, flags, real(dir, path, flags, mode));
}

int openat64(int dir, const char *path, int flags, ...) {
    MODE(flags)
    REAL(openat64);
    OPEN(dir, path, flags, real(dir, path, flags, mode));
}

static FILE *stream(FILE *(*real)(const char *, const char *), const char *path, const char *mode) {
    char full[PATH_MAX];
    if (!ours() || !below(AT_FDCWD, path, full)) return real(path, mode);
    const char *what = mode[0] == 'r' && !strchr(mode, '+') ? "read" : "open";
    if (before(what, full, NULL)) return NULL;
    FILE *f = real(path, mode);
    if (f && fileno(f) < FILES) announced[fileno(f)] = 0;
    after(what, full, NULL, f != NULL);
    return f;
}

FILE *fopen(const char *path, const char *mode) {
    REAL(fopen);
    return stream(real, path, mode);
}

FILE *fopen64(const char *path, const char *mode) {
    REAL(fopen64);
    return stream(real, path, mode);
}

/* ---- writing ---- */

/* 0, or -1 if this write fails. */
static int writes(int fd) {
    char full[PATH_MAX];
    if (!ours() || fd < 0) return 0;
    int first = fd >= FILES || !announced[fd];
    int full_disk = atomic_load(&shared->full);
    if (!first && !full_disk) return 0;
    if (!below_fd(fd, full)) {
        if (fd < FILES) announced[fd] = 1;
        return 0;
    }
    if (first) {
        if (fd < FILES) announced[fd] = 1;
        if (before("write", full, NULL)) return -1;
        full_disk = atomic_load(&shared->full); /* it may have filled up while this waited */
    }
    if (full_disk) errno = ENOSPC;
    if (first || full_disk) after("write", full, NULL, !full_disk);
    return full_disk ? -1 : 0;
}

ssize_t write(int fd, const void *data, size_t size) {
    REAL(write);
    return writes(fd) ? -1 : real(fd, data, size);
}

ssize_t writev(int fd, const struct iovec *parts, int count) {
    REAL(writev);
    return writes(fd) ? -1 : real(fd, parts, count);
}

ssize_t pwrite(int fd, const void *data, size_t size, off_t at) {
    REAL(pwrite);
    return writes(fd) ? -1 : real(fd, data, size, at);
}

ssize_t pwrite64(int fd, const void *data, size_t size, off64_t at) {
    REAL(pwrite64);
    return writes(fd) ? -1 : real(fd, data, size, at);
}

ssize_t sendfile(int to, int from, off_t *at, size_t size) {
    REAL(sendfile);
    return writes(to) ? -1 : real(to, from, at, size);
}

ssize_t sendfile64(int to, int from, off64_t *at, size_t size) {
    REAL(sendfile64);
    return writes(to) ? -1 : real(to, from, at, size);
}

ssize_t copy_file_range(int from, off64_t *a, int to, off64_t *b, size_t size, unsigned flags) {
    REAL(copy_file_range);
    return writes(to) ? -1 : real(from, a, to, b, size, flags);
}

/* ---- names ---- */

#define NAME(what, dir, path, call) \
    char full[PATH_MAX]; \
    if (!ours() || !below(dir, path, full)) return call; \
    if (before(what, full, NULL)) return -1; \
    int result = call; \
    after(what, full, NULL, result == 0); \
    return result

int unlink(const char *path) {
    REAL(unlink);
    NAME("unlink", AT_FDCWD, path, real(path));
}

int unlinkat(int dir, const char *path, int flags) {
    REAL(unlinkat);
    NAME(flags & AT_REMOVEDIR ? "rmdir" : "unlink", dir, path, real(dir, path, flags));
}

int rmdir(const char *path) {
    REAL(rmdir);
    NAME("rmdir", AT_FDCWD, path, real(path));
}

int mkdir(const char *path, mode_t mode) {
    REAL(mkdir);
    NAME("mkdir", AT_FDCWD, path, real(path, mode));
}

int mkdirat(int dir, const char *path, mode_t mode) {
    REAL(mkdirat);
    NAME("mkdir", dir, path, real(dir, path, mode));
}

static int renames(int from_dir, const char *from, int to_dir, const char *to, unsigned flags) {
    char a[PATH_MAX], b[PATH_MAX];
    int watched = ours() && below(from_dir, from, a) && below(to_dir, to, b);
    if (watched && before("rename", a, b)) return -1;
    int result = syscall(SYS_renameat2, from_dir, from, to_dir, to, flags);
    if (watched) after("rename", a, b, result == 0);
    return result;
}

int rename(const char *from, const char *to) {
    return renames(AT_FDCWD, from, AT_FDCWD, to, 0);
}

int renameat(int from_dir, const char *from, int to_dir, const char *to) {
    return renames(from_dir, from, to_dir, to, 0);
}

int renameat2(int from_dir, const char *from, int to_dir, const char *to, unsigned flags) {
    return renames(from_dir, from, to_dir, to, flags);
}

/* ---- the wall clock ---- */

int clock_gettime(clockid_t which, struct timespec *out) {
    REAL(clock_gettime);
    if (!root_length || (which != CLOCK_REALTIME && which != CLOCK_REALTIME_COARSE)) return real(which, out);
    long long ns = atomic_load(&shared->now_ns);
    out->tv_sec = ns / 1000000000;
    out->tv_nsec = ns % 1000000000;
    return 0;
}

int gettimeofday(struct timeval *restrict out, void *restrict zone) {
    struct timespec now;
    (void)zone;
    clock_gettime(CLOCK_REALTIME, &now);
    out->tv_sec = now.tv_sec;
    out->tv_usec = now.tv_nsec / 1000;
    return 0;
}

time_t time(time_t *out) {
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    if (out) *out = now.tv_sec;
    return now.tv_sec;
}
