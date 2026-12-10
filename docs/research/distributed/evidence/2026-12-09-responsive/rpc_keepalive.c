// LD_PRELOAD shim for llama-server: TCP keepalive + TCP_USER_TIMEOUT on every outgoing TCP connection (the RPC
// worker links), so a silently dropped worker (power/network loss) errors the socket in ~3 s instead of hanging.
// Probes are answered by the worker's kernel, so a busy worker (long prefill) is never mistaken for a dead one.
// Tune with RPC_KA_MS (default 3000). Build: gcc -shared -fPIC -O2 -o rpc_keepalive.so rpc_keepalive.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
int connect(int fd, const struct sockaddr *a, socklen_t l) {
    static int (*real)(int, const struct sockaddr *, socklen_t);
    if (!real) real = dlsym(RTLD_NEXT, "connect");
    int type = 0; socklen_t tl = sizeof type;
    if (a && (a->sa_family == AF_INET || a->sa_family == AF_INET6) &&
        getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &tl) == 0 && type == SOCK_STREAM) {
        const char *e = getenv("RPC_KA_MS"); int ms = e ? atoi(e) : 3000, one = 1, s = ms >= 2000 ? ms / 2000 : 1;
        int keep = errno;  // setsockopt must not disturb connect()'s errno
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &s, sizeof s);
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &one, sizeof one);
        setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &ms, sizeof ms);
        errno = keep;
    }
    return real(fd, a, l);
}
