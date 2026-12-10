#pragma once
// Keep the C ABI usable from hosts without an embedded Python interpreter.
// Each large-budget handle owns one isolated worker on a private local socket.
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char **environ;
#endif

namespace sampling085 {
class CertifiedWorker {
    int fd = -1;
    pid_t child = -1;
    const pid_t owner = getpid();
    bool disconnected = false;
    int slots;
    bool transfer(void *data, size_t length, bool writing) {
        if (getpid() != owner)
            return false;
        auto bytes = static_cast<char *>(data);
        while (length) {
#ifdef MSG_NOSIGNAL
            constexpr int send_flags = MSG_NOSIGNAL;
#else
            constexpr int send_flags = 0;
#endif
            const auto amount =
                writing ? send(fd, bytes, length, send_flags) : recv(fd, bytes, length, 0);
            if (amount < 0 && errno == EINTR)
                continue;
            if (amount <= 0) {
                disconnected = true;
                return false;
            }
            bytes += amount;
            length -= size_t(amount);
        }
        return true;
    }
    bool put(const void *data, size_t bytes) {
        return transfer(const_cast<void *>(data), bytes, true);
    }
    bool get(void *data, size_t bytes) {
        return transfer(data, bytes, false);
    }
    bool header(int op, int mode, int arg) {
        const int32_t words[] = {op, mode, arg};
        return put(words, sizeof(words));
    }
    int status() {
        int32_t value;
        return get(&value, sizeof(value)) ? value : -1;
    }
    void stop() {
        if (fd >= 0) {
            if (getpid() == owner)
                shutdown(fd, SHUT_RDWR);
            close(fd);
            fd = -1;
        }
        if (child > 0 && getpid() == owner) {
            while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
            }
            child = -1;
        }
    }
    static void library_location() {}

public:
    CertifiedWorker(int n, uint64_t seed) : slots(n) {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<void *>(&library_location), &info) || !info.dli_fname)
            throw std::runtime_error("cannot locate the sampling085 library");
        const auto script = std::filesystem::canonical(info.dli_fname).parent_path().parent_path() /
                            "reference" / "runtime_worker.py";
        const char *command = std::getenv("SAMPLING085_PYTHON");
        if (!command || !*command)
            command = "python3";
        const auto budget = std::to_string(n), initial = std::to_string(seed);
        const char *arguments[] = {command,         "-I",   "-B", script.c_str(), budget.c_str(),
                                   initial.c_str(), nullptr};
        int sockets[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets))
            throw std::runtime_error("cannot create sampler socket");
        // Keep both original descriptors above stderr even in hosts with closed standard streams.
        for (int &s : sockets) {
            int copy = fcntl(s, F_DUPFD_CLOEXEC, 3);
            close(s);
            s = copy;
        }
        if (sockets[0] < 0 || sockets[1] < 0) {
            if (sockets[0] >= 0)
                close(sockets[0]);
            if (sockets[1] >= 0)
                close(sockets[1]);
            throw std::runtime_error("cannot reserve sampler descriptors");
        }
#ifdef SO_NOSIGPIPE
        int yes = 1;
        if (setsockopt(sockets[0], SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes))) {
            close(sockets[0]);
            close(sockets[1]);
            throw std::runtime_error("cannot configure sampler socket");
        }
#endif
        posix_spawn_file_actions_t actions;
        int rc = posix_spawn_file_actions_init(&actions);
        if (!rc) {
            rc = posix_spawn_file_actions_adddup2(&actions, sockets[1], STDIN_FILENO);
            if (!rc)
                rc = posix_spawn_file_actions_adddup2(&actions, sockets[1], STDOUT_FILENO);
#ifdef __APPLE__
            auto env = *_NSGetEnviron();
#else
            auto env = environ;
#endif
            if (!rc) {
                pid_t spawned = -1;
                rc = posix_spawnp(&spawned, command, &actions, nullptr, const_cast<char **>(arguments),
                                  env);
                if (!rc)
                    child = spawned;
            }
            posix_spawn_file_actions_destroy(&actions);
        }
        fd = sockets[0];
        close(sockets[1]);
        if (rc || status() != 0) {
            stop();
            throw std::runtime_error("cannot start certified sampler");
        }
    }
    CertifiedWorker(const CertifiedWorker &) = delete;
    CertifiedWorker &operator=(const CertifiedWorker &) = delete;
    ~CertifiedWorker() {
        stop();
    }
    bool connected() const {
        return !disconnected && getpid() == owner;
    }
    int prepare(const float *p, int m, const int32_t *order) {
        if (!header(0, order != nullptr, m) || !put(p, sizeof(float) * size_t(m)) ||
            (order && !put(order, sizeof(int32_t) * size_t(m))))
            return -1;
        return status();
    }
    int draw(int mode, int first, int32_t *a, double *w) {
        if (!header(1, mode, first))
            return -1;
        int rc = status();
        if (rc)
            return rc;
        return get(a, sizeof(*a) * size_t(slots)) && get(w, sizeof(*w) * size_t(slots)) ? 0 : -1;
    }
    int query(int mode, const int32_t *a, double *q, double *w) {
        if (!header(2, mode, 0) || !put(a, sizeof(*a) * size_t(slots)))
            return -1;
        int rc = status();
        if (rc)
            return rc;
        return get(q, sizeof(*q)) && get(w, sizeof(*w) * size_t(slots)) ? 0 : -1;
    }
};
} // namespace sampling085
