// An exported system (omm/tools/export_system.py's flat binary): parameters, exceptions, OpenMM's reference forces.
#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace omm {

struct HostSystem {
    int n = 0, nexc = 0;
    double box[3] = {0, 0, 0}, cutoff = 0, tol = 0;
    double boxOff[3] = {0, 0, 0};                      // OpenMM's reduced triclinic box's off-diagonal (b_x, c_x, c_y); zero: rectangular
    std::vector<double> pos, q, sig, eps;              // pos: n*3
    std::vector<int> ei, ej;
    std::vector<double> eqq, esig, eeps;
    std::vector<double> ref_force; double ref_energy = 0;
    // the rest of the system (present in exports since 2026-11-23; nbtest does not need it)
    bool full = false;
    std::vector<double> mass;
    std::vector<int> bi, bj; std::vector<double> br0, bk;
    std::vector<int> ai, aj, ak; std::vector<double> at0, akk;
    std::vector<int> ti, tj, tk, tl, tn; std::vector<double> tph, tkk;
    std::vector<int> ci, cj; std::vector<double> cd;
    std::vector<double> all_force; double all_energy = 0;
    double disp = 0;                                   // the dispersion correction's coefficient (the correction: disp / V)

    static HostSystem load(const std::string& path) {
#if defined(__unix__) || defined(__APPLE__)
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct FdGuard {
            int fd;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        } fg{fd};
        struct stat st{};
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            if (st.st_size <= 0) return loadFromBytes(nullptr, 0, path);
            const size_t sz = (size_t)st.st_size;
            void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mapped != MAP_FAILED) {
                ::close(fd);
                fg.fd = -1;
                struct MmapGuard {
                    void* p; size_t n;
                    ~MmapGuard() { if (p && p != MAP_FAILED) ::munmap(p, n); }
                } mg{mapped, sz};
#ifdef MADV_SEQUENTIAL
                if (sz >= (1u << 20)) (void)::madvise(mapped, sz, MADV_SEQUENTIAL);
#endif
                return loadFromBytes(static_cast<const uint8_t*>(mapped), sz, path);
            }
        }
        std::vector<uint8_t> raw;
        uint8_t chunk[65536];
        for (;;) {
            const ssize_t got = ::read(fg.fd, chunk, sizeof(chunk));
            if (got < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("read failed: " + path);
            }
            if (got == 0) break;
            raw.insert(raw.end(), chunk, chunk + got);
        }
        return loadFromBytes(raw.data(), raw.size(), path);
#else
        struct FileCloser { void operator()(FILE* p) const { if (p) fclose(p); } };
        std::unique_ptr<FILE, FileCloser> fp(fopen(path.c_str(), "rb"));
        if (!fp) throw std::runtime_error("cannot open " + path);
        FILE* f = fp.get();
        std::vector<uint8_t> raw;
        uint8_t chunk[65536];
        for (;;) {
            const size_t got = fread(chunk, 1, sizeof(chunk), f);
            if (std::ferror(f)) throw std::runtime_error("read failed: " + path);
            if (got == 0) break;
            raw.insert(raw.end(), chunk, chunk + got);
        }
        return loadFromBytes(raw.data(), raw.size(), path);
#endif
    }

private:
    static HostSystem loadFromBytes(const uint8_t* cur, size_t rem, const std::string& path) {
        static_assert(sizeof(int) == sizeof(int32_t), "HostSystem expects 32-bit int");
        HostSystem s;
        auto rdBytes = [&](void* dst, size_t bytes) {
            if (rem < bytes) throw std::runtime_error("short read: " + path);
            if (bytes) std::memcpy(dst, cur, bytes);
            cur += bytes;
            rem -= bytes;
        };
        auto rdCount = [&]() -> int32_t {
            int32_t m = 0;
            rdBytes(&m, 4);
            if (m < 0) throw std::runtime_error("negative section count: " + path);
            return m;
        };
        auto vecD = [&](std::vector<double>& v, size_t cnt) {
            if (cnt > rem / sizeof(double)) throw std::runtime_error("short read: " + path);
            const size_t bytes = cnt * sizeof(double);
            v.resize(cnt);
            if (bytes) std::memcpy(v.data(), cur, bytes);
            cur += bytes;
            rem -= bytes;
        };
        auto vecI = [&](std::vector<int>& v, size_t cnt) {
            if (cnt > rem / sizeof(int32_t)) throw std::runtime_error("short read: " + path);
            const size_t bytes = cnt * sizeof(int32_t);
            v.resize(cnt);
            if (bytes) std::memcpy(v.data(), cur, bytes);
            cur += bytes;
            rem -= bytes;
        };

        int32_t h[3];
        rdBytes(h, 12);
        if (h[0] != 0x4f4d4d31) throw std::runtime_error(path + " is not an omm system (magic)");
        if (h[1] < 0 || h[2] < 0) throw std::runtime_error("negative atom or exception count: " + path);
        s.n = h[1]; s.nexc = h[2];
        const uint32_t un = (uint32_t)s.n;

        double hd[5];
        rdBytes(hd, 40);
        s.box[0] = hd[0]; s.box[1] = hd[1]; s.box[2] = hd[2]; s.cutoff = hd[3]; s.tol = hd[4];

        vecD(s.pos, 3 * (size_t)s.n); vecD(s.q, (size_t)s.n); vecD(s.sig, (size_t)s.n); vecD(s.eps, (size_t)s.n);
        vecI(s.ei, (size_t)s.nexc); vecI(s.ej, (size_t)s.nexc);
        {
            const int* eip = s.ei.data();
            const int* ejp = s.ej.data();
            for (int k = 0; k < s.nexc; ++k) {
                if ((uint32_t)eip[k] >= un || (uint32_t)ejp[k] >= un)
                    throw std::runtime_error("atom index out of range: " + path);
            }
        }
        vecD(s.eqq, (size_t)s.nexc); vecD(s.esig, (size_t)s.nexc); vecD(s.eeps, (size_t)s.nexc);
        vecD(s.ref_force, 3 * (size_t)s.n); rdBytes(&s.ref_energy, 8);
        s.mass.resize((size_t)s.n);
        if (rem > 0) {
            rdBytes(s.mass.data(), (size_t)s.n * sizeof(double));
            s.full = true;

            // Bonds: m x (int32 i, j; double r0, k) = 24 B
            int32_t m = rdCount();
            if (rem / 24 >= (size_t)m) {
                s.bi.resize((size_t)m); s.bj.resize((size_t)m); s.br0.resize((size_t)m); s.bk.resize((size_t)m);
                int* bi = s.bi.data(); int* bj = s.bj.data();
                double* br0 = s.br0.data(); double* bk = s.bk.data();
                for (int32_t k = 0; k < m; ++k, cur += 24) {
                    int32_t ij[2]; double v[2];
                    std::memcpy(ij, cur, 8); std::memcpy(v, cur + 8, 16);
                    if ((uint32_t)ij[0] >= un || (uint32_t)ij[1] >= un)
                        throw std::runtime_error("atom index out of range: " + path);
                    bi[k] = ij[0]; bj[k] = ij[1]; br0[k] = v[0]; bk[k] = v[1];
                }
                rem -= (size_t)m * 24;
            } else {
                for (int32_t k = 0; k < m; ++k) {
                    int32_t ij[2]; double v[2];
                    rdBytes(ij, 8); rdBytes(v, 16);
                    if ((uint32_t)ij[0] >= un || (uint32_t)ij[1] >= un)
                        throw std::runtime_error("atom index out of range: " + path);
                }
            }

            // Angles: m x (int32 i, j, k; double t0, kk) = 28 B
            m = rdCount();
            if (rem / 28 >= (size_t)m) {
                s.ai.resize((size_t)m); s.aj.resize((size_t)m); s.ak.resize((size_t)m);
                s.at0.resize((size_t)m); s.akk.resize((size_t)m);
                int* ai = s.ai.data(); int* aj = s.aj.data(); int* ak = s.ak.data();
                double* at0 = s.at0.data(); double* akk = s.akk.data();
                for (int32_t k = 0; k < m; ++k, cur += 28) {
                    int32_t ij[3]; double v[2];
                    std::memcpy(ij, cur, 12); std::memcpy(v, cur + 12, 16);
                    if ((uint32_t)ij[0] >= un || (uint32_t)ij[1] >= un || (uint32_t)ij[2] >= un)
                        throw std::runtime_error("atom index out of range: " + path);
                    ai[k] = ij[0]; aj[k] = ij[1]; ak[k] = ij[2]; at0[k] = v[0]; akk[k] = v[1];
                }
                rem -= (size_t)m * 28;
            } else {
                for (int32_t k = 0; k < m; ++k) {
                    int32_t ij[3]; double v[2];
                    rdBytes(ij, 12); rdBytes(v, 16);
                    if ((uint32_t)ij[0] >= un || (uint32_t)ij[1] >= un || (uint32_t)ij[2] >= un)
                        throw std::runtime_error("atom index out of range: " + path);
                }
            }

            // Torsions: m x (int32 i, j, k, l, n; double phase, kk) = 36 B
            m = rdCount();
            if (rem / 36 >= (size_t)m) {
                s.ti.resize((size_t)m); s.tj.resize((size_t)m); s.tk.resize((size_t)m);
                s.tl.resize((size_t)m); s.tn.resize((size_t)m);
                s.tph.resize((size_t)m); s.tkk.resize((size_t)m);
                int* ti = s.ti.data(); int* tj = s.tj.data(); int* tk = s.tk.data();
                int* tl = s.tl.data(); int* tn = s.tn.data();
                double* tph = s.tph.data(); double* tkk = s.tkk.data();
                for (int32_t k = 0; k < m; ++k, cur += 36) {
                    int32_t ij[5]; double v[2];
                    std::memcpy(ij, cur, 20); std::memcpy(v, cur + 20, 16);
                    if ((uint32_t)ij[0] >= un || (uint32_t)ij[1] >= un || (uint32_t)ij[2] >= un || (uint32_t)ij[3] >= un)
                        throw std::runtime_error("atom index out of range: " + path);
                    ti[k] = ij[0]; tj[k] = ij[1]; tk[k] = ij[2]; tl[k] = ij[3]; tn[k] = ij[4];
                    tph[k] = v[0]; tkk[k] = v[1];
                }
                rem -= (size_t)m * 36;
            } else {
                for (int32_t k = 0; k < m; ++k) {
                    int32_t ij[5]; double v[2];
                    rdBytes(ij, 20); rdBytes(v, 16);
                    if ((uint32_t)ij[0] >= un || (uint32_t)ij[1] >= un || (uint32_t)ij[2] >= un || (uint32_t)ij[3] >= un)
                        throw std::runtime_error("atom index out of range: " + path);
                }
            }

            // Constraints: m x (int32 i, j; double d) = 16 B
            m = rdCount();
            if (rem / 16 >= (size_t)m) {
                s.ci.resize((size_t)m); s.cj.resize((size_t)m); s.cd.resize((size_t)m);
                int* ci = s.ci.data(); int* cj = s.cj.data(); double* cd = s.cd.data();
                for (int32_t k = 0; k < m; ++k, cur += 16) {
                    int32_t ij[2]; double v;
                    std::memcpy(ij, cur, 8); std::memcpy(&v, cur + 8, 8);
                    if ((uint32_t)ij[0] >= un || (uint32_t)ij[1] >= un)
                        throw std::runtime_error("atom index out of range: " + path);
                    ci[k] = ij[0]; cj[k] = ij[1]; cd[k] = v;
                }
                rem -= (size_t)m * 16;
            } else {
                for (int32_t k = 0; k < m; ++k) {
                    int32_t ij[2]; double v;
                    rdBytes(ij, 8); rdBytes(&v, 8);
                    if ((uint32_t)ij[0] >= un || (uint32_t)ij[1] >= un)
                        throw std::runtime_error("atom index out of range: " + path);
                }
            }

            vecD(s.all_force, 3 * (size_t)s.n); rdBytes(&s.all_energy, 8);
            if (rem > 0) rdBytes(&s.disp, 8);
        }
        return s;
    }
};

}  // namespace omm
