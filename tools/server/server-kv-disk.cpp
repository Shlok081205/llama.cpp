#include "server-kv-disk.h"
#include "server-common.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;

static constexpr uint32_t KV_DISK_MAGIC   = 0x3156'4b4d; // "MKV1"
static constexpr uint32_t KV_DISK_VERSION = 1;
static constexpr const char * KV_DISK_EXT = ".mkv";

int64_t server_kv_now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

namespace {

struct writer {
    std::ofstream & ofs;
    size_t n = 0;

    void raw(const void * src, size_t size) {
        ofs.write((const char *) src, size);
        n += size;
    }
    template <typename T> void val(const T & v) { raw(&v, sizeof(v)); }
    template <typename Buf> void buf(const Buf & b) {
        val<uint64_t>(b.size());
        if (!b.empty()) {
            raw(b.data(), b.size());
        }
    }
};

struct reader {
    std::ifstream & ifs;
    size_t avail;
    size_t n = 0;

    bool raw(void * dst, size_t size) {
        if (size > avail - n || !ifs.read((char *) dst, size)) {
            return false;
        }
        n += size;
        return true;
    }
    template <typename T> bool val(T & v) { return raw(&v, sizeof(v)); }
    template <typename Buf> bool buf(Buf & b) {
        uint64_t len = 0;
        if (!val(len) || len > avail - n) {
            return false;
        }
        b.resize(len);
        return len == 0 || raw(b.data(), len);
    }
};

// header: magic, version, fingerprint, t_last, ns, has_mtmd, tokens
bool read_header(reader & r, uint64_t fingerprint, server_kv_disk::entry & e) {
    uint32_t magic = 0, version = 0;
    uint64_t fp = 0;
    if (!r.val(magic) || !r.val(version) || !r.val(fp) || magic != KV_DISK_MAGIC || version != KV_DISK_VERSION || fp != fingerprint) {
        return false;
    }
    uint8_t mtmd = 0;
    if (!r.val(e.t_last) || !r.buf(e.ns) || !r.val(mtmd)) {
        return false;
    }
    e.has_mtmd = mtmd != 0;
    uint64_t n_tokens = 0;
    if (!r.val(n_tokens) || n_tokens > (r.avail - r.n) / sizeof(llama_token)) {
        return false;
    }
    e.tokens.resize(n_tokens);
    return n_tokens == 0 || r.raw(e.tokens.data(), n_tokens * sizeof(llama_token));
}

// the token ids, media positions as LLAMA_TOKEN_NULL (get_tokens() is only allowed for text-only contexts)
llama_tokens token_ids(const server_tokens & t) {
    llama_tokens res(t.size());
    for (size_t i = 0; i < t.size(); i++) {
        res[i] = t[i];
    }
    return res;
}

size_t common_prefix(const llama_tokens & a, const llama_tokens & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i] && a[i] != LLAMA_TOKEN_NULL) {
        i++;
    }
    return i;
}

} // namespace

// true for a cache file of ours: starts with the MKV1 magic (".mkv" is also a video extension)
static bool is_kv_disk_file(const fs::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    uint32_t magic = 0;
    return ifs.read((char *) &magic, sizeof(magic)) && magic == KV_DISK_MAGIC;
}

// a temp file not touched for 10 minutes: its write was cut off (a live write keeps it fresh)
static bool is_stale_tmp(const fs::path & p) {
    if (p.extension() != ".tmp" || p.stem().extension() != KV_DISK_EXT) {
        return false;
    }
    std::error_code ec;
    const auto t = fs::last_write_time(p, ec);
    const auto now = fs::file_time_type::clock::now();
    return !ec && t < now && now - t > std::chrono::minutes(10);
}

void server_kv_disk::prune(const std::string & root) {
    // filesystem errors here (a peer deleting files, permissions) must not stop the server from starting
    try {
        // cache files of the older flat layout (directly in --cache-disk) can never be read again
        size_t n_old = 0;
        std::error_code ec;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::path p = it->path();
            std::error_code ec_f;
            if (!fs::is_regular_file(p, ec_f)) {
                continue;
            }
            if ((p.extension() == KV_DISK_EXT && is_kv_disk_file(p)) || is_stale_tmp(p)) {
                n_old += fs::remove(p, ec_f) ? 1 : 0;
            }
        }
        if (n_old > 0) {
            SRV_INF("deleted %zu cache files of the older flat layout in '%s'\n", n_old, root.c_str());
        }

        // subdirectories of other models: deleted when nothing in them changed for a day (a swapped model's cache)
        const std::string own = fs::path(dir).filename().string();
        const auto now = fs::file_time_type::clock::now();
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::path p = it->path();
            const std::string name = p.filename().string();
            std::error_code ec_dir, ec_sub;
            if (!fs::is_directory(p, ec_dir) || name == own || name.size() != 16 || name.find_first_not_of("0123456789abcdef") != std::string::npos) {
                continue;
            }
            // the directory time changes when a file is added or removed, so a server that just started is never old
            auto newest = fs::last_write_time(p, ec_dir);
            for (fs::directory_iterator f(p, ec_sub), fend; !ec_sub && f != fend; f.increment(ec_sub)) {
                std::error_code ec_f;
                const auto t = fs::last_write_time(f->path(), ec_f);
                if (!ec_f) {
                    newest = std::max(newest, t);
                }
            }
            if (!ec_dir && !ec_sub && newest < now && now - newest > std::chrono::hours(24)) {
                const auto n = fs::remove_all(p, ec_sub);
                SRV_INF("deleted the cache of another model or KV layout unused for a day: '%s' (%ju files)\n", p.string().c_str(), (uintmax_t) n);
            }
        }
    } catch (const std::exception & e) {
        SRV_WRN("cleanup of '%s' stopped: %s\n", root.c_str(), e.what());
    }
}

server_kv_disk::server_kv_disk(const std::string & dir, size_t limit_size, size_t limit_ns, int64_t ttl_ms, uint64_t fingerprint)
    : dir((fs::path(dir) / string_format("%016" PRIx64, fingerprint)).string()), limit_size(limit_size), limit_ns(limit_ns),
      ttl_ms(ttl_ms), fingerprint(fingerprint) {
    // one subdirectory per model and KV layout: servers of different models sharing --cache-disk no longer delete
    // each other's files at startup; the random instance id keeps file names unique if two servers share a layout
    instance = std::random_device{}() & 0xffffffu;
    prune(dir);
    std::error_code ec;
    fs::create_directories(this->dir, ec);
    if (ec) {
        SRV_WRN("cannot create the disk cache directory '%s': %s\n", this->dir.c_str(), ec.message().c_str());
    }
    scan();
    expire(server_kv_now_ms());
    SRV_INF("disk cache '%s': %zu entries, %.1f MiB (limit %.1f MiB)\n",
            this->dir.c_str(), entries.size(), total / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_kv_disk::scan() {
    std::error_code ec;
    std::vector<entry> found;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path p = it->path();
        std::error_code ec_f;
        if (!fs::is_regular_file(p, ec_f)) {
            continue;
        }
        if (is_stale_tmp(p)) {
            // a write cut off by a crash or kill: never renamed, never counted, so it would stay forever
            fs::remove(p, ec_f);
            continue;
        }
        if (p.extension() != KV_DISK_EXT) {
            continue;
        }
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        const size_t size = ifs ? (size_t) ifs.tellg() : 0;
        ifs.seekg(0);
        entry e;
        reader r{ifs, size};
        if (!ifs || !read_header(r, fingerprint, e)) {
            // another model or KV layout, or a partial write
            ifs.close();
            fs::remove(p, ec_f);
            continue;
        }
        e.path = p.string();
        e.size = size;
        found.push_back(std::move(e));
    }
    std::sort(found.begin(), found.end(), [](const entry & a, const entry & b) { return a.t_last < b.t_last; });
    for (auto & e : found) {
        total += e.size;
        entries.push_back(std::move(e));
    }
    n_files = entries.size();
}

bool server_kv_disk::save(const server_prompt_cache_state & state, int64_t t_last) {
    const llama_tokens tokens = token_ids(state.prompt.tokens);
    if (tokens.empty() || std::find(tokens.begin(), tokens.end(), LLAMA_TOKEN_NULL) != tokens.end()) {
        return false; // media chunks are not stored on disk
    }
    if ((limit_size > 0 && state.size() > limit_size) || (limit_ns > 0 && state.size() > limit_ns)) {
        return false; // would be deleted again right after the write
    }

    const std::string name = string_format("%013" PRId64 "-%06x-%06" PRIu64 "%s", t_last, instance, n_files++, KV_DISK_EXT);
    const fs::path path = fs::path(dir) / name;
    const fs::path tmp  = fs::path(dir) / (name + ".tmp");

    size_t n_written = 0;
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            SRV_WRN("cannot write '%s'\n", tmp.string().c_str());
            return false;
        }
        writer w{ofs};
        w.val(KV_DISK_MAGIC);
        w.val(KV_DISK_VERSION);
        w.val(fingerprint);
        w.val(t_last);
        w.buf(state.prompt.ns);
        w.val<uint8_t>(state.prompt.tokens.has_mtmd ? 1 : 0);
        w.val<uint64_t>(tokens.size());
        w.raw(tokens.data(), tokens.size() * sizeof(llama_token));
        w.buf(state.data.main);
        w.buf(state.data.drft);
        w.val<uint32_t>(state.prompt.checkpoints.size());
        for (const auto & ckpt : state.prompt.checkpoints) {
            w.val(ckpt->n_tokens);
            w.val(ckpt->pos_min);
            w.val(ckpt->pos_max);
            w.buf(ckpt->data_tgt);
            w.buf(ckpt->data_dft);
            w.buf(ckpt->data_spec);
        }
        ofs.flush();
        if (!ofs) {
            SRV_WRN("write to '%s' failed (disk full?)\n", tmp.string().c_str());
            ofs.close();
            std::error_code ec;
            fs::remove(tmp, ec);
            return false;
        }
        n_written = w.n;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }

    entry e;
    e.ns       = state.prompt.ns;
    e.tokens   = tokens;
    e.has_mtmd = state.prompt.tokens.has_mtmd;
    e.path     = path.string();
    e.size     = n_written;
    e.t_last   = t_last;
    total += e.size;
    entries.push_back(std::move(e));
    n_saved++;

    SRV_DBG("saved %zu tokens (%.3f MiB) of namespace '%s' to disk\n", tokens.size(), n_written / (1024.0 * 1024.0), state.prompt.ns.c_str());

    enforce_limits(state.prompt.ns);
    return true;
}

void server_kv_disk::enforce_limits(const std::string & ns) {
    if (limit_ns > 0) {
        size_t ns_total = 0;
        for (const auto & e : entries) {
            if (e.ns == ns) {
                ns_total += e.size;
            }
        }
        for (auto it = entries.begin(); it != entries.end() && ns_total > limit_ns;) {
            if (it->ns == ns) {
                ns_total -= it->size;
                n_evicted++;
                auto next = std::next(it);
                erase(it);
                it = next;
            } else {
                ++it;
            }
        }
    }
    while (limit_size > 0 && total > limit_size && !entries.empty()) {
        n_evicted++;
        erase(entries.begin());
    }
}

std::list<server_kv_disk::entry>::iterator server_kv_disk::find(const std::string & ns, const server_tokens & tokens, float f_keep_best, float f_sim_best, int & lcp_out) {
    const llama_tokens tok = token_ids(tokens);
    auto best = entries.end();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->ns != ns || it->tokens.empty() || tok.empty()) {
            continue;
        }
        const int lcp = (int) common_prefix(it->tokens, tok);
        const float f_keep = float(lcp) / it->tokens.size();
        const float f_sim  = float(lcp) / tok.size();
        // same rule as the RAM cache: do not trade a large cached prompt for a small prefix
        if (f_keep < 0.25f) {
            continue;
        }
        if (f_keep_best < f_keep && f_sim_best < f_sim) {
            f_keep_best = f_keep;
            f_sim_best  = f_sim;
            lcp_out     = lcp;
            best        = it;
        }
    }
    return best;
}

bool server_kv_disk::read(const entry & e, server_prompt_cache_state & out) const {
    // a large entry is read whole into RAM: when RAM is short the allocation fails, and that must be a cache miss
    // (the prompt is recomputed), not an uncaught exception that ends the server
    try {
        return read_impl(e, out);
    } catch (const std::bad_alloc &) {
        SRV_WRN("not enough RAM to read '%s' (%.1f MiB), recomputing instead\n", e.path.c_str(), e.size / (1024.0 * 1024.0));
    } catch (const std::length_error &) {
        SRV_WRN("'%s' has an invalid length, recomputing instead\n", e.path.c_str());
    }
    out.data.main.clear();
    out.data.drft.clear();
    out.prompt.checkpoints.clear();
    return false;
}

bool server_kv_disk::read_impl(const entry & e, server_prompt_cache_state & out) const {
    std::ifstream ifs(e.path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const size_t size = (size_t) ifs.tellg();
    ifs.seekg(0);
    reader r{ifs, size};
    entry h;
    if (!read_header(r, fingerprint, h)) {
        return false;
    }
    if (!r.buf(out.data.main) || !r.buf(out.data.drft)) {
        return false;
    }
    uint32_t n_ckpt = 0;
    if (!r.val(n_ckpt)) {
        return false;
    }
    out.prompt.checkpoints.clear();
    for (uint32_t i = 0; i < n_ckpt; i++) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        if (!r.val(ckpt->n_tokens) || !r.val(ckpt->pos_min) || !r.val(ckpt->pos_max) ||
            !r.buf(ckpt->data_tgt) || !r.buf(ckpt->data_dft) || !r.buf(ckpt->data_spec)) {
            return false;
        }
        out.prompt.checkpoints.push_back(std::move(ckpt));
    }
    out.prompt.tokens = server_tokens(h.tokens, h.has_mtmd);
    out.prompt.ns     = h.ns;
    return true;
}

void server_kv_disk::erase(std::list<entry>::iterator it) {
    std::error_code ec;
    fs::remove(it->path, ec);
    total -= std::min(total, it->size);
    entries.erase(it);
}

void server_kv_disk::expire(int64_t now_ms) {
    if (ttl_ms <= 0) {
        return;
    }
    for (auto it = entries.begin(); it != entries.end();) {
        if (now_ms - it->t_last > ttl_ms) {
            auto next = std::next(it);
            erase(it);
            n_expired++;
            it = next;
        } else {
            ++it;
        }
    }
}
