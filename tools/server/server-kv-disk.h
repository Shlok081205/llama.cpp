#pragma once

#include "server-task.h"

#include <cstdint>
#include <list>
#include <string>

// wall clock in ms, used for cache ages so that they survive a restart
int64_t server_kv_now_ms();

// disk tier of the prompt cache: entries evicted from the RAM cache are written to one file each and read back
// on a match. Every entry belongs to a namespace (request field cache_ns, e.g. one per user) and is only ever
// returned to requests of the same namespace.
struct server_kv_disk {
    struct entry {
        std::string  ns;
        llama_tokens tokens;
        bool         has_mtmd = false;
        std::string  path;
        size_t       size   = 0;
        int64_t      t_last = 0; // server_kv_now_ms() of the last use
    };

    // fingerprint: identifies the model and KV layout, files written for another one are deleted
    server_kv_disk(const std::string & dir, size_t limit_size, size_t limit_ns, int64_t ttl_ms, uint64_t fingerprint);

    // writes the state as a new entry, returns false if it was not stored (media chunks, write error, too large)
    bool save(const server_prompt_cache_state & state, int64_t t_last);

    // the entry of `ns` that best extends `tokens`, or entries.end() if none beats (f_keep_best, f_sim_best)
    std::list<entry>::iterator find(const std::string & ns, const server_tokens & tokens, float f_keep_best, float f_sim_best, int & lcp_out);

    // reads an entry into `out` (prompt + data), returns false on a read error
    bool read(const entry & e, server_prompt_cache_state & out) const;

    void erase(std::list<entry>::iterator it);

    // deletes entries unused for longer than the ttl
    void expire(int64_t now_ms);

    size_t size() const { return total; }

    std::list<entry> entries; // oldest first

    uint64_t n_saved   = 0;
    uint64_t n_loaded  = 0;
    uint64_t n_expired = 0;
    uint64_t n_evicted = 0; // deleted to stay under the size limits

private:
    std::string dir;
    size_t   limit_size  = 0;
    size_t   limit_ns    = 0;
    int64_t  ttl_ms      = 0;
    uint64_t fingerprint = 0;
    uint64_t n_files     = 0;
    size_t   total       = 0;

    uint32_t instance    = 0; // random, part of every file name

    void scan();
    void prune(const std::string & root);
    void enforce_limits(const std::string & ns);
    bool read_impl(const entry & e, server_prompt_cache_state & out) const;
};
