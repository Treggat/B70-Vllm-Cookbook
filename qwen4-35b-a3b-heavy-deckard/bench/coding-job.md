# Coding job (one real agent task)

The same text for every run. `<RUN>` is a tag so runs do not share files. To run it with a Turbo Brilliance mode,
put the tag (for example `{REASON:coder}`) in front of the text. Score it from the files, by running pytest
yourself, not from the chat's own claim.

## Job text

Do this yourself, without spawning agents or teammates. Work only inside codejob-<RUN>/ (create it).

1. Write `ttl_cache.py`: a class `TTLCache(max_size, ttl_seconds, clock=time.monotonic)` with `get(key, default=None)`,
   `set(key, value)`, `delete(key)`, `__len__` and `stats()` returning a dict with hits, misses and evictions.
   Entries expire `ttl_seconds` after they were last set. When the cache is full, setting a new key evicts the
   least recently used entry (a `get` hit counts as use). Expired entries never count toward `len()`.
   Standard library only.
2. Write `test_ttl_cache.py` with exactly 12 pytest tests that cover: basic set/get, default on miss, overwrite,
   delete, expiry using an injected fake clock (no sleeping), LRU eviction order, a `get` refreshing recency,
   `len()` ignoring expired entries, and the three stats counters.
3. Run `python -m pytest -q` in that folder and fix the code until all 12 pass.
4. Write `README.md` (under 40 lines) describing the class and how to run the tests.
5. Finish with a short report: the files you wrote with their line counts, and the exact last line of pytest's output.
