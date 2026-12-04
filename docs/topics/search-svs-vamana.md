---
title: "Valkey Search - SVS_VAMANA Vector Index"
description: Valkey Search Module SVS_VAMANA Vector Index Compression, Tuning and Behavior
---

# SVS_VAMANA vector index

`SVS_VAMANA` is a graph index from Intel's [Scalable Vector Search](https://github.com/intel/ScalableVectorSearch) (SVS) library, built on the Vamana graph. Like `HNSW` it gives approximate answers; it can also store the vectors compressed. It is available on x86_64 and aarch64 Linux builds; on other platforms `FT.CREATE` with `SVS_VAMANA` returns an error.

Its parameters and their ranges are listed under [`FT.CREATE`](../commands/ft.create.md). This page describes what the choices imply.

## Compression

`COMPRESSION` controls how SVS stores the vectors. The default is `NONE`, which stores them in the declared `TYPE`. `FP16` stores `FLOAT32` vectors as 16-bit floats, halving their memory; scores then differ slightly from the exact ones, on the order of 1e-3 for normalized vectors. `SQ8` stores each element as an 8-bit integer, using one scale and offset for the whole index, set from the smallest and largest element of the vectors the index is built from (see `TRAINING_THRESHOLD`). Each element is then off by at most half a step, where a step is that range divided by 255, so SQ8's own scores differ slightly from the exact ones. Once an index has converted to `SQ8`, a KNN search therefore asks SVS for `search.svs-sq8-rerank-candidates` candidates (default 20), or `K` if larger, and re-ranks them with exact distances from the stored vectors. The scores and order it returns are exact, and a given recall needs a much smaller search window. The search window is raised to at least the number of candidates, so an `EF_RUNTIME` below it has no effect. 0 turns the re-rank off. Range queries aren't re-ranked: their radius applies to SVS's own scores.

Element storage for each `TYPE` and `COMPRESSION`:

| `TYPE`    | `COMPRESSION NONE` | `COMPRESSION FP16` | `COMPRESSION SQ8` |
| :-------- | :----------------- | :----------------- | :---------------- |
| `FLOAT32` | 4 bytes            | 2 bytes            | 1 byte            |
| `FLOAT16` | 2 bytes            | 2 bytes            | 1 byte            |

## LVQ and LeanVec

The LVQ and LeanVec compressions are Intel's: they are only available in a build made with `./build.sh --svs-prebuilt`, on an Intel CPU (see the `svs_lvq_leanvec_supported` INFO field); elsewhere `FT.CREATE` returns an error. `LVQ4` and `LVQ8` store each element in 4 or 8 bits, scaled per vector. `LVQ4X4` and `LVQ4X8` add a 4- or 8-bit residual per element, which SVS uses to re-rank the candidates a search finds. `LEANVEC<P>X<S>` stores a vector reduced to `REDUCE` dimensions at P bits per element, which the graph is searched with, and the full vector at S bits per element, which re-ranks the candidates. Scores from these compressions are approximate; the `SQ8` re-rank doesn't apply to them.

`REDUCE` is the number of dimensions LeanVec reduces each vector to. It must be less than `DIM`; the default, also selected by 0, is `DIM` / 2, so LeanVec requires `DIM` of at least 2. `FT.INFO` reports the value in effect as `leanvec_dims`.

LeanVec learns its dimension reduction out-of-distribution: of the vectors it trains on (see `TRAINING_THRESHOLD`), the last `TRAINING_QUERY_COUNT`, in insertion order, serve as queries, and the rest as the data the reduction is fitted to. `TRAINING_QUERY_COUNT 0` learns it from all of them with PCA instead. The default is 5000. The count is capped so that the data keeps at least half of the training vectors and at least `DIM` of them; a value given above that is lowered, with a warning in the log, and at 0 LeanVec uses PCA. `FT.INFO` reports the count in effect as `training_query_count`.

These compressions store the same for either `TYPE`, plus a few bytes per vector of scaling constants:

| `COMPRESSION` | Bits per vector             |
| :------------ | :-------------------------- |
| `LVQ4`        | 4 × `DIM`                   |
| `LVQ8`        | 8 × `DIM`                   |
| `LVQ4X4`      | 8 × `DIM`                   |
| `LVQ4X8`      | 12 × `DIM`                  |
| `LEANVEC4X4`  | 4 × `REDUCE` + 4 × `DIM`    |
| `LEANVEC4X8`  | 4 × `REDUCE` + 8 × `DIM`    |
| `LEANVEC8X8`  | 8 × `REDUCE` + 8 × `DIM`    |

Measured memory per vector, with 1,000,000 768-dimensional vectors at the defaults: SVS's own allocations (`memory_bytes` in `FT.INFO`), and in parentheses the index's whole increase of `used_memory`. The vectors are `TYPE FLOAT32` (the `FP16` column is the compression) except in the `HNSW` (`FLOAT16`) column. The hash keys hold the vectors themselves on top of this: 3072 bytes each as `FLOAT32`, 1536 as `FLOAT16`. `HNSW` indexes those vectors in place, while SVS keeps its own copy, uncompressed with `NONE`.

| `NONE` | `FP16` | `SQ8` | `LVQ4X8` | `LEANVEC4X8` | `HNSW` (`FLOAT32`) | `HNSW` (`FLOAT16`) |
| :----- | :----- | :---- | :------- | :----------- | :----------------- | :----------------- |
| 3787 (4024) | 2252 (2490) | 1398 (1705) | 1790 (2100) | 1605 (2014) | – (684) | – (868) |

LeanVec searches the reduced vectors and re-ranks the window at full dimension, so it needs a larger window than uncompressed storage for the same recall. On 1,000,000 768-dimensional Cohere embeddings, recall@10 of 0.98 took windows of about 70 to 325 with LEANVEC4X8 trained with PCA, depending on how many vectors were added after the conversion, against 45 to 55 for `FLOAT32`; out-of-distribution training needs smaller ones. Raise `SEARCH_WINDOW_SIZE`, or `EF_RUNTIME` per query, accordingly.

## Training and conversion

`TRAINING_THRESHOLD` applies only to `COMPRESSION SQ8` and the LVQ and LeanVec compressions, and is rejected with `NONE` and `FP16`. It is the number of vectors the index holds uncompressed before it converts to its compression, which calibrates from all of them: `SQ8` sets its range, and LeanVec also learns its dimension reduction (see `TRAINING_QUERY_COUNT`). The default is 1024, or 10000 for LeanVec; for LeanVec the minimum and the default are raised to `DIM` when it is larger, since a reduction learned from fewer vectors than dimensions loses recall. LeanVec learns from the first `TRAINING_THRESHOLD` vectors even when it converts later, for example after a retry or a rebuild.

The conversion keeps the graph and pauses writes and searches on the index while it runs: about 0.4 seconds for 1000000 vectors of 128 dimensions with `SQ8` on one thread. It compresses the vectors on up to `search.svs-maintenance-threads` threads, one per 8192 vectors, so on a larger host the pause is shorter; LeanVec's training before it stays on one thread. Vectors added after the conversion are compressed with what it learned, so the first vectors should be representative of the data; with `SQ8`, elements outside the range are clamped to it.

If the conversion fails, the index stays uncompressed and tries again after 2, 4, 8, ... more writes, at most `TRAINING_THRESHOLD`. Running out of memory during a conversion aborts the server, so a conversion whose estimated memory (from the vector count, dimensions and compression) exceeds what the host, or the server's cgroup, reports available is skipped and retried the same way. The estimate reduces that risk but doesn't remove it. `svs_conversion_failures_count` counts each failed or skipped attempt.

Measured with 768-dimensional vectors on an Intel Xeon Max 9468 with the conversion on one thread, each converting at the number of vectors shown:

| `COMPRESSION` | 10,000 | 100,000 | 1,000,000 |
| :------------ | :----- | :------ | :-------- |
| `SQ8` | 0.1 s | 1.3 s | 20 s |
| `LVQ4X8` | 0.3 s | 2.7 s | 32 s |
| `LEANVEC4X8`, out-of-distribution (default) | 10 s | 12 s | 47 s |
| `LEANVEC4X8`, PCA (`TRAINING_QUERY_COUNT 0`) | 0.9 s | 6 s | 40 s |

LeanVec's out-of-distribution training adds about 9 seconds at the default settings, most of the pause there. Its peak memory during a conversion is up to about 1.5 times the converted index's for `SQ8` and LVQ, and for LeanVec also the training vectors read back as `FLOAT32`, about 1 GB of working space, and memory that grows with `DIM`: two `DIM` × `REDUCE` `FLOAT32` projection matrices, and for PCA its `DIM` × `DIM` working space.

## Tuning

- **`GRAPH_MAX_DEGREE`:** the maximum number of outgoing edges for each node. Higher values improve recall at the cost of memory and indexing time. Each node reserves 4 bytes per possible edge whether or not it is used, so the degree costs memory for every vector. Recall usually stops improving well below the maximum of 1024.
- **`CONSTRUCTION_WINDOW_SIZE`:** the number of candidates examined when inserting a vector. Higher values improve recall at the cost of indexing time, not memory. It must be at least `GRAPH_MAX_DEGREE`.
- **`SEARCH_WINDOW_SIZE`:** the number of candidates examined during a query. Higher values improve recall at the cost of query time. A query can override it with `EF_RUNTIME`, within the same range, and examines at least `K` candidates, so a larger `K` widens the window.
- **`ALPHA`:** the pruning parameter that decides which edges are kept when the graph is built. Moving it away from 1.0 keeps more long-range edges, which can improve recall at the cost of indexing time. With `L2`, values above 2.0 behave like 2.0, which is the maximum.
- **`INITIAL_CAP`:** the expected number of vectors; the default is 10240. It sizes the blocks SVS allocates its data and graph in: the next power of two at or above `INITIAL_CAP` × `DIM` × the stored element size (4 bytes for the LVQ and LeanVec compressions), from 64 KiB up to 16 MiB, so a small index doesn't reserve a large block. The index grows past this size as needed.

## Behavior

- **Version:** `SVS_VAMANA` requires 1.3.0 or later. A module older than that refuses to load an RDB file with an `SVS_VAMANA` index.
- **Memory:** SVS allocations count toward `used_memory`, `maxmemory` and INFO SEARCH `used_memory_bytes`. On Valkey 9.2 or later they are reported as `used_memory_module_external` in `INFO debug`, and allocations of 2 MiB or more use transparent huge pages under `search.vector-chunk-huge-pages`, as the other vector indexes do. On earlier Valkey versions they are still counted, but huge pages aren't used.
- **Building:** the index is built when the first vector is added, so an empty `SVS_VAMANA` field allocates no SVS memory. With `COMPRESSION SQ8`, LVQ or LeanVec it starts uncompressed and converts once it holds `TRAINING_THRESHOLD` vectors. An index can't change to another compression once it has one: drop it and create it again. When deletes empty an index, its SVS memory is released, and the next add builds it again, so a compressed index fills uncompressed and converts again at `TRAINING_THRESHOLD`. An index saved before its conversion loads uncompressed, and converts once the keys have loaded if it holds `TRAINING_THRESHOLD` vectors by then, or on a later add.
- **Filtered queries:** SVS applies a filter to batches of candidates after each graph traversal, rather than at every node it visits. A query with a filter can therefore return fewer than `K` results when few vectors match. For very selective filters the query planner evaluates the filter first and computes exact distances instead (see `HYBRID_POLICY` in [Search - query language](../topics/search-query.md)).
- **Vectors:** a vector with a NaN or infinite component isn't indexed (one that replaces an indexed vector removes the key from the index), and a query vector with one is rejected when the query searches the graph. A query the planner answers exactly from a filter (filter-first, as `INKEYS` is by default) doesn't check it. With `COSINE`, a zero vector is indexed and scores 1.0 against any query; with `SQ8` and the re-rank off, or with LVQ or LeanVec, it is stored quantized, so a graph search scores it close to 1.0 rather than exactly.
- **Timeouts:** a running SVS search can't be interrupted, so a slow query keeps a search thread busy past `TIMEOUT` until SVS returns. The timeout itself is reported as for other indexes.
- **Persistence:** the index is saved in the RDB file. If the file was written by a different version of the SVS library, or by a build that couldn't create the index's storage, the index is rebuilt from the keyspace when it loads, with a `warning` log line. The load fails if the saved index's dimension count, `GRAPH_MAX_DEGREE`, `CONSTRUCTION_WINDOW_SIZE`, `ALPHA`, `COMPRESSION`, `REDUCE` or `TYPE` differs from its definition; only the dimension count is checked for an index without storage. An index whose compression this build or CPU can't create (an LVQ or LeanVec index loaded without `--svs-prebuilt` or off an Intel CPU, or a compression this build doesn't know) still loads: it tracks its keys and runs searches the query planner answers exactly from a filter, fails the others with the reason, which `FT.INFO` also reports as `unavailable`, and is counted in `svs_unavailable_indexes`. Its saves keep its definition but not its vectors, so a build that can create it rebuilds it from the keyspace.
- **Logging:** SVS's own messages go to the Valkey log as `SVS[<field>] <message>`, where `<field>` is the hash field or JSON path, not the `AS` alias: SVS trace and debug messages at `debug`, info at `verbose`, and warnings and errors at `warning`, so at the default `notice` level only SVS warnings appear. Each load from RDB also logs `SVS index loaded: attribute=<field>, num_elements=<n>, compression=<kind>, load_ms=<t>` at `notice`. Each background compaction logs `SVS index compacted: attribute=<field>, deleted=<n>, compact_ms=<t>, compact_threads=<n>, repairs=<n>` at `verbose`, where `repairs` counts the deleted vectors whose graph neighborhoods were repaired in the background since the last one.
