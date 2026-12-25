[**@lancedb/lancedb**](../README.md) • **Docs**

***

[@lancedb/lancedb](../globals.md) / CompactionOptions

# Interface: CompactionOptions

Per-invocation compaction settings. Row and byte counts must be safe integers.
The TypeScript SDK does not expose Lance's `defer_index_remap` option.

## Properties

### batchSize?

```ts
optional batchSize: number;
```

Positive scanner batch size in rows.

***

### ioBufferSize?

```ts
optional ioBufferSize: number;
```

Scanner I/O read-ahead budget in bytes; zero disables byte-based I/O backpressure.

***

### materializeDeletions?

```ts
optional materializeDeletions: boolean;
```

Rewrite fragments that contain deleted rows. Local tables only.
Lance enables this by default.

***

### materializeDeletionsThreshold?

```ts
optional materializeDeletionsThreshold: number;
```

Fraction of deleted rows that makes a fragment eligible for rewrite.
Local tables only. Lance's default is `0.1`. Set `0` to rewrite every
fragment that still contains a deleted row.

***

### maxSourceRows?

```ts
optional maxSourceRows: number;
```

Positive live-source-row budget across whole tasks; an oversized first task can produce no work.

***

### targetRowsPerFragment?

```ts
optional targetRowsPerFragment: number;
```

Positive target rows per output fragment; also affects candidate selection.
