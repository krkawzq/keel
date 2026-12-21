# Image processing

Image requests pass through two CPU stages. Before admission, the preprocessing
worker needs dimensions and a token count to render the prompt. After placement,
the prefill node requests pixels for the images it needs. This keeps full
decoded rasters out of the router queue.

## Input sources

For Chat Completions, send an `image_url` content part with a base64 data URL.
Messages image blocks and Responses input images go through the same
[normalization step](request-normalization.md). A generic file part does not
enter the image pipeline.

The default service has no remote fetcher. Remote URLs and file
IDs that require retrieval fail with `remote_image`. Embedders can supply a
[`Fetcher`](../../crates/keel-media/src/fetch.rs) through the preprocessing
configuration. The optional `keel-media/http-fetch` feature supplies an
[HTTP client](../../crates/keel-media/src/http_fetch.rs) for URLs. Enabling
the feature alone leaves the default service behavior unchanged.

With remote fetching configured, the worker deduplicates sources and bounds
concurrency to eight by default. Loopback and private destinations are
disabled by default. The HTTP client checks resolved addresses and redirects,
allows up to four redirects and rejects HTTPS downgrades. File IDs require an
application provider.

### Unavailable image URLs

Set `media_url_text_fallback = true` under `[gateway]` or pass
`--media-url-text-fallback` to `all-in-one` to keep a request usable when
an HTTP(S) image is unavailable. The default is `false`. This setting
does not enable network access or change fetch permissions.

When the worker has no fetcher or image planner, it converts each HTTP(S)
image part to text. With a fetcher and planner, it converts only URLs that
were blocked, failed, missed the deadline or returned unrecognizable image
headers. Images retrieved successfully before the deadline keep their
positions. The replacement is an ordinary text part in the same position,
including for token counting. For example, the model receives
`[Image unavailable. URL provided.](https://example.org/photo.jpg)`.
The full URL, including any query string, becomes prompt text and may
appear in model output.

Inline data, file IDs and non-HTTP schemes keep their usual validation.
Image occurrence limits still count converted parts. Cancellation, pixel
limits, context limits and errors during deferred pixel decoding still
fail the request.

## Planning

The [media pass](../../crates/keel-media/src/request.rs) visits image parts in
conversation order. It resolves bytes, identifies the format from the content,
reads dimensions in display orientation and asks the model for a plan.
It replaces the image reference with an item index. The first 16 bytes of
BLAKE3 over compressed bytes followed by the detail label (`low`, `high`
or `auto`) identify the image. Identical occurrences can share one item while
retaining distinct positions in the prompt.

The model adapter plans image placement. The low-detail path applies a
thumbnail bound before sizing the target. The planner uses the checkpoint's
aspect ratio, minimum area, patch size, downsampling ratio and token budget
to select a transform and grid. A grid with `r` rows and `c` columns occupies
`r × (c + 1) + 2` positions, including row separators and boundary tokens.

[Tokenization](tokenization.md) expands the placeholder to the planned length.
For generation, the worker stashes compressed bytes and plan metadata. The
router receives references and token spans, and the image digest participates
in KV page keys. Token counting stops before stashing.

Serving workers remove blobs on completion or cancellation. The orphan
sweep runs every five seconds and expires blobs at 300 seconds from
insertion. Keep the cumulative queue and retry wait plus the time needed
to fetch pixels below this lifetime. The stash byte limit still applies.

## Deferred decoding

When pixels are required, the node reserves space for the batch and requests
`DECODE_MEDIA` from the owning worker. The worker retrieves the blob for the
request, checks the planned dimensions, applies orientation and the planned
resize or padding, and returns RGB8 pixels. The node checks the result against
the expected identity, grid and byte count. An expired blob or invalid plan
fails the operation. Cached image embeddings can avoid repeated decoding.

Each node limits outstanding decode calls to eight per request and 64 in
total. It also limits expected replies to 64 MiB of RGB8 across requests.
A single larger raster can run alone if it fits the node raster budget.
Replies release window space independently of the retained pixel budget.
Successful image and prepared-job replies use the [normal Link queue](../components/link.md#ordering-and-backpressure).

| Limit | Default | Failure |
| --- | --- | --- |
| Image occurrences before deduplication | 1,024 | `too_many_images` |
| Compressed bytes per image | 32 MiB | `image_too_large` |
| Pixels per source image | 178,956,970 | `image_pixels_exceeded` |
| Total fetched bytes retained per request | 128 MiB | Unavailable images yield `remote_image` |
| [Worker decoding budget](../../crates/keel-preprocess/src/image.rs) | 4 GiB per process | HTTP 413 for an oversized reservation or 503 when busy |
| [Node raster budget](../../crates/keel-node/src/master.rs) | 1 GiB per process | Same reservation policy |

The worker estimates temporary memory for each decode. The node accounts for
the combined target RGB8 buffers. The two budgets remain independent in a
single process. Neither covers all decoder internals or transport buffers.
The gateway's [body limit](../components/gateway.md#http-admission) applies
to the complete JSON upload, including base64 overhead.

Supported formats are JPEG, PNG, GIF, WebP and BMP. Invalid base64 or corrupt
image data can yield `invalid_image_data`. Errors can include the normalized
message and part position. See the [media tests](../../crates/keel-media/tests/media.rs).

## Continuing an image request on another replica

The checkpoint keeps all media positions and content digests in the
prompt identity. Only an image with a span ending beyond the committed
KV cursor needs an embedding attachment. Repeated occurrences share one
attachment. A cut inside an image keeps the entire matrix because the
remaining chunk uses offsets relative to its original first row.
A Decode request past the final image needs no image tensors.

Each rank checks the ordered digest and row-count table against the
checkpoint and validates the tensor shape, format and content before
installation. An existing embedding for the same digest must match.
The source keeps the rows pinned while frozen. On the target, the media
port checks the embedding budget before import and publishes the rows only
after engine confirmation. A failed import leaves other requests' rows
intact. Thaw and activation return liveness tracking to normal scheduler
views. Cancellation and reset release the temporary pins.

Custom media ports must support cut pinning, import staging and commit to
move requests that still need image rows. Unsupported layouts, insufficient
capacity and oversized checkpoint data cannot activate incomplete inputs.
