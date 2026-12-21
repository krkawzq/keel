//! Componentized external request protocol layer and pooled multi-node preprocessing
//! framework (`docs/components/gateway.md`).
//!
//! `keel-gateway` owns the HTTP/SSE server, non-generation endpoints (`/health`, `/v1/models`,
//! `/v1/messages/count_tokens`), pooled preprocessing, and ingress demultiplexing, while
//! delegating generation response and surface error encoding to `keel-response`.

pub mod admin;
pub mod admin_cli;
pub mod admission;
pub mod chunk;
pub mod delivery;
pub mod endpoints;
pub mod generation;
pub mod handler;
pub mod http;
pub mod ingress;
pub mod lifecycle;
pub mod preprocess;
pub mod readiness;
pub use readiness::{ClusterProbeHandle, RouteProbe};

pub use admin::{AdminHttpClient, AdminHttpConfig, AdminHttpServer};
pub use admission::AdmissionConfig;
pub use delivery::{DeliveryMetrics, DeliverySnapshot};
pub use endpoints::{
    encode_count_tokens, encode_health, encode_models, error_response, link_error_to_api,
};
pub use generation::{GenerationPipeline, GenerationRoute};
pub use http::{
    BoxFuture, GatewayHandler, GatewayResponse, HttpApiRequest, HttpConfig, HttpServer,
    SseExtension, SseFields, SseMetadata,
};
pub use ingress::{
    GatewayHandoff, ResponseMuxSource, ResponseStreamMux, ResponseWaiter, RouterBridge,
};
pub use keel_protocol::{ApiError, ErrorKind};
pub use keel_response::{
    PromptUsage, ResponseEncoder, ResponseFrame, ResponseHeadMeta, ResponseTarget,
    encode_error_json, encode_error_sse,
};
pub use lifecycle::{CancelGuard, CancelSink, CancelStage, ReqIdGenerator};
pub use preprocess::{
    DECODE_MEDIA, DecodeMediaReply, DecodeMediaReq, LocalPreprocessLocator, LocalPreprocessPolicy,
    MediaStash, PreprocessClient, PreprocessError, PreprocessHandler, PreprocessInput,
    PreprocessLocator, PreprocessOutcome, PreprocessWorker, PreprocessWorkerSource, RUN_PREPROCESS,
    WorkerTarget, is_retryable_preprocess_link_error,
};
