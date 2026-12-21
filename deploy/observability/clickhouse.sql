CREATE TABLE IF NOT EXISTS `default`.`keel_events`
(
    timestamp_us UInt64 CODEC(Delta, ZSTD(1)),
    instance String,
    source LowCardinality(String),
    sequence UInt64,
    component LowCardinality(String),
    event LowCardinality(String),
    level LowCardinality(String),
    request_id String,
    req_id String,
    model LowCardinality(String),
    tier LowCardinality(String),
    stage LowCardinality(String),
    outcome LowCardinality(String),
    error_code LowCardinality(String),
    total_us Nullable(UInt64),
    ttft_us Nullable(UInt64),
    delivery_tps Nullable(Float64),
    prompt_tokens Nullable(UInt64),
    generated_tokens Nullable(UInt64),
    terminal UInt8,
    incident UInt8,
    expires_at DateTime('UTC'),
    payload String CODEC(ZSTD(3)),
    INDEX requests_by_id request_id TYPE bloom_filter(0.001) GRANULARITY 1
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMMDD(toDateTime(intDiv(timestamp_us,1000000), 'UTC'))
ORDER BY (timestamp_us, sequence, instance, source, request_id, event)
TTL expires_at DELETE
