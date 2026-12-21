# Configure service tiers

Start with the [managed example](../getting-started/distributed-serving.md).
If all requests should receive the same service, keep the default tier and
omit the QoS groups.

## Separate interactive and batch requests

The following **replacement** for the gateway and role sections of the
example uses two hybrid replicas on the same node. Retain the original
`[cluster]` and `[model]` sections and the node's hybrid role hint.

```toml
[gateway]
bind = "127.0.0.1:8080"
default_tier = "interactive"

[roles.hybrid]
replicas_per_node = 2
replica_tiers = ["interactive", "batch"]
max_seqs = 16

[router.qos]
max_active_prefills = 12
max_admitted_kv_pages = 4096
trace_every = 100

[[router.qos.groups]]
tier = "interactive"
priority = 10
running = { reserve_requests = 2, reserve_pages = 128, lend_idle_max_pages = 8 }
prefill.share = 3
decode.preempt_batch = 8
queue = { reserve_requests = 16, reserve_bytes = 1048576 }

[[router.qos.groups]]
tier = "batch"
prefill.share = 1
decode.preempt_batch = 16
```

The interactive group receives a larger share of contested prefill work.
Reserving request slots and bytes leaves room for interactive arrivals even
if the batch queue grows. Each replica also reserves two active prompt slots and
128 prompt pages. While interactive demand is absent, batch prompts up to
eight pages can borrow that capacity. [Planning samples](../reference/metrics.md#prefill-planning)
record every hundredth proposal in each tier. These values demonstrate the controls. Calibrate
the concurrency ceilings on the intended hardware.

## Verify the policy

After starting the processes, inspect `admin status`. Confirm that each tier
has a healthy decoder and its own `group_load` entry. Repeat the
[chat request](../getting-started/quickstart.md#2-send-a-chat-request) on port
8080 with `-H 'x-keel-tier: batch'`. Compare the completion counters with a
request that omits the header.

To route through separate prefill and decode groups, set up both templates
and check the [transfer path](deployment.md). To restrict who may use a tier,
enforce authorization before forwarding its header to the gateway.

See [quality of service](../concepts/quality-of-service.md) for borrowing,
overload, and waiting rules and [configuration fields](../reference/configuration.md)
for defaults.
