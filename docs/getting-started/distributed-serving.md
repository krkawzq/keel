# Run a Master and a Managed Node

This walkthrough runs two separate Keel processes on the same Linux host to
demonstrate node registration, role assignment, admin inspection, and the
embedded monitoring dashboard. Both processes bind to loopback and the node
hosts one hybrid replica, so no cross-host KV transport is required.

## 1. Start the master and node

From the repository root, start the master using the bundled
[master.toml](master.toml):

```sh
./target/debug/keel-deepseek-v41-serve master --config docs/getting-started/master.toml
```

The master launches the router, a preprocessing worker, an embedded HTTP
gateway (`127.0.0.1:8080`), an admin HTTP API (`127.0.0.1:19080`), and a
read-only monitoring dashboard (`127.0.0.1:19081`).

Verify the admin endpoint, then start the managed node in a second terminal
with [node.toml](node.toml):

```sh
curl -fsS http://127.0.0.1:19080/health
./target/debug/keel-deepseek-v41-serve node --config docs/getting-started/node.toml
```

## 2. Verify membership and readiness

In a third terminal, inspect the registered node and wait until the gateway
route becomes ready:

```sh
./target/debug/keel-deepseek-v41-serve admin node node-a
export KEEL_URL=http://127.0.0.1:8080
curl --retry 7 --retry-delay 1 --retry-connrefused -fsS "$KEEL_URL/ready"
```

Confirm that `node-a` reports `lifecycle: Active`, one healthy hybrid replica,
and membership in the `default` tier. Node registration completes before its
replica finishes booting, so `/ready` on the gateway may take a moment after
the admin health check succeeds.

## 3. Send traffic and inspect cluster snapshots

Send a [chat request](quickstart.md#2-send-a-chat-request) against `$KEEL_URL`,
then query the admin snapshots:

```sh
./target/debug/keel-deepseek-v41-serve admin status
./target/debug/keel-deepseek-v41-serve admin delivery
./target/debug/keel-deepseek-v41-serve admin chunk-cache
```

Verify that the completed request and stream appear in the status and delivery
snapshots, or open the embedded dashboard at `http://127.0.0.1:19081/` to
inspect the same cluster state interactively.

Stop the node first and then the master with `Ctrl+C` once traffic drains.

## Next steps

For multi-host GPU deployments—including reachable control/data addresses,
RDMA transport, disaggregated P/D pools, and DeepSeek-V4.1 with Engram—see
[Deployment](../operations/deployment.md) and
[engines/vllm/README.md](../../engines/vllm/README.md).
