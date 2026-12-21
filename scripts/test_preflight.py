import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import preflight


class Preflight(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.master = Path(root.name) / "master"
        self.master.write_text("[cluster]\n")
        self.node = self.master.with_name("node")
        self.node.write_text("[node]\n")
        self.secret = "PRIVATE" * 6

    def check(self, status, *args, env=None):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
            with patch.dict(os.environ, env or {}, clear=True):
                result = preflight.main(["--master", str(self.master), *args])
        self.assertNotIn(self.secret, capture.getvalue())
        self.assertEqual(result, status, capture.getvalue())
        return capture.getvalue()

    def test_instances_and_templates(self):
        self.master.write_text("""
[roles.prefill]
host_local_bytes="278GiB"
host_pool_bytes="556G"
host_local_frontier_bytes="22 g"
host_pool_frontier_bytes="44GB"
[[roles.groups]]
members=[{node="west"}]
[roles.groups.template]
host_local_bytes=1024
[[roles.groups]]
members=[{node="west"}]
[roles.groups.template]
host_local_frontier_bytes="1KiB"
""")
        result = self.check(0, "--node", f"west={self.node}", "--node", f"east={self.node}",
                            "--max-template-bytes", "900GiB")
        self.assertIn(str(900 << 30), result)
        self.assertIn("verify_supervisor_on_clean_exit", result)
        self.assertIn("review_frontier_share", result)
        self.assertIn("duplicate_identity", self.check(
            1, "--node", f"west={self.node}", "--worker", f"west={self.node}"))
        self.assertIn("template_budget_exceeded", self.check(1, "--max-template-bytes", "899GiB"))
        self.node.write_text('[node]\nname="east"')
        self.assertIn("identity_mismatch", self.check(1, "--node", f"west={self.node}"))
        self.master.write_text("[roles.decode]\nhost_local_slots=1\nhost_local_bytes=10")
        self.assertIn("bytes_and_slots_on_same_tier", self.check(1))

    def test_template_rewrite_and_external_membership(self):
        self.master.write_text("""
[management.membership]
allow_dynamic_join=false
[roles.nodes.west]
[[roles.groups]]
members=[{node="east"}]
[roles.groups.template]
role="decode"
""")
        self.node.write_text('[node]\nname="template"')
        args = ["--template-names", "--node", f"west={self.node}"]
        result = self.check(0, *args, "--node", f"east={self.node}")
        self.assertIn("verify_rendered_identity", result)
        self.assertIn("unknown_node_identity", self.check(1, *args, "--node", f"typo={self.node}"))
        self.master.write_text("[cluster]")
        self.check(0, *args)
        self.check(1, *args, "--require-named")
        self.check(1, *args, "--node", f"west={self.node}")

    def test_remote_workers(self):
        self.check(1, "--require-pool")
        self.master.write_text("""
[cluster]
require_compiled_constraints=true
[gateway]
with_preprocess=false
[roles.nodes.west]
with_preprocess=true
""")
        self.check(1, "--require-pool")
        self.check(1, "--require-pool", "--node", f"west={self.node}")
        self.node.write_text(f'[constraint_pool]\ncommand=["/not-installed/{self.secret}"]')
        self.check(0, "--require-pool", "--worker", f"west={self.node}")
        self.check(1, "--worker", f"west={self.node}", "--check-local-commands")
        self.node.write_text('[constraint_pool]\ncommand=["/bin/true"]\nqueue_depth=65')
        self.check(1, "--worker", f"west={self.node}")

    def test_gateway_and_malformed_inputs(self):
        self.master.write_text('[constraint_pool]\ncommand=["/bin/true"]')
        self.check(0, "--require-pool", "--check-local-commands")
        self.check(1, "--gateway", str(self.node))
        for malformed in (self.secret, "[roles]\ndecode=1", "[constraint_pool]\nworkers=true",
                          '[roles.hybrid]\nhost_local_bytes="16777216TiB"'):
            self.master.write_text(malformed)
            self.check(1)

    def test_pacing_boundaries(self):
        self.check(1, "--require-pacing")
        env = {"KEEL_OUTPUT_PACING_KEY_FILE": str(self.node)}
        for data in (b"x" * 31 + b"\r\n", b"x" * 4097, b" " * 50, b"\xff" * 32,
                     self.secret.encode() + b"\0"):
            self.node.write_bytes(data)
            self.check(1, "--require-pacing", env=env)
        for data in (b"x" * 32 + b"\n", b"x" * 4096, self.secret.encode()):
            self.node.write_bytes(data)
            self.check(0, "--require-pacing", env=env)

    def test_embedded_ptx_across_chunk_boundary(self):
        args = ("--cuda-bin", str(self.node))
        self.node.chmod(0o700)
        self.node.write_bytes(b"\x7fELF" + b"0" * ((1 << 20) - 5) + b".entry keel_copy_pages(")
        self.check(1, *args)
        with self.node.open("ab") as out:
            out.write(b".entry keel_scatter( .entry keel_gather(")
        self.check(0, *args)
        self.check(1, *args, env={"KEEL_CUDA_NO_KERNELS": "0"})


if __name__ == "__main__":
    unittest.main()
