# SPDX-License-Identifier: Apache-2.0
"""Compile the native DSML envelope, raw strings and free parameters."""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from typing import Any

import numpy as np

from vllm.keel.runtime.compile_budget import CompileLimit, check_budget, stage
from vllm.keel.runtime.schema_nodes import (
    SingleParameter,
    _build_bitmap_ext,
    _finalize_bitmap_guard,
    _Node,
    _ObjSpec,
    _pack_guarded_words,
    _step_bitmap_action,
)
from vllm.keel.runtime.schema_plan import _Compiler, _Fields

from .constraint_plan import (
    Plan,
    Vocab,
    _LexicalExtension,
    encode_bitmap_effect,
    link_native,
    linker_library,
)
from .schema_response import scalar_layout

# A byte-invalid sentinel preserves the distinction between a native marker
# and its spelling across every possible split of ordinary BPE pieces.
MARK_TEXT = "｜DSML｜"
MARK = b"\xff"
OPEN = b"<" + MARK + b' invoke name="'
PARAM = b"<" + MARK + b' parameter name="'
END_PARAM = b"</" + MARK + b" parameter>"
END_INVOKE = b"</" + MARK + b" invoke>\n"
END_GROUP = b"</" + MARK + b" calls>"
RAW = b'" string="true">'
JSON = b'" string="false">'
NAME_BAD = b'"<>\r\n\0'


def utf8(byte: int) -> tuple[int, int, int] | None:
    """Return remaining byte count and interval for the first continuation."""
    if 194 <= byte <= 223:
        return 1, 128, 191
    if 224 <= byte <= 239:
        return 2, 160 if byte == 224 else 128, 159 if byte == 237 else 191
    if 240 <= byte <= 244:
        return 3, 144 if byte == 240 else 128, 143 if byte == 244 else 191
    return None


@lru_cache(maxsize=2)
def _pieces(vocab: Vocab):
    """Share token classes and UTF-8 prefix checks between tool sets."""
    groups = defaultdict(list)
    singles = {}
    full = np.zeros(((vocab.vocab_size + 31) // 32) * 32, dtype=np.uint8)
    names = full.copy()
    # Partial UTF-8, cross-boundary BPE pieces and the native token need
    # explicit transitions. All other raw text has the same destination.
    raw_edges = []
    name_edges = []
    for token, piece in enumerate(vocab.decoded_tokens):
        if token == vocab.eos_id or token in vocab.default_banned_ids or not piece:
            continue
        if token == vocab.dsml_id:
            piece = MARK
        elif MARK in piece:
            continue
        groups[piece[0]].append((token, piece))
        if len(piece) == 1:
            singles[piece[0]] = token
        try:
            piece.decode("utf8")
        except UnicodeDecodeError:
            raw_edges.append((token, piece))
            name_edges.append((token, piece))
            continue
        if piece.endswith((b"<", b"</")):
            raw_edges.append((token, piece))
        else:
            full[token] = 1
        if any(c in piece for c in NAME_BAD):
            name_edges.append((token, piece))
        else:
            names[token] = 1
    return groups, singles, full, names, raw_edges, name_edges


def _text(node, repeat, excluded):
    """Build strict UTF-8 continuation nodes for a text loop."""
    cache = {}

    def rest(n, low, high):
        if not n:
            return repeat
        key = n, low, high
        if key not in cache:
            cont = cache[key] = _Node()
            cont.edges = dict.fromkeys(range(low, high + 1), rest(n - 1, 128, 191))
        return cache[key]

    for x in range(128):
        if x not in excluded:
            node.edges[x] = repeat
    for x in range(194, 245):
        node.edges[x] = rest(*utf8(x))


@lru_cache(maxsize=4)
def _template(vocab: Vocab, parallel: bool):
    """Factor at the native ID boundary, where no BPE piece spans both parts."""
    start = _Node()
    end = _Node()
    invoke = start.add(b" calls>\n")
    dispatch = invoke.add(OPEN[:2])
    after = _Node()
    after.add(END_GROUP, end)
    if parallel:
        after.edges[ord("<")].edges[255] = invoke.edges[ord("<")].edges[255]

    free = _Node()
    custom = _Node()

    # Retry a failed delimiter in the raw entry state. A mismatched '<'
    # may immediately start a different delimiter.
    partial = {}

    def raw_body():
        root = _Node()
        _text(root, root, b"")
        root.edges[255] = root
        current = root
        for i, byte in enumerate(END_PARAM):
            child = _Node(root)
            current.edges[byte] = child
            current = child
            partial[current] = END_PARAM[i + 1 :]
        current.fallback = None
        del partial[current]
        return root, current

    raw, newline = raw_body()
    empty = _Node()
    name = _Node()
    _text(name, name, NAME_BAD)
    empty.edges.update(name.edges)
    name.add(RAW, raw)
    embedded = name.add(JSON)
    resume = _Node()
    resume.add(END_PARAM[2:], newline)

    # The raw terminator has a distinct return address for custom calls.
    # Non-strict calls may have another parameter, custom calls may not.
    free.add(END_INVOKE, after)
    free.add(PARAM, empty)
    newline.add(b"\n", free)
    custom_end = _Node()
    custom_end.add(END_INVOKE, after)
    custom_raw, current = raw_body()
    current.add(b"\n", custom_end)
    custom.add(PARAM + b"input" + RAW, custom_raw)

    join = {}
    for kind, body in ((False, free), (True, custom)):
        node = join[kind] = _Node()
        node.edges.update(body.edges)
        node.edges[10] = body

    from .json_plan import compile_json_value

    json = compile_json_value(vocab)
    groups, singles, full, name_bits, raw_edges, name_edges = _pieces(vocab)
    queue = []
    states = {dispatch: -2}

    def intern(node):
        if node not in states:
            states[node] = len(queue)
            queue.append(node)
        return states[node]

    intern(start)
    intern(invoke)
    intern(resume)
    for node in join.values():
        intern(node)

    def step(node, piece):
        for i, x in enumerate(piece):
            if node is embedded:
                s, stack = json.initial, 0
                for c in piece[i:]:
                    tid = singles.get(c)
                    if tid is None:
                        return -1, 0
                    s, stack = json.step(s, stack, tid)
                    if s < 0:
                        return -1, 0
                pushed = (stack.bit_length() + 1) // 2
                if pushed > 8:
                    raise ValueError("JSON token pushes more than eight frames")
                return -(s + 3), (stack << 16) | (pushed << 8)
            nxt = node.edges.get(x)
            if nxt is None and node.fallback:
                nxt = node.fallback.edges.get(x)
            if nxt is None:
                return -1, 0
            node = nxt
        if node is embedded:
            return -(json.initial + 3), 0
        return intern(node), 0

    offsets = [0]
    ids = []
    tokens = []
    targets = []
    defaults = []
    effects = []
    masks = {}
    for node in queue:
        check_budget()
        broad = node.fallback or node
        default = -1
        if broad is raw or broad is custom_raw:
            bits = full.copy()
            default = intern(broad)
            candidates = raw_edges
            suffix = partial.get(node)
            if suffix:
                candidates = raw_edges + [
                    (tid, p)
                    for tid, p in groups[suffix[0]]
                    if suffix.startswith(p) or p.startswith(suffix)
                ]
        elif node is name or node is empty:
            bits = name_bits.copy()
            default = intern(name)
            candidates = name_edges
        else:
            bits = np.zeros_like(full)
            candidates = (
                pair for first in node.edges for pair in groups.get(first, ())
            )
        row = {}
        for token, piece in candidates:
            target, effect = step(node, piece)
            bits[token] = target != -1
            if target != default:
                row[token] = target, effect
        if default >= 0:
            for t in np.flatnonzero(bits[: vocab.vocab_size] == 0):
                row[int(t)] = -1, 0
        if node is end:
            bits[vocab.eos_id] = 1
        for t in sorted(row):
            tokens.append(t)
            targets.append(row[t][0])
            effects.append(row[t][1])
        defaults.append(default)
        offsets.append(len(tokens))
        key = np.packbits(bits, bitorder="little").tobytes()
        ids.append(masks.setdefault(key, len(masks)))
    arrays = tuple(
        np.asarray(a, np.int32) for a in (ids, offsets, tokens, targets, defaults)
    )
    mask_data = np.frombuffer(b"".join(masks), np.int32).reshape(len(masks), -1)
    ids, offsets, tokens, targets, defaults = arrays
    n = len(ids)
    targets[targets < -2] = n - targets[targets < -2] - 3
    targets[targets == -2] = n + len(json.mask_ids)
    mask_data = np.concatenate((mask_data, json.masks))
    ids = np.concatenate((ids, json.mask_ids + len(masks)))

    # State one is the unique empty-stack return from ws json ws '</'.
    # Reuse the outgoing row of the native DSML resume state.
    def remap(a):
        return np.where(a < 0, -1, np.where(a == 1, states[resume], n + a))

    table = Plan(
        mask_data,
        ids,
        np.concatenate((offsets, json.offsets[1:] + len(tokens))),
        np.concatenate((tokens, json.tokens)),
        np.concatenate(
            (np.where(targets == n + 1, states[resume], targets), remap(json.targets))
        ),
        np.concatenate((defaults, remap(json.defaults))),
        np.concatenate((np.asarray(effects, np.uint32).view(np.int32), json.effects)),
        np.concatenate((np.zeros(n, np.int32), json.contexts)),
    )

    return table, states[invoke], states, join, custom_raw, custom_end, after, raw, free


def _value_key(param):
    return param.raw, param.strings, param.constants, param.numeric, param.json_key


def _bind_value(param: SingleParameter, raw, end, builder=None, offset=0):
    field = _Node()
    if param.raw:
        field.add(RAW[1:], raw)
    else:
        for value in param.strings:
            field.add(RAW[1:] + value + END_PARAM + b"\n", end)
    if param.constants or param.numeric or param.json_rule is not None:
        ws = b" \t\r\n"
        root = field.add(JSON[1:])
        root.edges.update(dict.fromkeys(ws, root))
        # Whitespace commits the scalar even when a longer numeric
        # constant would have the current literal as a prefix.
        trailing = _Node()
        trailing.edges.update(dict.fromkeys(ws, trailing))
        trailing.add(END_PARAM + b"\n", end)
        if param.json_rule is not None:
            builder.bind(root, param.json_rule, trailing, offset)
        else:
            param.bind_scalars(root, trailing)
    return field


def tool_layout(
    fields, scalar, *, json_support: bool = False
) -> tuple[SingleParameter, ...] | None:
    """Select the bounded parameter subset without changing parameter order."""
    if fields.extra or fields.possible.bit_count() > 64:
        return None
    result = []
    for i, name in enumerate(fields.names):
        bit = 1 << i
        if fields.possible & bit:
            name_b = name.encode()
            req = bool(fields.required & bit)
            child = fields.children[i]
            param = scalar(child, name_b, req)
            if param is None:
                if not json_support:
                    return None
                from .schema_response import _rule_structural_key, _SubRule

                str_entries = [(k, d) for k, d in child.entries if k == "string"]
                json_entries = [(k, d) for k, d in child.entries if k != "string"]
                if not json_entries or any(k == "quoted" for k, _ in json_entries):
                    return None
                if str_entries:
                    sp = scalar(_SubRule(str_entries), name_b, req)
                    if sp is None:
                        return None
                    raw_s, strings_s = sp.raw, sp.strings
                else:
                    if 12 * len(name_b) > 8192:
                        return None
                    raw_s, strings_s = False, ()
                sub_json = _SubRule(json_entries)
                jkey = _rule_structural_key(sub_json)
                if jkey is None:
                    return None
                param = SingleParameter(
                    name_b,
                    req,
                    raw_s,
                    strings_s,
                    (),
                    (),
                    json_rule=sub_json,
                    json_key=jkey,
                )
            result.append(param)
    return tuple(result)


def _layout_cost(layout):
    # Linear in the field count because multi-field tools use a shared
    # parameter trie with a per-request 64-bit seen-field bitmap.
    return sum(
        64
        + len(p.name)
        + len(p.numeric)
        + 32 * p.raw
        + (256 if p.json_rule is not None else 0)
        + sum(len(s) + 16 for s in p.strings + p.constants)
        for p in layout
    )


def _bind_small(layout, end, after, raw, values):
    first = end
    if layout:
        (param,) = layout
        first = _Node()
        if not param.required:
            first.add(END_INVOKE, after)
        # The quote commits the name. All single-argument tools then
        # return to the same invocation close, regardless of requiredness.
        key = _value_key(param)
        if key not in values:
            values[key] = _bind_value(param, raw, end)
        first.add(PARAM + param.name + b'"', values[key])
    start = _Node()
    start.copy_edges_from(first)
    start.edges[10] = first
    return start


def _bind_bitmap(
    layout,
    after,
    raw_for,
    obj_id: int,
    raw_specs: dict,
    json_builder=None,
):
    k = len(layout)
    slice_mask = (1 << k) - 1
    req_mask = sum(1 << i for i, p in enumerate(layout) if p.required)
    spec = _ObjSpec(obj_id, 0, k, slice_mask, req_mask)

    body = _Node()
    body_lt = _Node()
    body.edges[ord("<")] = body_lt
    body_lt_slash = _Node(close_req=spec)
    body_lt.edges[ord("/")] = body_lt_slash
    close_after_mark = _Node()
    body_lt_slash.edges[255] = close_after_mark
    body_lt_slash.set_action(255, ("close", spec))
    close_after_mark.add(END_INVOKE[3:], after)

    param_after_mark = _Node(key_wait=(spec, slice_mask))
    body_lt.edges[255] = param_after_mark
    key_start = param_after_mark.add(PARAM[2:])
    key_start.key_wait = (spec, slice_mask)
    # Propagate key_wait on all intermediate nodes of PARAM[2:] so partial tokens
    # inside `<DSML> parameter name="` also require an unseen parameter.
    cur = param_after_mark
    for byte in PARAM[2:]:
        cur = cur.edges[byte]
        cur.key_wait = (spec, slice_mask)

    raw_target = raw_for(body) if any(p.raw for p in layout) else None
    if raw_target is not None:
        raw_specs[body] = (spec, body_lt, body_lt_slash)

    reachable: dict[_Node, int] = {}
    values = {}
    for idx, param in enumerate(layout):
        bit = 1 << idx
        node = key_start
        for byte in param.name:
            if byte not in node.edges:
                node.edges[byte] = _Node()
            node = node.edges[byte]
            reachable[node] = reachable.get(node, 0) | bit
        if ord('"') in node.edges:
            raise ValueError("duplicate or ambiguous parameter name")
        key = _value_key(param)
        if key not in values:
            values[key] = _bind_value(param, raw_target, body, json_builder, k)
        node.edges[ord('"')] = values[key]
        node.set_action(ord('"'), ("key_end", spec, bit))

    for trie_node, mask in reachable.items():
        trie_node.key_wait = (spec, mask)
        if mask.bit_count() == 1:
            trie_node.known_zero = mask

    start = _Node(known_zero=slice_mask)
    start.copy_edges_from(body)
    start.edges[10] = body
    return start, spec


def _tool_fields(tool):
    schema = tool["schema"]
    if tool["custom"]:
        schema = {
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
            "additionalProperties": False,
        }
    rule = _Compiler({} if schema is None else schema).build()
    for kind, data in rule.entries:
        if kind != "object":
            continue
        for name in data.names:
            if not name or any(ch in name for ch in '"<>\r\n\0'):
                raise ValueError("field name cannot be represented in DSML")
        if schema is None:
            # An unconstrained function can also carry quoted strings
            # through its JSON-encoded parameter flag.
            data.extra.entries.append(("quoted", None))
        yield data


MAX_TOOLS = 1024


def compile_graph(vocab, payload, *, plan_only):
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        raise ValueError("no tools")
    for key in ("prefilled", "parallel"):
        if type(payload.get(key)) is not bool:
            raise ValueError("missing tool policy")
    if len(tools) > MAX_TOOLS:
        raise CompileLimit("tool count exceeds budget")
    seen = set()
    for tool in tools:
        name = tool.get("name")
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in seen
            or any(c in name for c in "<>\0\r\n")
            or name.count("::") > 1
            or any(
                a == '"' and b.isspace() and b not in "\x1c\x1d\x1e\x1f"
                for a, b in zip(name, name[1:])
            )
            or type(tool.get("custom")) is not bool
            or "schema" not in tool
        ):
            raise ValueError("invalid tool declaration")
        seen.add(name)
    specialized = {}
    checked = {}
    definitions = {}
    finite = True
    for tool in tools:
        check_budget()
        if tool["schema"] is None:
            continue
        # Share validated rules within this declaration only. References
        # resolve against the entire schema, including its local definitions.
        key = tool["custom"], json.dumps(
            tool["schema"], sort_keys=True, ensure_ascii=False
        )
        if key not in definitions:
            options = list(_tool_fields(tool))
            if not options:
                raise ValueError("tool parameters must be an object")
            layout = (
                tool_layout(options[0], scalar_layout, json_support=True)
                if len(options) == 1
                else None
            )
            # In embedded JSON the native marker consumes a full Unicode
            # string. Literal and key tries require the cursor for that alias.
            if layout and MARK_TEXT in key[1] and any(
                p.json_rule is not None for p in layout
            ):
                layout = None
            definitions[key] = options, layout
        options, layout = definitions[key]
        checked[tool["name"]] = options
        if layout is not None:
            specialized[tool["name"]] = layout
        else:
            finite = False
    if finite:
        stage("link")
        plan = compile_tools(vocab, payload, specialized)
        if plan is not None:
            return plan
    if plan_only:
        return None
    stage("host")
    branches = {}
    untyped = {}
    for tool in tools:
        options = checked.get(tool["name"])
        if options is None:
            custom = tool["custom"]
            if custom not in untyped:
                untyped[custom] = tuple(_tool_fields(tool))
            options = untyped[custom]
        branches[tool["name"].encode() + b'">\n'] = tuple(options)
    names = tuple(sorted(branches))
    dispatch = _Fields(names, tuple(branches[n] for n in names), 0, None)
    opening = () if payload["prefilled"] else (b" calls>\n",)
    return (*opening, ("calls", dispatch, payload["parallel"]))


def compile_tools(
    vocab: Vocab, payload: dict, layouts: dict[str, tuple[SingleParameter, ...]]
) -> Plan | None:
    """Link names to a shared template, independent of declaration order."""
    names = tuple(
        sorted(
            (t["name"], t["custom"], layouts.get(t["name"])) for t in payload["tools"]
        )
    )
    return _link(vocab, payload, names)


def _link(vocab, payload, names):
    base, invoke, fixed, join, raw, end, after, source_raw, free = _template(
        vocab, payload["parallel"]
    )
    entry = _Node()
    bodies = {}
    single_values = {}
    clones = {}
    raw_tails = {end: raw}

    def raw_for(tail):
        if tail not in raw_tails:
            # Clone the raw byte graph for pieces that cross the opening
            # quote. The (much larger) token graph is linked by row below.
            block = {free: tail, source_raw: _Node()}
            work = [source_raw]
            for src in work:
                dest = block[src]
                clones[dest] = src, block, tail
                for byte, target in src.edges.items():
                    if target not in block:
                        block[target] = _Node()
                        work.append(target)
                    dest.edges[byte] = block[target]
                if src.fallback:
                    dest.fallback = block[source_raw]
            raw_tails[tail] = block[source_raw]
        return raw_tails[tail]

    budget = 65536
    raw_specs: dict[_Node, tuple[_ObjSpec, _Node, _Node]] = {}
    body_specs: dict[Any, _ObjSpec] = {}
    use_bitmap = False
    next_obj_id = 0
    has_json_param = any(
        layout is not None and any(p.json_rule is not None for p in layout)
        for _, _, layout in names
    )
    json_builder = None
    if has_json_param:
        from .schema_response import GraphBuilder, _Dynamic

        json_builder = GraphBuilder(
            scalar_layout, budget=65536, next_obj_id=0, allow_extra_json=False
        )
    for name, custom, layout in names:
        body = join[custom]
        spec = None
        if layout is not None:
            if layout not in bodies:
                budget -= _layout_cost(layout)
                if budget < 0:
                    return None
                needs_json = any(p.json_rule is not None for p in layout)
                if len(layout) <= 1 and not needs_json:
                    bodies[layout] = _bind_small(layout, end, after, raw, single_values)
                else:
                    use_bitmap = True
                    if json_builder is not None:
                        json_builder.next_obj_id = next_obj_id + 1
                    try:
                        bodies[layout], body_specs[layout] = _bind_bitmap(
                            layout,
                            after,
                            raw_for,
                            next_obj_id,
                            raw_specs,
                            json_builder=json_builder,
                        )
                    except Exception as exc:
                        if has_json_param and isinstance(exc, _Dynamic):
                            return None
                        raise
                    next_obj_id = (
                        json_builder.next_obj_id
                        if json_builder is not None
                        else next_obj_id + 1
                    )
            body = bodies[layout]
            spec = body_specs.get(layout)
        if spec is not None:
            pre = entry.add(OPEN[2:] + name.encode() + b'">')
            if 10 in pre.edges and pre.edges[10] is not body:
                raise ValueError("duplicate or ambiguous tool name")
            pre.edges[10] = body
            pre.set_action(10, ("enter", spec))
        else:
            entry.add(OPEN[2:] + name.encode() + b'">\n', body)
    queue = []
    states = dict(fixed)
    n = len(base.mask_ids)
    text_nodes = json_builder.text_nodes if json_builder is not None else {}
    overlay_nodes = json_builder.overlay_nodes if json_builder is not None else {}
    dead_leaves = json_builder.dead_leaves if json_builder is not None else set()
    has_json_nodes = bool(text_nodes or overlay_nodes)
    if has_json_nodes:
        from .json_plan import _lexicon
        from .schema_response import (
            _compile_overlay_row,
            _compile_text_row,
            _exclude_ids,
            _walk_trie_general,
        )

        json_exclude = _exclude_ids(vocab, False)
        json_lexer = _lexicon() if overlay_nodes else None
    else:
        json_exclude = frozenset()
        json_lexer = None

    guard_map: dict[tuple[int, int, int], int] = {}
    effect_map: dict[tuple[int, int], int] = {}

    def intern_guard(g: tuple[int, int, int]) -> int:
        if g == (0, 0, 0):
            return -1
        gid = guard_map.get(g)
        if gid is None:
            gid = len(guard_map)
            guard_map[g] = gid
        return gid

    def intern_effect(eff: tuple[int, int]) -> int:
        if eff == (0, 0):
            return 0
        eidx = effect_map.get(eff)
        if eidx is None:
            eidx = len(effect_map)
            effect_map[eff] = eidx
        return encode_bitmap_effect(eidx)

    def intern(node):
        if node not in states:
            states[node] = n + len(queue)
            queue.append(node)
        return states[node]

    def walk_plain(node, trie, row):
        edges = node.edges
        if node.fallback:
            edges = node.fallback.edges | edges
        for x, target in edges.items():
            child = trie.children.get(x)
            if child is not None:
                for token in child.token_ids:
                    row[token] = intern(target)
                if child.children:
                    walk_plain(target, child, row)

    def walk_bitmap(node, trie, row, m0, m1, newly_open, set_bits, cleared, start_kz):
        edges = node.edges
        actions = node.actions
        if node.fallback:
            edges = node.fallback.edges | edges
        for x, target in edges.items():
            child = trie.children.get(x)
            if child is None:
                continue
            act = actions.get(x) if actions is not None and x in node.edges else None
            nxt = _step_bitmap_action(
                act, m0, m1, newly_open, set_bits, cleared, start_kz
            )
            if nxt is None:
                continue
            nm0, nm1, nopen, nset, nclr = nxt
            if child.token_ids:
                g = _finalize_bitmap_guard(target, nm0, nm1, nopen, nset, start_kz)
                if g is not None:
                    gid = intern_guard(g)
                    eid = intern_effect((nclr, nset))
                    tgt = intern(target)
                    for token in child.token_ids:
                        row[token] = (tgt, gid, eid)
            if child.children:
                if overlay_nodes and target in overlay_nodes:
                    _walk_trie_general(
                        target,
                        child,
                        row_out=row,
                        exclude=json_exclude,
                        overlay_nodes=overlay_nodes,
                        dead_leaves=dead_leaves,
                        extra_hooks={},
                        extra_targets={},
                        lexer=json_lexer,
                        sentinel=0,
                        intern=intern,
                        intern_guard=intern_guard,
                        intern_effect=intern_effect,
                        m0=nm0,
                        m1=nm1,
                        newly_open=nopen,
                        set_bits=nset,
                        cleared=nclr,
                        kz=start_kz,
                    )
                else:
                    walk_bitmap(
                        target, child, row, nm0, nm1, nopen, nset, nclr, start_kz
                    )

    cloned_defaults = {}
    remaps = {}
    mask_edits = {}
    dense_masks: dict[bytes, int] = {}
    defaults = []

    def alloc_mask_id() -> int:
        return len(base.masks) + len(masks) + len(mask_edits) + len(dense_masks)

    def link_raw(src, block, tail):
        if tail not in remaps:
            lut = remaps[tail] = np.full(n + 1, -1, np.int32)
            for node, target in block.items():
                if node in fixed:
                    lut[fixed[node]] = intern(target)
            # A single piece can extend through the final newline and into
            # '<' or '</', but never across the next native marker.
            left = free.edges[ord("<")]
            next_left = tail.edges[ord("<")]
            lut[fixed[left]] = intern(next_left)
            if ord("/") in next_left.edges:
                lut[fixed[left.edges[ord("/")]]] = intern(next_left.edges[ord("/")])
        lut = remaps[tail]
        row = fixed[src]
        lo, hi = base.offsets[row : row + 2]
        src_targets = base.targets[lo:hi]
        mapped = lut[src_targets]
        indices = base.tokens[lo:hi]
        mask = int(base.mask_ids[row])
        removed = indices[(mapped < 0) & (src_targets >= 0)]
        guarded_list: list[tuple[int, int]] = []
        eg_arr = None
        spec_info = raw_specs.get(tail)
        if spec_info is not None:
            spec, _, body_lt_slash = spec_info
            if spec.required:
                slash_state = intern(body_lt_slash)
                slash_mask = mapped == slash_state
                if np.any(slash_mask):
                    gid = intern_guard((0, spec.required, 0))
                    eg_arr = np.full(len(indices), -1, dtype=np.int32)
                    eg_arr[slash_mask] = gid
                    slash_toks = indices[slash_mask]
                    guarded_list = [(int(t), gid) for t in slash_toks]
                    if len(removed):
                        removed = np.union1d(removed, slash_toks)
                    else:
                        removed = slash_toks
        if len(removed):
            edit = mask, tuple(int(t) for t in removed)
            if edit not in mask_edits:
                mask_edits[edit] = alloc_mask_id()
            mask = mask_edits[edit]
        return mask, int(lut[base.defaults[row]]), indices, mapped, eg_arr, guarded_list

    intern(entry)
    masks = {}
    ids = []
    # Keep dense lexical edits in NumPy. Materializing each token and
    # destination as a Python integer multiplies temporary storage per tail.
    chunks = [(base.tokens, base.targets)]
    eff_chunks = [base.effects]
    eg_chunks = [np.full(len(base.tokens), -1, dtype=np.int32)] if use_bitmap else []
    g_offsets = [0] * (n + 1) if use_bitmap else []
    g_words: list[int] = []
    g_bits: list[int] = []
    g_guards: list[int] = []

    tokens = []
    targets = []
    effs = []
    egs = []
    offsets = []
    packed = len(base.tokens)

    def flush_pending():
        nonlocal packed
        if tokens:
            chunks.append(
                (np.asarray(tokens, np.int32), np.asarray(targets, np.int32))
            )
            eff_chunks.append(np.asarray(effs, np.int32))
            if use_bitmap:
                eg_chunks.append(np.asarray(egs, np.int32))
            packed += len(tokens)
            tokens.clear()
            targets.clear()
            effs.clear()
            egs.clear()

    stage("trie")
    if overlay_nodes:
        # Count whole first-byte subtrees before materializing any token IDs.
        groups = _pieces(vocab)[0]
        candidates = defaultdict(int)
        for _, group, overrides in overlay_nodes.values():
            candidates[id(group)] += sum(len(groups.get(b, ())) for b in overrides)
        if sum(candidates.values()) > 16384:
            # A single open object must fit even when other objects share the request.
            check_budget(max(candidates.values()) // 2)
            return None
    if linker_library(vocab) and bodies:
        return link_native(
            vocab,
            entry,
            json_builder,
            base=base,
            fixed=fixed,
            clones=clones,
            initial=invoke if payload["prefilled"] else base.initial,
        )
    for node in queue:
        check_budget()
        if len(queue) > 32768:
            raise CompileLimit("tool state budget exceeded")
        if node in clones:
            mask, default, indices, mapped, eg_arr, guarded_list = link_raw(
                *clones[node]
            )
            ids.append(mask)
            defaults.append(default)
            if default >= 0:
                cloned_defaults[states[node]] = fixed[clones[node][0]]
            flush_pending()
            chunks.append((indices, mapped))
            eff_chunks.append(np.zeros(len(indices), np.int32))
            if use_bitmap:
                eg_chunks.append(
                    eg_arr
                    if eg_arr is not None
                    else np.full(len(indices), -1, dtype=np.int32)
                )
                if guarded_list:
                    rw, rb, rg = _pack_guarded_words(guarded_list)
                    g_words.extend(rw)
                    g_bits.extend(rb)
                    g_guards.extend(rg)
                g_offsets.append(len(g_words))
            packed += len(indices)
        elif node in text_nodes:
            source, group = text_nodes[node]
            full_row, idx_a, tgt_a, eff_a, eg_a, default, guarded_list = (
                _compile_text_row(
                    vocab,
                    source,
                    group,
                    response=False,
                    intern=intern,
                    intern_guard=intern_guard,
                    intern_effect=intern_effect,
                    overlay_nodes=overlay_nodes,
                    dead_leaves=dead_leaves,
                    lexer=json_lexer,
                )
            )
            packed_mask = np.packbits(full_row, bitorder="little").tobytes()
            mid = dense_masks.get(packed_mask)
            if mid is None:
                mid = dense_masks[packed_mask] = alloc_mask_id()
            ids.append(mid)
            defaults.append(default)
            flush_pending()
            chunks.append((idx_a, tgt_a))
            eff_chunks.append(eff_a)
            eg_chunks.append(eg_a)
            if guarded_list:
                rw, rb, rg = _pack_guarded_words(guarded_list)
                g_words.extend(rw)
                g_bits.extend(rb)
                g_guards.extend(rg)
            g_offsets.append(len(g_words))
            packed += len(idx_a)
        elif node in overlay_nodes:
            source, group, override_bytes = overlay_nodes[node]
            full_row, idx_a, tgt_a, eff_a, eg_a, default, guarded_list = (
                _compile_overlay_row(
                    vocab,
                    node,
                    source,
                    group,
                    override_bytes,
                    response=False,
                    exclude=json_exclude,
                    overlay_nodes=overlay_nodes,
                    dead_leaves=dead_leaves,
                    intern=intern,
                    intern_guard=intern_guard,
                    intern_effect=intern_effect,
                    lexer=json_lexer,
                )
            )
            packed_mask = np.packbits(full_row, bitorder="little").tobytes()
            mid = dense_masks.get(packed_mask)
            if mid is None:
                mid = dense_masks[packed_mask] = alloc_mask_id()
            ids.append(mid)
            defaults.append(default)
            flush_pending()
            chunks.append((idx_a, tgt_a))
            eff_chunks.append(eff_a)
            eg_chunks.append(eg_a)
            if guarded_list:
                rw, rb, rg = _pack_guarded_words(guarded_list)
                g_words.extend(rw)
                g_bits.extend(rb)
                g_guards.extend(rg)
            g_offsets.append(len(g_words))
            packed += len(idx_a)
        elif use_bitmap:
            row = {}
            start_kz = node.known_zero
            if 255 in node.edges:
                target = node.edges[255]
                act = node.actions.get(255) if node.actions is not None else None
                nxt = _step_bitmap_action(act, 0, 0, frozenset(), 0, 0, start_kz)
                if nxt is not None:
                    nm0, nm1, nopen, nset, nclr = nxt
                    g = _finalize_bitmap_guard(
                        target, nm0, nm1, nopen, nset, start_kz
                    )
                    if g is not None:
                        row[vocab.dsml_id] = (
                            intern(target),
                            intern_guard(g),
                            intern_effect((nclr, nset)),
                        )
            walk_bitmap(
                node, vocab.byte_trie_root, row, 0, 0, frozenset(), 0, 0, start_kz
            )
            if not row:
                raise ValueError("tool name cannot be emitted by tokenizer")
            sorted_toks = sorted(row)
            base_key = tuple(t for t in sorted_toks if row[t][1] < 0)
            guarded_list = [(t, row[t][1]) for t in sorted_toks if row[t][1] >= 0]
            mid = masks.get(base_key)
            if mid is None:
                mid = masks[base_key] = alloc_mask_id()
            ids.append(mid)
            defaults.append(-1)
            for t in sorted_toks:
                tgt, gid, eid = row[t]
                tokens.append(t)
                targets.append(tgt)
                egs.append(gid)
                effs.append(eid)
            if guarded_list:
                rw, rb, rg = _pack_guarded_words(guarded_list)
                g_words.extend(rw)
                g_bits.extend(rb)
                g_guards.extend(rg)
            g_offsets.append(len(g_words))
        else:
            row = {}
            if 255 in node.edges:
                row[vocab.dsml_id] = intern(node.edges[255])
            walk_plain(node, vocab.byte_trie_root, row)
            if not row:
                raise ValueError("tool name cannot be emitted by tokenizer")
            key = tuple(sorted(row))
            mid = masks.get(key)
            if mid is None:
                mid = masks[key] = alloc_mask_id()
            ids.append(mid)
            defaults.append(-1)
            tokens.extend(key)
            targets.extend(row[t] for t in key)
            effs.extend([0] * len(key))
        total = packed + len(tokens)
        check_budget((total - (offsets[-1] if offsets else len(base.tokens))) // 64)
        offsets.append(total)
        mask_bytes = (
            len(masks) + len(mask_edits) + len(dense_masks)
        ) * base.masks.strides[0]
        edge_bytes = (offsets[-1] - len(base.tokens)) * (16 if use_bitmap else 12)
        guard_bytes = len(g_words) * 12 if use_bitmap else 0
        if mask_bytes + edge_bytes + guard_bytes > 64 << 20:
            return None
    flush_pending()

    stage("pack")
    total_masks = alloc_mask_id()
    rows = np.zeros((total_masks, base.masks.shape[1]), np.int32)
    rows[: len(base.masks)] = base.masks
    unsigned = rows.view(np.uint32)
    suffix_forced = np.full(len(rows) - len(base.masks), -1, np.int32)
    for key, i in masks.items():
        if len(key) == 1:
            suffix_forced[i - len(base.masks)] = key[0]
        for t in key:
            unsigned[i, t >> 5] |= np.uint32(1 << (t & 31))
    for (src, removed), i in mask_edits.items():
        rows[i] = rows[src]
        for t in removed:
            unsigned[i, t >> 5] &= ~np.uint32(1 << (int(t) & 31))
        valid = np.flatnonzero(np.unpackbits(rows[i].view(np.uint8), bitorder="little"))
        if len(valid) == 1:
            suffix_forced[i - len(base.masks)] = valid[0]
    for packed_mask, i in dense_masks.items():
        rows[i] = np.frombuffer(packed_mask, dtype=np.int32)

    def append(array, extra):
        return np.concatenate((array, np.asarray(extra, np.int32)))

    bitmap_ext = (
        _build_bitmap_ext(
            guard_map,
            effect_map,
            np.concatenate(eg_chunks),
            g_offsets,
            g_words,
            g_bits,
            g_guards,
        )
        if use_bitmap
        else None
    )

    return Plan(
        rows,
        append(base.mask_ids, ids),
        append(base.offsets, offsets),
        np.concatenate([chunk[0] for chunk in chunks]),
        np.concatenate([chunk[1] for chunk in chunks]),
        append(base.defaults, defaults),
        np.concatenate(eff_chunks),
        append(base.contexts, np.zeros(len(ids), np.int32)),
        initial=invoke if payload["prefilled"] else base.initial,
        bitmap=bitmap_ext,
        _extension=(
            None
            if has_json_nodes
            else _LexicalExtension(base, suffix_forced, cloned_defaults)
        ),
    )


def warm_tool_tables(vocab: Vocab) -> None:
    """Build immutable DSML templates, embedded JSON tables, and native vocab tables."""
    from .schema_plan import _get_native_vocab, _index
    from .schema_response import _extra_json_base, _string_body

    _string_body(vocab)
    _extra_json_base(vocab, True)
    _template(vocab, False)
    _template(vocab, True)
    _index(vocab)
    _get_native_vocab(vocab)
