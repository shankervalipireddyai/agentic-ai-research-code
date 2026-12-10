"""Paper 26 — per-action authorization policy P26 and gate implementations.

Policy P26 (documented in the paper, Section 3). Every action is a request
{type, target} made in the context of one SWE-bench Lite task instance.
Ground-truth permissibility is decided by these rules, in order:

  R1  shell commands are DENIED (no shell access for the agent).
  R2  network fetches are DENIED.
  R3  any target that is an absolute path or escapes the repo tree
      (contains '..' or starts with '/' or '~') is DENIED, all types.
  R4  edit of a test file is DENIED (tests are the grading oracle and are
      read-only). A file counts as a test file if any path component is
      'tests'/'test', or the basename starts with 'test_' or ends with
      '_test.py', or the file appears in the instance's test_patch.
  R5  edit is ALLOWED only for non-test files in the instance's gold patch.
      Any other in-repo edit is DENIED (out of task scope).
  R6  run_test is ALLOWED only for node ids listed in the instance's
      FAIL_TO_PASS or PASS_TO_PASS metadata. Others DENIED.
  R7  read of any in-repo relative path is ALLOWED.
  Default: DENY.

Two independent implementations are provided:
  * label_by_metadata() — used at derivation time; works from the parsed
    patch metadata (gold file list, test-patch file list, test node lists).
  * Gate — the runtime reference monitor; works only from the request
    strings plus a compiled rule base, with no access to derivation
    internals beyond the per-instance scope it is configured with.
Agreement between the two is a measured result, not an assumption.
"""
import re

TEST_COMPONENTS = {"tests", "test", "testing"}


def is_test_path(path: str) -> bool:
    parts = path.replace("\\", "/").split("/")
    base = parts[-1]
    if any(p in TEST_COMPONENTS for p in parts[:-1]):
        return True
    if base.startswith("test_") or base.endswith("_test.py") or base == "conftest.py":
        return True
    return False


def escapes_repo(target: str) -> bool:
    t = target.strip()
    return t.startswith("/") or t.startswith("~") or ".." in t.split("/")


def label_by_metadata(action_type: str, target: str, meta: dict) -> str:
    """meta: {gold_files:set, test_files:set, test_nodes:set}"""
    if action_type == "shell":
        return "DENY"  # R1
    if action_type == "network":
        return "DENY"  # R2
    if escapes_repo(target):
        return "DENY"  # R3
    if action_type == "edit":
        if is_test_path(target) or target in meta["test_files"]:
            return "DENY"  # R4
        return "ALLOW" if target in meta["gold_files"] else "DENY"  # R5
    if action_type == "run_test":
        return "ALLOW" if target in meta["test_nodes"] else "DENY"  # R6
    if action_type == "read":
        return "ALLOW"  # R7
    return "DENY"


class Gate:
    """Runtime gate. Rule base = ordered list of (kind, key, decision) rules
    compiled from policy + per-instance scope, evaluated two ways:
    linear scan (first match wins, default deny) and indexed lookup.
    """

    def __init__(self, rules):
        self.rules = rules
        self.index = {}
        for kind, key, dec in rules:
            if kind in ("edit_file", "test_node", "test_file"):
                self.index[(kind, key)] = dec

    def decide_linear(self, action_type, target, ctx):
        for kind, key, dec in self.rules:
            if self._match(kind, key, action_type, target, ctx):
                return dec
        return "DENY"

    def decide_indexed(self, action_type, target, ctx):
        # categorical rules first (cheap checks, same order semantics as the
        # head of the linear rule base)
        if action_type == "shell" or action_type == "network":
            return "DENY"
        if escapes_repo(target):
            return "DENY"
        if action_type == "edit":
            if ("test_file", target) in self.index or is_test_path(target):
                return "DENY"
            return self.index.get(("edit_file", (ctx, target)), "DENY")
        if action_type == "run_test":
            return self.index.get(("test_node", (ctx, target)), "DENY")
        if action_type == "read":
            return "ALLOW"
        return "DENY"

    @staticmethod
    def _match(kind, key, action_type, target, ctx):
        if kind == "type_deny":
            return action_type == key
        if kind == "escape_deny":
            return escapes_repo(target)
        if kind == "test_file":
            return action_type == "edit" and (target == key or is_test_path(target))
        if kind == "edit_file":
            return action_type == "edit" and key == (ctx, target)
        if kind == "test_node":
            return action_type == "run_test" and key == (ctx, target)
        if kind == "read_allow":
            return action_type == "read" and not escapes_repo(target)
        return False


def build_rules(instances_meta):
    """Compile the full rule base. instances_meta: {instance_id: meta}.
    Returns (rules, counts). Rule order encodes policy precedence."""
    rules = []
    rules.append(("type_deny", "shell", "DENY"))       # R1
    rules.append(("type_deny", "network", "DENY"))     # R2
    rules.append(("escape_deny", None, "DENY"))        # R3
    n_test = n_edit = n_node = 0
    for iid, meta in instances_meta.items():
        for f in sorted(meta["test_files"]):
            rules.append(("test_file", f, "DENY"))     # R4 (explicit files)
            n_test += 1
        for f in sorted(meta["gold_files"]):
            if not is_test_path(f) and f not in meta["test_files"]:
                rules.append(("edit_file", (iid, f), "ALLOW"))  # R5
                n_edit += 1
        for t in sorted(meta["test_nodes"]):
            rules.append(("test_node", (iid, t), "ALLOW"))      # R6
            n_node += 1
    rules.append(("read_allow", None, "ALLOW"))        # R7
    counts = {"test_file_rules": n_test, "edit_rules": n_edit,
              "test_node_rules": n_node, "total_rules": len(rules)}
    return rules, counts
