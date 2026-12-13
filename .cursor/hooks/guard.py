#!/usr/bin/env python3
"""zznet hooks 初版。

只做两件事：

1. 只拦模型自己的 shell。这个 hook 不经过你在终端里手动执行的命令。
   模型执行 train.py 或 test.py（python / torchrun / accelerate / $PY，含
   nohup、setsid、env 前缀、bash -c 和 script -c）时返回 ask，用户确认后
   才会跑。单轮 TRAIN.END_EPOCH 1 同样要确认。import、nvidia-smi 和不训练
   的 probe 脚本不拦。
2. 文件操作限制在 /opt/data/private 内。
   - Write / StrReplace / Delete / EditNotebook，以及 shell 的改、删、移动、
     cd、重定向：外面的路径直接 deny。
   - shell 只读外面的路径：ask。
   - Read 工具没有 ask，读到外面的文件直接 deny。
3. 不读取 /opt/data/private/SPEED+ 里的图片、mask、风格图和标签。
   Read、搜索、以及列这些目录，直接 deny。顶层目录名可以看。
   训练进程自己加载数据不经过这里。

已知缺口：脚本自己位于 private 内、但运行时再去写外面的路径，这版看不出来。
解释器参数或 -c 代码里出现外面的绝对路径时，带写操作的拒绝，其余改为询问。
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys

PRIVATE = "/opt/data/private"
DATASET = "/opt/data/private/SPEED+"
DEV_OK = {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"}
BULK_PARTS = {
    "images",
    "images_768x512_RGB",
    "masks",
    "masks_192x128",
    "styles_768x512_RGB",
    "labels",
    "synthetic_mask",
    "synthetic_mask_color",
    "synthetic_mask_norm",
    "csv_files",
}
# 真实目录在 mask_sets/ 下。顶层同名路径是符号链接，resolve 之后仍会落到这些目录名。
BULK_TREES = {"binary_mask", "legrand_surface_mask"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
RECURSIVE_READERS = {"find", "rg", "grep", "egrep", "fgrep", "tree"}
SEARCH_TOOLS = {"Grep", "Glob"}

WRAPPERS = {"nohup", "nice", "time", "stdbuf", "env", "command", "setsid"}
INTERPRETERS = {
    "python",
    "python3",
    "python3.12",
    "torchrun",
    "accelerate",
    "bash",
    "sh",
    "dash",
    "zsh",
    "source",
}
PY_NAMES = {"python", "python3", "python3.12", "torchrun", "accelerate", "$PY", "${PY}"}
SHELL_LAUNCHERS = {"bash", "sh", "dash", "zsh", "script"}
MUTATORS = {
    "rm",
    "mv",
    "cp",
    "mkdir",
    "rmdir",
    "touch",
    "install",
    "ln",
    "chmod",
    "chown",
    "chgrp",
    "truncate",
    "tee",
    "dd",
    "rsync",
    "unlink",
    "shred",
    "rename",
    "vim",
    "vi",
    "nvim",
    "nano",
}
READERS = {
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "bat",
    "rg",
    "grep",
    "egrep",
    "fgrep",
    "find",
    "ls",
    "stat",
    "file",
    "wc",
    "od",
    "hexdump",
    "diff",
    "realpath",
    "readlink",
    "du",
    "tree",
    "nl",
    "tac",
    "strings",
}
EDIT_TOOLS = {"Write", "StrReplace", "Delete", "EditNotebook", "Edit"}
PATH_KEYS = ("path", "file_path", "target_notebook", "notebook_path")

ABS_PATH = re.compile(r"/(?:[\w.+@=-]+/)*[\w.+@=-]*")
WRITE_HINT = re.compile(
    r"open\s*\(|os\.(?:remove|unlink|makedirs|mkdir|rename|replace)|"
    r"shutil\.|write_text|write_bytes|(?<![&\d])>>?|\brm\b|\bmv\b|\bcp\b|"
    r"\bmkdir\b|\btouch\b|\bunlink\b"
)
ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
RANK = {"allow": 0, "ask": 1, "deny": 2}


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.write("\n")


def allow() -> dict:
    return {"permission": "allow"}


def decide(permission: str, user_message: str, agent_message: str = "") -> dict:
    payload = {"permission": permission, "user_message": user_message}
    if agent_message:
        payload["agent_message"] = agent_message
    return payload


def deny_outside(kind: str) -> dict:
    return decide(
        "deny",
        f"已拒绝：{kind}落在 /opt/data/private 之外。",
        "不要在 /opt/data/private 之外读、写、删除或进入目录。把操作留在该目录内。",
    )


def ask_outside(kind: str) -> dict:
    return decide(
        "ask",
        f"这条命令会{kind} /opt/data/private 之外的路径，需要你确认。",
        "该命令访问了 /opt/data/private 之外的路径，已暂停。不要改写命令绕过。",
    )


def deny_dataset() -> dict:
    return decide(
        "deny",
        "已拒绝：不要读取 /opt/data/private/SPEED+ 里的图片、mask 或标签。",
        "SPEED+ 的图片、mask、风格图和标签数量很大。不要用 Read、搜索或列目录打开它们。路径和格式看 src/dataset/ 与 DATASET.ROOT。",
    )


def ask_run(kind: str) -> dict:
    return decide(
        "ask",
        f"这条命令会启动{kind}，确认后才会跑。",
        "可以执行训练或测试。这条命令已暂停，等用户确认。不要改写命令绕过，也不要再启动一份。",
    )


def stronger(current: dict | None, new: dict | None) -> dict | None:
    if new is None:
        return current
    if current is None or RANK[new["permission"]] > RANK[current["permission"]]:
        return new
    return current


def resolve(path: str, cwd: str) -> str:
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        path = os.path.join(cwd or "/", path)
    path = os.path.abspath(path)
    parts = [part for part in path.split(os.sep) if part]
    acc = os.sep
    for index, part in enumerate(parts):
        nxt = part if acc == os.sep else os.path.join(acc, part)
        if os.path.islink(nxt) or os.path.exists(nxt):
            acc = os.path.realpath(nxt)
            continue
        rest = parts[index:]
        return os.path.normpath(os.path.join(acc, *rest))
    return os.path.normpath(acc)


def under_dataset(path: str, cwd: str) -> bool:
    if path.startswith(("http://", "https://")):
        return False
    resolved = resolve(path, cwd)
    root = os.path.realpath(DATASET)
    return resolved == root or resolved.startswith(root + os.sep)


def dataset_bulk(path: str, cwd: str) -> bool:
    if not under_dataset(path, cwd):
        return False
    resolved = resolve(path, cwd)
    parts = [part for part in resolved.split(os.sep) if part]
    if any(part in BULK_PARTS for part in parts):
        return True
    for tree in BULK_TREES:
        if tree in parts and parts.index(tree) < len(parts) - 1:
            return True
    return os.path.splitext(resolved)[1].lower() in IMAGE_EXTS


def lists_recursive(argv: list[str]) -> bool:
    for arg in argv[1:]:
        if arg == "--recursive":
            return True
        if arg.startswith("-") and not arg.startswith("--") and "R" in arg:
            return True
    return False


def outside(path: str, cwd: str) -> bool:
    if path.startswith(("http://", "https://")):
        return False
    resolved = resolve(path, cwd)
    if resolved in DEV_OK or resolved.startswith("/dev/fd/"):
        return False
    root = os.path.realpath(PRIVATE)
    return resolved != root and not resolved.startswith(root + os.sep)


def split_segments(command: str) -> list[str]:
    segments: list[str] = []
    buf: list[str] = []
    quote = ""
    i = 0
    while i < len(command):
        char = command[i]
        if quote:
            buf.append(char)
            if char == "\\" and quote == '"' and i + 1 < len(command):
                buf.append(command[i + 1])
                i += 2
                continue
            if char == quote:
                quote = ""
            i += 1
            continue
        if char in "\"'":
            quote = char
            buf.append(char)
            i += 1
            continue
        if char in ";\n":
            segments.append("".join(buf))
            buf = []
            i += 1
            continue
        if char == "&":
            nxt = command[i + 1] if i + 1 < len(command) else ""
            prev = command[i - 1] if i > 0 else ""
            if nxt == "&":
                segments.append("".join(buf))
                buf = []
                i += 2
                continue
            # `&>file` 和 `>&1` 是重定向，不是后台分隔符。
            if nxt == ">" or prev == ">":
                buf.append(char)
                i += 1
                continue
            segments.append("".join(buf))
            buf = []
            i += 1
            continue
        if char == "|":
            if i + 1 < len(command) and command[i + 1] == "|":
                segments.append("".join(buf))
                buf = []
                i += 2
                continue
            # 保留 2>&1 这类描述符重定向，不当成管道。
            if i > 0 and command[i - 1] == ">":
                buf.append(char)
                i += 1
                continue
            segments.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(char)
        i += 1
    if quote:
        raise ValueError("unclosed quote")
    segments.append("".join(buf))
    return [segment.strip() for segment in segments if segment.strip()]


def read_token(text: str, start: int) -> tuple[str, int]:
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text):
        return "", start
    if text[start] in "\"'":
        quote = text[start]
        i = start + 1
        buf: list[str] = []
        while i < len(text) and text[i] != quote:
            buf.append(text[i])
            i += 1
        return "".join(buf), min(i + 1, len(text))
    i = start
    while i < len(text) and text[i] not in " \t\n;&|<>":
        i += 1
    return text[start:i], i


def redirect_targets(segment: str) -> list[str]:
    targets: list[str] = []
    quote = ""
    i = 0
    while i < len(segment):
        char = segment[i]
        if quote:
            if char == quote:
                quote = ""
            i += 1
            continue
        if char in "\"'":
            quote = char
            i += 1
            continue
        if char != ">":
            i += 1
            continue
        double = i + 1 < len(segment) and segment[i + 1] == ">"
        nxt_index = i + (2 if double else 1)
        nxt = segment[nxt_index] if nxt_index < len(segment) else ""
        if nxt == "&":
            k = nxt_index + 1
            while k < len(segment) and segment[k].isspace():
                k += 1
            if k < len(segment) and segment[k].isdigit():
                i = k + 1
                continue
            target, i = read_token(segment, k)
            if target:
                targets.append(target)
            continue
        target, i = read_token(segment, nxt_index)
        if target:
            targets.append(target)
    return targets


def basename(token: str) -> str:
    if token in {"$PY", "${PY}"}:
        return token
    return os.path.basename(token)


def strip_prefix(argv: list[str]) -> list[str]:
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in WRAPPERS:
            i += 1
            if token in {"nice", "stdbuf"} and i < len(argv) and argv[i].startswith("-"):
                i += 1
            continue
        if ENV_ASSIGN.match(token) and not token.startswith("/"):
            i += 1
            continue
        break
    return argv[i:]


def run_kind(arg: str) -> str | None:
    if arg.startswith("-") or any(char in arg for char in " \n\"'"):
        return None
    base = os.path.basename(arg)
    if base == "train.py":
        return "训练"
    if base == "test.py":
        return "测试"
    return None


def command_bodies(argv: list[str]) -> list[str]:
    bodies: list[str] = []
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg in {"-c", "--command"} and i + 1 < len(argv):
            bodies.append(argv[i + 1])
            i += 2
            continue
        if arg.startswith("--command="):
            bodies.append(arg.split("=", 1)[1])
        i += 1
    return bodies


def run_decision(argv: list[str]) -> dict | None:
    """train.py 与 test.py 都先询问。单轮探测也不例外。"""
    for arg in argv[1:]:
        kind = run_kind(arg)
        if kind:
            return ask_run(kind)
    return None


def embedded_paths(text: str) -> list[str]:
    found = []
    for match in ABS_PATH.finditer(text):
        # 相对路径里的斜杠（src/tools/test.py）和 URL 不算绝对路径。
        if match.start() > 0:
            prev = text[match.start() - 1]
            if prev.isalnum() or prev in "._-+@/:":
                continue
        path = match.group(0).rstrip(".,)")
        if path and path not in {"/"}:
            found.append(path)
    return found


def path_args(argv: list[str]) -> list[str]:
    args: list[str] = []
    flags_done = False
    for arg in argv:
        if not flags_done and arg == "--":
            flags_done = True
            continue
        if not flags_done and arg.startswith("-") and not arg.startswith("~"):
            if "=" in arg:
                args.append(arg.split("=", 1)[1])
            continue
        args.append(arg)
    return args


def command_name(argv: list[str]) -> str:
    if not argv:
        return ""
    return basename(argv[0])


def classify_shell(command: str, cwd: str, depth: int = 0) -> dict | None:
    try:
        segments = split_segments(command)
    except ValueError:
        return decide(
            "deny",
            "已拒绝：这条 shell 命令引号不完整，按外面路径风险拦截。",
            "命令没有解析成功。不要重试这条写法。",
        )

    if depth > 4:
        return decide(
            "deny",
            "已拒绝：命令嵌套过深。",
            "不要用多层 -c 包住 train.py。",
        )

    decision = None
    current = cwd or PRIVATE
    for segment in segments:
        try:
            argv = shlex.split(segment, posix=True)
        except ValueError:
            return decide(
                "deny",
                "已拒绝：这条 shell 命令无法安全解析。",
                "命令没有解析成功。不要重试这条写法。",
            )
        for target in redirect_targets(segment):
            if outside(target, current):
                decision = stronger(decision, deny_outside(f"重定向 {target} "))
        argv = strip_prefix(argv)
        if not argv:
            continue
        name = command_name(argv)
        if name in {"cd"}:
            target = argv[1] if len(argv) > 1 else "~"
            if outside(target, current):
                decision = stronger(decision, deny_outside(f"cd {target} "))
            else:
                current = resolve(target, current)
            continue
        if name in SHELL_LAUNCHERS:
            for body in command_bodies(argv):
                decision = stronger(decision, classify_shell(body, current, depth + 1))
        if name in PY_NAMES or name in INTERPRETERS:
            decision = stronger(decision, run_decision(argv))
            for arg in argv[1:]:
                if arg.startswith("-") and "=" not in arg:
                    continue
                candidate = arg.split("=", 1)[1] if arg.startswith("-") and "=" in arg else arg
                if candidate.startswith(("/", "~", ".")) or "/" in candidate:
                    if outside(candidate, current) and " " not in candidate:
                        decision = stronger(decision, deny_outside(f"参数 {candidate} "))
                        continue
                for path in embedded_paths(candidate):
                    if dataset_bulk(path, current):
                        decision = stronger(decision, deny_dataset())
                        continue
                    if not outside(path, current):
                        continue
                    if WRITE_HINT.search(candidate):
                        decision = stronger(decision, deny_outside(f"代码中的路径 {path} "))
                    else:
                        decision = stronger(decision, ask_outside(f"在代码里提到"))
        if name == "sed":
            kind = MUTATORS if any(arg == "-i" or arg.startswith("-i") for arg in argv[1:]) else READERS
        elif name in MUTATORS:
            kind = MUTATORS
        elif name in READERS:
            kind = READERS
        else:
            kind = set()
        reading = kind is READERS or name in READERS or name in RECURSIVE_READERS
        if reading and dataset_bulk(current, "/"):
            decision = stronger(decision, deny_dataset())
        for arg in path_args(argv[1:]):
            looks_like_path = arg.startswith(("/", "~", ".")) or "/" in arg or kind is MUTATORS
            if not looks_like_path:
                continue
            if reading and (
                (name in RECURSIVE_READERS and under_dataset(arg, current))
                or dataset_bulk(arg, current)
                or (name == "ls" and lists_recursive(argv) and under_dataset(arg, current))
            ):
                decision = stronger(decision, deny_dataset())
                continue
            if outside(arg, current):
                if kind is MUTATORS or name in MUTATORS:
                    decision = stronger(decision, deny_outside(f"{name} {arg} "))
                elif kind is READERS or name in READERS:
                    decision = stronger(decision, ask_outside("读取"))
    if outside_cwd(cwd):
        decision = stronger(decision, deny_outside("当前工作目录 "))
    return decision


def outside_cwd(cwd: str) -> bool:
    if not cwd:
        return False
    return outside(cwd, "/")


def decide_shell(data: dict) -> dict:
    command = data.get("command") or ""
    cwd = data.get("cwd") or ""
    if not str(command).strip():
        return allow()
    found = classify_shell(str(command), str(cwd))
    return found or allow()


def tool_paths(tool_input: dict) -> list[str]:
    found = []
    for key in PATH_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, list):
            found.extend(item for item in value if isinstance(item, str))
    return found


def iter_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_strings(item)


def decide_tool(data: dict) -> dict:
    name = data.get("tool_name") or ""
    tool_input = data.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        return decide("deny", "已拒绝：文件工具入参无法解析。", "不要改写工具参数重试。")
    cwd = data.get("cwd") or ""
    if not cwd:
        roots = data.get("workspace_roots") or []
        cwd = roots[0] if roots else PRIVATE
    if name in SEARCH_TOOLS:
        for text in iter_strings(tool_input):
            if under_dataset(text, str(cwd)):
                return deny_dataset()
        return allow()
    if name not in EDIT_TOOLS:
        return allow()
    paths = tool_paths(tool_input)
    if not paths:
        return decide(
            "deny",
            "已拒绝：文件工具没有路径。",
            "写、改、删除必须给出 /opt/data/private 内的路径。",
        )
    for path in paths:
        if outside(path, str(cwd)):
            return deny_outside(f"{name} {path} ")
    return allow()


def decide_read(data: dict) -> dict:
    path = data.get("file_path") or ""
    if not path:
        return decide("deny", "已拒绝：读取请求没有路径。")
    roots = data.get("workspace_roots") or []
    cwd = roots[0] if roots else PRIVATE
    if outside(str(path), str(cwd)):
        return decide("deny", "已拒绝读取 /opt/data/private 之外的文件。")
    if dataset_bulk(str(path), str(cwd)):
        return deny_dataset()
    return allow()


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--self-test":
        raise SystemExit(self_test())
    raw = sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        emit(decide("deny", "已拒绝：hook 入参不是合法 JSON。", "不要重试这次调用。"))
        return
    if not isinstance(data, dict):
        emit(decide("deny", "已拒绝：hook 入参格式不对。", "不要重试这次调用。"))
        return
    if mode == "shell":
        result = decide_shell(data)
    elif mode == "tool":
        result = decide_tool(data)
    elif mode == "read":
        result = decide_read(data)
    else:
        result = decide("deny", "已拒绝：hook 调用方式不对。", "不要重试这次调用。")
    if mode == "read":
        result.pop("agent_message", None)
    emit(result)


def self_test() -> int:
    cwd = "/opt/data/private/zznet"
    cases = [
        ("shell", {"command": "nvidia-smi", "cwd": cwd}, "allow"),
        (
            "shell",
            {
                "command": "MPLCONFIGDIR=/tmp/mpl $PY -c \"import torch; print(torch.__version__)\"",
                "cwd": cwd,
            },
            "allow",
        ),
        (
            "shell",
            {"command": "CUDA_VISIBLE_DEVICES=0 $PY src/train.py --cfg configs/a.yaml", "cwd": cwd},
            "ask",
        ),
        (
            "shell",
            {"command": "nohup python src/train.py --cfg a.yaml > logs/out.log 2>&1 &", "cwd": cwd},
            "ask",
        ),
        ("shell", {"command": "torchrun src/train.py --cfg a.yaml", "cwd": cwd}, "ask"),
        (
            "shell",
            {
                "command": "CUDA_VISIBLE_DEVICES=0 $PY src/train.py --cfg configs/a.yaml TRAIN.END_EPOCH 1",
                "cwd": cwd,
            },
            "ask",
        ),
        (
            "shell",
            {
                "command": "$PY src/train.py --cfg configs/a.yaml TRAIN.END_EPOCH=1",
                "cwd": cwd,
            },
            "ask",
        ),
        (
            "shell",
            {
                "command": "$PY src/train.py --cfg configs/a.yaml TRAIN.END_EPOCH 1 TRAIN.END_EPOCH 30",
                "cwd": cwd,
            },
            "ask",
        ),
        (
            "shell",
            {
                "command": (
                    "nohup script -q -f -c "
                    "\"CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl "
                    "$PY src/train.py --cfg configs/a.yaml EXP_NAME exp AUTO_RESUME False VERBOSE True\" "
                    "\"logs/exp.console.log\" >/dev/null 2>&1 &"
                ),
                "cwd": cwd,
            },
            "ask",
        ),
        (
            "shell",
            {
                "command": (
                    "setsid script -q -f -c "
                    "\"CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl "
                    "$PY src/train.py --cfg configs/a.yaml EXP_NAME exp AUTO_RESUME False VERBOSE True\" "
                    "\"logs/exp.console.log\" </dev/null >/dev/null 2>&1 &"
                ),
                "cwd": cwd,
            },
            "ask",
        ),
        (
            "shell",
            {
                "command": (
                    "nohup script -q -f -c "
                    "\"CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl "
                    "$PY src/train.py --cfg configs/a.yaml EXP_NAME probe AUTO_RESUME False "
                    "VERBOSE True TRAIN.END_EPOCH 1\" "
                    "\"logs/probe.console.log\" >/dev/null 2>&1 &"
                ),
                "cwd": cwd,
            },
            "ask",
        ),
        (
            "shell",
            {
                "command": (
                    "echo \"cmd: $PY src/train.py TRAIN.END_EPOCH 1\"; "
                    "nohup script -q -f -c \"$PY src/train.py --cfg a.yaml\" logs/a.log"
                ),
                "cwd": cwd,
            },
            "ask",
        ),
        ("shell", {"command": "echo cmd: $PY src/train.py --cfg a.yaml", "cwd": cwd}, "allow"),
        (
            "shell",
            {"command": "bash -c \"python src/train.py --cfg a.yaml\"", "cwd": cwd},
            "ask",
        ),
        (
            "shell",
            {"command": "bash -c \"python src/train.py --cfg a.yaml TRAIN.END_EPOCH 1\"", "cwd": cwd},
            "ask",
        ),
        ("shell", {"command": "$PY src/tools/probe_x.py --cfg a.yaml", "cwd": cwd}, "allow"),
        ("shell", {"command": "script -c \"nvidia-smi\"", "cwd": cwd}, "allow"),
        ("shell", {"command": "$PY src/tools/test.py --cfg a.yaml", "cwd": cwd}, "ask"),
        (
            "shell",
            {
                "command": (
                    "setsid script -q -f -c "
                    "\"$PY src/tools/test.py --cfg configs/a.yaml TEST.TEST_CSV lightbox/labels/lightbox.csv\" "
                    "\"logs/exp.test_lightbox.console.log\" </dev/null >/dev/null 2>&1 &"
                ),
                "cwd": cwd,
            },
            "ask",
        ),
        ("shell", {"command": "rm -rf /tmp/foo", "cwd": cwd}, "deny"),
        ("shell", {"command": "rm -rf experiments/old", "cwd": cwd}, "allow"),
        ("shell", {"command": "cp README.md /usr/local/bin/README.md", "cwd": cwd}, "deny"),
        ("shell", {"command": "cat /etc/os-release", "cwd": cwd}, "ask"),
        ("shell", {"command": "cat README.md", "cwd": cwd}, "allow"),
        ("shell", {"command": "echo hi > /tmp/out.txt", "cwd": cwd}, "deny"),
        ("shell", {"command": "echo hi 2>&1", "cwd": cwd}, "allow"),
        ("shell", {"command": "echo hi > logs/a.txt 2>&1", "cwd": cwd}, "allow"),
        ("shell", {"command": "echo hi > /tmp/out.txt 2>&1", "cwd": cwd}, "deny"),
        ("shell", {"command": "cd /tmp", "cwd": cwd}, "deny"),
        ("shell", {"command": "cd /opt/data/private/zznet && pwd", "cwd": "/opt/data/private"}, "allow"),
        ("shell", {"command": "ls", "cwd": "/tmp"}, "deny"),
        (
            "shell",
            {"command": "python -c \"open('/tmp/x','w').write('a')\"", "cwd": cwd},
            "deny",
        ),
        ("shell", {"command": "echo see /etc/hosts", "cwd": cwd}, "allow"),
        ("shell", {"command": "python -c \"print('/etc/hosts')\"", "cwd": cwd}, "ask"),
        ("tool", {"tool_name": "Write", "tool_input": {"path": "src/a.py"}, "cwd": cwd}, "allow"),
        (
            "tool",
            {"tool_name": "Delete", "tool_input": {"path": "/tmp/a.py"}, "cwd": cwd},
            "deny",
        ),
        (
            "tool",
            {
                "tool_name": "StrReplace",
                "tool_input": {"path": "/opt/data/private/../etc/passwd"},
                "cwd": cwd,
            },
            "deny",
        ),
        (
            "tool",
            {"tool_name": "Write", "tool_input": {"path": "/opt/data/private_evil/a"}, "cwd": cwd},
            "deny",
        ),
        ("read", {"file_path": "/opt/data/private/zznet/README.md"}, "allow"),
        ("read", {"file_path": "/etc/passwd"}, "deny"),
        (
            "read",
            {"file_path": "/opt/data/private/SPEED+/speedplusv2/synthetic/images/img0001.jpg"},
            "deny",
        ),
        (
            "read",
            {"file_path": "/opt/data/private/SPEED+/speedplusv2/lightbox/labels/lightbox.csv"},
            "deny",
        ),
        (
            "read",
            {"file_path": "/opt/data/private/SPEED+/speedplusv2/camera.json"},
            "allow",
        ),
        ("shell", {"command": "ls /opt/data/private/SPEED+", "cwd": cwd}, "allow"),
        ("shell", {"command": "ls /opt/data/private/SPEED+/mask_sets", "cwd": cwd}, "allow"),
        (
            "shell",
            {"command": "ls /opt/data/private/SPEED+/mask_sets/binary_mask/lightbox", "cwd": cwd},
            "deny",
        ),
        (
            "shell",
            {"command": "ls /opt/data/private/SPEED+/speedplusv2/synthetic/images", "cwd": cwd},
            "deny",
        ),
        (
            "shell",
            {"command": "ls", "cwd": "/opt/data/private/SPEED+/speedplusv2/synthetic/images"},
            "deny",
        ),
        (
            "shell",
            {"command": "find /opt/data/private/SPEED+ -name '*.jpg'", "cwd": cwd},
            "deny",
        ),
        ("shell", {"command": "rg final_pose src", "cwd": cwd}, "allow"),
        (
            "shell",
            {
                "command": "python -c \"print('/opt/data/private/SPEED+/speedplusv2/synthetic/images/a.jpg')\"",
                "cwd": cwd,
            },
            "deny",
        ),
        (
            "tool",
            {"tool_name": "Grep", "tool_input": {"pattern": "ROOT", "path": "src"}, "cwd": cwd},
            "allow",
        ),
        (
            "tool",
            {
                "tool_name": "Glob",
                "tool_input": {
                    "glob_pattern": "*.jpg",
                    "target_directory": "/opt/data/private/SPEED+",
                },
                "cwd": cwd,
            },
            "deny",
        ),
    ]
    failed = 0
    for mode, payload, expected in cases:
        if mode == "shell":
            got = decide_shell(payload)["permission"]
        elif mode == "tool":
            got = decide_tool(payload)["permission"]
        else:
            got = decide_read(payload)["permission"]
        if got != expected:
            failed += 1
            print(f"FAIL {expected} != {got}: {payload}", file=sys.stderr)
    if failed:
        print(f"{failed} failed", file=sys.stderr)
        return 1
    print(f"{len(cases)} passed")
    return 0


if __name__ == "__main__":
    main()
