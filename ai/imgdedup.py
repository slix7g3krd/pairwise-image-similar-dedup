"""图片相似去重与分组的领域实现。

六条业务约定（同时也是本模块的修复目标）：

1. 相似按特征距离：每张图归一化为 64 位感知哈希（dHash 语义），
   汉明距离 ``d`` 满足 ``d <= threshold`` 才判为相似；相似度 = ``1 - d / 64``。
2. 分组按成员可展开：分组对象始终保留完整成员列表，主图只是展示代表，
   展开时能看到组内每一张图及其单独的特征距离说明。
3. 删除按组内单删：删除某张图只移除该成员，不会连带整组；
   若删的是主图，会从剩余成员中重新选出主图。
4. 判定按相似度说明：每次“同组 / 不同组”的结论都附带距离、阈值、
   相似度和人类可读的解释；接近阈值的图片会被标成“边界样例”。
5. 缩略图按原图派生：缩略图只由原图等比缩小得到，绝不放大或拉伸；
   没有原图信息时明确拒绝生成，而不是用模糊占位图。
6. 结果按可撤销：每次变更写入日志，并保存变更前快照，支持 undo / redo。

模块是纯内存、确定性的：相同输入与相同阈值必然得到相同分组，
不依赖时间戳、随机数或外部服务。图片文件探测（尺寸 / 哈希 / 缩略图栅格化）
只在传入真实路径时发生，并依赖可选的 Pillow。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

HASH_BITS = 64
DEFAULT_THRESHOLD = 10
NEAR_MISS_MARGIN = 4
THUMB_BOX = (160, 160)
THUMB_MAX_EDGE = 480
IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".avif",
}
MANIFEST_KEYS = ("items", "images", "photos")

_HEX_RE = re.compile(r"^(?:0x)?[0-9a-fA-F]{1,16}$")
_DIGEST_RE = re.compile(r"^(?:0x)?[0-9a-fA-F]{17,}$")


def _policy() -> dict:
    """当前的业务策略声明，便于 UI / 审计读出“为什么这样处理”。"""
    return {
        "similarity": "feature-distance",
        "similarity_detail": "64 位 dHash，汉明距离 <= 阈值判为相似",
        "grouping": "member-expandable",
        "delete": "single-member",
        "reasoning": "similarity-explained",
        "thumbnail": "derived-from-original",
        "result": "undoable",
    }


def _empty_state() -> dict:
    return {
        "items": [],
        "groups": [],
        "trash": [],
        "journal": [],
        "undo": [],
        "redo": [],
        "threshold": DEFAULT_THRESHOLD,
        "hash_bits": HASH_BITS,
        "policy": _policy(),
        "baseline": None,
        "mode": "similarity",
        "warnings": [],
        "last_op": None,
        "seq_counter": 0,
    }


def _as_int(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return None


def _feature_of(value, _depth: int = 0):
    """把多种写法归一化成 64 位整数特征；无法识别时返回 ``None``。

    接受：整数、十六进制字符串、8 字节组、0/1 位列表，或带
    ``phash`` / ``dhash`` / ``hash`` / ``feature`` 键的物品字典。
    """
    if value is None or isinstance(value, bool) or _depth > 2:
        return None
    mask = (1 << HASH_BITS) - 1
    if isinstance(value, int):
        return value & mask
    if isinstance(value, float):
        return int(value) & mask
    if isinstance(value, str):
        text = value.strip()
        if not text or not _HEX_RE.match(text):
            return None
        digits = text[2:] if text[:2].lower() == "0x" else text
        return int(digits, 16) & mask
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        if len(raw) == 8:
            return int.from_bytes(raw, "big")
        return None
    if isinstance(value, dict):
        for key in ("phash", "dhash", "ahash", "perceptual_hash", "feature", "hash"):
            if key in value:
                found = _feature_of(value[key], _depth + 1)
                if found is not None:
                    return found
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 8 and all(_as_int(v) is not None for v in value):
            try:
                return int.from_bytes(bytes(v & 0xFF for v in value), "big")
            except (TypeError, ValueError):
                return None
        if 0 < len(value) <= HASH_BITS and all(v in (0, 1, True, False) for v in value):
            bits = 0
            for bit in value:
                bits = (bits << 1) | (1 if bit else 0)
            return bits
        return None
    return None


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _distance_between(feature_a, feature_b) -> int:
    """缺失特征时返回最大距离，明确表示“无法证明相似”。"""
    if feature_a is None or feature_b is None:
        return HASH_BITS
    return _hamming(feature_a, feature_b)


def _similarity_of(distance: int) -> float:
    return max(0.0, min(1.0, 1.0 - distance / HASH_BITS))


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _label_of(value) -> str:
    if isinstance(value, dict):
        return str(value.get("id") or value.get("name") or value.get("path") or "未命名图片")
    if isinstance(value, (str, Path)):
        return Path(value).name or str(value)
    return str(value)


def _coerce_threshold(value) -> int:
    number = _as_int(value)
    if number is None:
        return DEFAULT_THRESHOLD
    return max(0, min(HASH_BITS, number))


# ---------------------------------------------------------------------------
# 图片探测：尺寸、内容摘要、64 位感知哈希、缩略图栅格
# ---------------------------------------------------------------------------


def _probe_image(path):
    """读取一张真实图片；Pillow 缺失或文件不可读时返回错误说明而不是抛出。"""
    result = {"path": str(path), "readable": False, "error": None}
    try:
        from PIL import Image
        from PIL import ImageOps
    except ImportError:  # pragma: no cover - 仅在未安装 Pillow 的环境出现
        result["error"] = "Pillow 未安装，无法读取图片内容"
        return result

    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
            width, height = image.size
            if width <= 0 or height <= 0:
                result["error"] = "图片尺寸为空"
                return result
            rgb = image.convert("RGB")
            gray = rgb.convert("L")

            content_key = hashlib.sha256()
            content_key.update(rgb.tobytes())
            content_key.update(f"{width}x{height}".encode())

            resized = gray.resize((9, 8), Image.LANCZOS)
            cells = list(resized.getdata())
            bits = 0
            for row in range(8):
                base = row * 9
                for col in range(8):
                    bits = (bits << 1) | (1 if cells[base + col] < cells[base + col + 1] else 0)

            result.update(
                readable=True,
                width=width,
                height=height,
                phash=bits,
                sha256=content_key.hexdigest(),
                format=opened.format,
            )
            return result
    except Exception as exc:  # 文件损坏 / 伪装后缀 / 权限不足
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


# ---------------------------------------------------------------------------
# 2. 分组按成员可展开
# ---------------------------------------------------------------------------


def isd_group_expand(group=None, *extra, **kwargs) -> dict:
    """展开一个分组，返回完整成员列表（不只主图），并逐成员说明相似度。

    组内成员输出 ``member_id`` / ``label`` / ``feature`` / ``thumbnail`` /
    ``role`` / ``distance_to_cover`` / ``explanation``。选择 ``member``（下标或
    成员 id）时额外给出该成员对每个其他成员的距离矩阵，便于 UI 逐对解释。
    """
    group = group if isinstance(group, dict) else {}
    members = group.get("members")
    if members is None:
        members = group.get("items")
    if not isinstance(members, (list, tuple)):
        members = []

    threshold = _coerce_threshold(group.get("threshold", kwargs.get("threshold", DEFAULT_THRESHOLD)))
    cover_id = group.get("cover") or group.get("cover_id") or group.get("representative")
    select = kwargs.get("member", extra[0] if extra else None)

    entries = []
    resolved = []
    for position, member in enumerate(members):
        if isinstance(member, dict):
            member_id = member.get("id") or member.get("name") or member.get("path") or f"m{position}"
            label = str(member_id)
            feature = _feature_of(member)
            thumbnail = member.get("thumbnail") or member.get("thumb")
            path = member.get("path")
        else:
            member_id = f"m{position}"
            label = _label_of(member)
            feature = _feature_of(member)
            thumbnail = None
            path = member if isinstance(member, (str, Path)) else None
        resolved.append((member_id, label, feature, thumbnail, path))

    if cover_id is None and resolved:
        cover_id = resolved[0][0]

    cover_entry = next((r for r in resolved if str(r[0]) == str(cover_id)), resolved[0] if resolved else None)
    cover_feature = cover_entry[2] if cover_entry else None

    for member_id, label, feature, thumbnail, path in resolved:
        distance = _distance_between(feature, cover_feature)
        reason = isd_similarity_reason(
            {"id": member_id, "phash": feature},
            {"id": cover_id, "phash": cover_feature},
            threshold,
        )
        entries.append(
            {
                "member_id": member_id,
                "label": label,
                "feature": feature,
                "thumbnail": thumbnail,
                "path": path,
                "role": "cover" if str(member_id) == str(cover_id) else "member",
                "distance_to_cover": distance,
                "explanation": reason["explanation"],
                "verdict": reason["verdict"],
            }
        )

    detail = None
    if select is not None and resolved:
        target = None
        index = _as_int(select)
        if isinstance(select, str):
            target = next((r for r in resolved if str(r[0]) == select), None)
        if target is None and index is not None and 0 <= index < len(resolved):
            target = resolved[index]
        if target is not None:
            pairs = [
                {
                    "other_id": other_id,
                    "distance": _distance_between(target[2], other_feature),
                    "similarity": _similarity_of(_distance_between(target[2], other_feature)),
                }
                for other_id, other_label, other_feature, _thumb, _path in resolved
                if other_id != target[0]
            ]
            detail = {"member_id": target[0], "label": target[1], "pairs": pairs}

    expanded = bool(entries)
    return {
        "expanded": expanded,
        "collapsed_view": [entries[0]["member_id"]] if expanded else [],
        "expanded_view": [entry["member_id"] for entry in entries],
        "cover": cover_id,
        "member_count": len(entries),
        "members": entries,
        "hidden_members": [e["member_id"] for e in entries[1:]],
        "all_members_accessible": len(entries) == len(members),
        "selected": detail,
        "threshold": threshold,
        "policy": "member-expandable",
        "group_id": group.get("id") or group.get("group_id"),
    }


# ---------------------------------------------------------------------------
# 3. 删除按组内单删
# ---------------------------------------------------------------------------


def _trashed_items(state, group_id, member_ids):
    """把成员复制进回收站，保留图片的全部信息以便撤销时恢复。"""
    ids = {str(mid) for mid in member_ids}
    for item in state.get("items", []):
        if item["id"] in ids:
            entry = copy.deepcopy(item)
            entry["group"] = None
            entry["was_group"] = group_id
            state.setdefault("trash", []).append(entry)


def _delete_from_state(state, group_id, member_id, result):
    """把单张删除落到完整状态：成员出组、进回收站、主图重选、写日志。"""
    group = next((g for g in state.get("groups", []) if str(g.get("id")) == str(group_id)), None)
    if group is None:
        result["applied"] = False
        result["reason"] = f"状态里没有组 {group_id!r}，未做任何删除。"
        return result

    members = [str(mid) for mid in group.get("members", [])]
    if str(member_id) not in members:
        result["applied"] = False
        return result

    _record_change(
        state,
        "delete_member",
        {
            "group_id": group["id"],
            "member_id": member_id,
            "reason": result["reason"],
            "delete_policy": "single-member",
        },
    )
    group["members"] = [mid for mid in group["members"] if str(mid) != str(member_id)]
    group["size"] = len(group["members"])
    if str(group.get("cover")) == str(member_id):
        group["cover"] = group["members"][0] if group["members"] else None
    group["cover"] = group.get("cover") or result.get("cover")
    if not group["members"]:
        state["groups"] = [g for g in state["groups"] if g.get("id") != group["id"]]
        result["group_removed"] = True
    else:
        group["max_distance"] = max(
            (
                _distance_between(
                    next((i.get("feature") for i in state["items"] if i["id"] == mid), None),
                    next((i.get("feature") for i in state["items"] if i["id"] == group["cover"]), None),
                )
                for mid in group["members"]
            ),
            default=0,
        )
        group["explanation"] = (
            f"删除后组内剩 {group['size']} 张图，主图为 {group['cover']}；"
            f"其余成员与主图最远相距 {group['max_distance']} 位。"
        )

    _trashed_items(state, group_id, [member_id])
    _finish_change(state)
    result["applied"] = True
    result["applied_to_state"] = True
    result["undo_available"] = True
    result["state"] = state
    return result


def isd_single_delete(group=None, member=None, *extra, **kwargs) -> dict:
    """从组里删除一张图。

    - 只移除指定成员，其他成员原样保留；
    - 若删掉的是主图，自动从剩余成员里选出新主图；
    - ``trash`` 里记录被删图片的完整信息，供 undo 恢复；
    - 删除不存在的成员时明确返回 ``removed=False`` 和原因。
    """
    group = group if isinstance(group, dict) else {}
    expanded = isd_group_expand(group, threshold=kwargs.get("threshold", group.get("threshold", DEFAULT_THRESHOLD)))
    entries = expanded["members"]

    if member is None:
        for key in ("member_id", "id", "index", "position"):
            if key in kwargs:
                member = kwargs[key]
                break
    if isinstance(member, dict):
        member = member.get("id") or member.get("name") or member.get("path")

    if member is None and extra:
        member = extra[0]

    target = None
    index = _as_int(member) if not isinstance(member, (dict, list)) else None
    if isinstance(member, str):
        text = member.strip()
        target = next((e for e in entries if str(e["member_id"]) == text or e["label"] == text), None)
        if target is None and text.isdigit():
            index = int(text)
    if target is None and index is not None and 0 <= index < len(entries):
        target = entries[index]

    if target is None:
        return {
            "removed": False,
            "deleted": None,
            "reason": f"组内没有找到成员 {member!r}，未做任何删除。",
            "remaining": entries,
            "remaining_count": len(entries),
            "cover": expanded["cover"],
            "cover_changed": False,
            "trash": [],
            "policy": "single-member",
        }

    kept_groups = [e for e in entries if e["member_id"] != target["member_id"]]
    old_cover = expanded["cover"]
    cover_changed = str(old_cover) == str(target["member_id"])
    new_cover = kept_groups[0]["member_id"] if kept_groups else None
    if not cover_changed:
        new_cover = old_cover

    reason = (
        f"只删除成员 {target['member_id']}（{target['label']}），其余 {len(kept_groups)} 张保持原样；"
        + ("原主图被删除，已由剩余成员接管主图。" if cover_changed and new_cover else "")
        + ("组内已无其他成员。" if not kept_groups else "")
    )

    result = {
        "removed": True,
        "deleted": target,
        "trash_entry": {
            "member_id": target["member_id"],
            "label": target["label"],
            "feature": target["feature"],
            "thumbnail": target["thumbnail"],
            "path": target["path"],
            "was_cover": cover_changed,
            "group_id": group.get("id") or group.get("group_id"),
        },
        "reason": reason,
        "remaining": kept_groups,
        "remaining_count": len(kept_groups),
        "cover": new_cover,
        "cover_changed": cover_changed,
        "group_emptied": not kept_groups,
        "policy": "single-member",
    }

    state = kwargs.get("state")
    if isinstance(state, dict) and state.get("groups"):
        result["state"] = state
        _delete_from_state(state, group.get("id") or group.get("group_id"), target["member_id"], result)
    else:
        result["applied"] = False
        result["applied_to_state"] = False
    return result


# ---------------------------------------------------------------------------
# 5. 缩略图按原图派生
# ---------------------------------------------------------------------------


def isd_thumb_derive(source=None, *extra, **kwargs) -> dict:
    """从原图派生缩略图：等比缩小，保持长宽比，不放大也不拉伸。

    参数可为路径字符串、物品字典或图片探测结果（含 ``width`` / ``height`` /
    ``phash``）。带 ``box=(w,h)`` 时按“装进盒子”等比缩放；缺省最长边 480。
    有 Pillow 且路径存在时同时返回内存中的缩略图（``image`` / ``bytes``），
    尺寸与宽高比都直接由原图算出，因此缩略图和原图始终对得上。
    """
    if source is None:
        return {
            "ok": False,
            "generated": False,
            "reason": "没有原图来源，缩略图必须由原图派生，拒绝生成占位图。",
            "policy": "derived-from-original",
        }

    path = None
    declared = {}
    if isinstance(source, (str, Path)):
        path = Path(source)
        declared["path"] = str(path)
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.exists():
            return {
                "ok": False,
                "generated": False,
                "reason": f"找不到可读的原图 {path}，无法派生缩略图。",
                "source": str(path),
                "policy": "derived-from-original",
            }
    elif isinstance(source, dict):
        declared = dict(source)
        if source.get("path"):
            candidate = Path(source["path"])
            path = candidate if candidate.exists() else None
    else:
        return {
            "ok": False,
            "generated": False,
            "reason": f"无法识别的原图来源：{type(source).__name__}。",
            "policy": "derived-from-original",
        }

    box = kwargs.get("box", extra[0] if extra else None)
    if isinstance(box, (list, tuple)) and len(box) == 2:
        box_w, box_h = max(1, _as_int(box[0]) or THUMB_BOX[0]), max(1, _as_int(box[1]) or THUMB_BOX[1])
    else:
        box_w, box_h = THUMB_BOX

    width = _as_int(declared.get("width"))
    height = _as_int(declared.get("height"))
    if (width is None or height is None) and path is not None:
        probed = _probe_image(path)
        if probed.get("readable"):
            width, height = probed["width"], probed["height"]
            declared.setdefault("phash", probed["phash"])
            declared.setdefault("sha256", probed["sha256"])
        else:
            return {
                "ok": False,
                "generated": False,
                "reason": f"原图不可读，无法派生缩略图：{probed.get('error')}",
                "source": str(path),
                "policy": "derived-from-original",
            }
    if width is None or height is None or width <= 0 or height <= 0:
        return {
            "ok": False,
            "generated": False,
            "reason": "缺少原图尺寸，无法按原图派生缩略图。",
            "source": str(path) if path else declared.get("path"),
            "policy": "derived-from-original",
        }

    scale = min(box_w / width, box_h / height, 1.0)
    thumb_w = max(1, int(round(width * scale)))
    thumb_h = max(1, int(round(height * scale)))
    aspect_src = width / height
    aspect_thumb = thumb_w / thumb_h

    derived = {
        "ok": True,
        "generated": True,
        "source": str(path) if path else declared.get("path"),
        "source_size": {"width": width, "height": height},
        "thumb_size": {"width": thumb_w, "height": thumb_h},
        "scale": round(scale, 4),
        "upscaled": False,
        "preserved_aspect": abs(aspect_src - aspect_thumb) <= 0.02,
        "mode": "contain",
        "policy": "derived-from-original",
        "feature": _feature_of(declared),
    }

    if path is not None:
        try:
            from PIL import Image

            with Image.open(path) as opened:
                image = opened.convert("RGB")
                thumb = image.resize((thumb_w, thumb_h), Image.LANCZOS)
            derived["image"] = thumb
            import io

            buffer = io.BytesIO()
            thumb.save(buffer, format="PNG")
            derived["bytes"] = buffer.getvalue()
            derived["preserved_aspect"] = abs(thumb_w / thumb_h - width / height) <= 0.02
        except Exception as exc:
            derived["ok"] = False
            derived["generated"] = False
            derived["reason"] = f"缩略图栅格化失败：{type(exc).__name__}: {exc}"

    return derived


# ---------------------------------------------------------------------------
# 6. 结果按可撤销
# ---------------------------------------------------------------------------


def _snapshot(state) -> dict:
    """变更前的业务状态副本；撤销栈本身由调用方维护，不进入快照。"""
    keep = (
        "items", "groups", "trash", "journal", "threshold", "mode", "warnings", "seq_counter",
    )
    return {key: copy.deepcopy(state.get(key)) for key in keep}


def _record_change(state, action, details=None):
    """写入审计日志 + 保存变更前快照，让之后的 undo 可以精确回退。"""
    state["baseline"] = _snapshot(state)
    seq = state.get("seq_counter", 0) + 1
    state["seq_counter"] = seq
    entry = {
        "seq": seq,
        "action": action,
        "details": details or {},
        "undoable": True,
    }
    state.setdefault("journal", []).append(entry)
    state.setdefault("undo", []).append({"seq": seq, "action": action, "snapshot": state["baseline"]})
    state["redo"] = []
    state["last_op"] = action
    state["pending_entry"] = entry
    return entry


def _finish_change(state, extra_details=None):
    """把变更后的状态摘要记进同一条日志，作为 replay 的落点。"""
    entry = state.pop("pending_entry", None)
    if entry is None:
        return None
    if extra_details:
        entry["details"].update(extra_details)
    entry["after_meta"] = {
        "item_count": len(state.get("items", [])),
        "group_count": len(state.get("groups", [])),
        "trash_count": len(state.get("trash", [])),
        "threshold": state.get("threshold"),
    }
    return entry


def _apply_state(state, snapshot):
    for key in ("items", "groups", "trash", "journal", "threshold", "mode", "warnings", "seq_counter"):
        if key in snapshot:
            state[key] = copy.deepcopy(snapshot[key])
    state["policy"] = _policy()


def isd_undo_result(state=None, *extra, **kwargs) -> dict:
    """撤销最近一次变更；可重复撤销，也可 redo。

    ``steps`` 指定退几步（默认 1）。返回 ``undone`` / ``redo_available`` /
    ``remaining_undo`` 和本次退掉的日志条目。
    """
    state = state if isinstance(state, dict) else {}
    steps = _as_int(kwargs.get("steps", extra[0] if extra else 1)) or 1
    steps = max(1, steps)

    if kwargs.get("redo") or kwargs.get("action") == "redo":
        return _redo_result(state, steps)

    undone = []
    redo_snapshot = _snapshot(state)

    for _ in range(steps):
        stack = state.get("undo") or []
        if not stack:
            break
        entry = stack.pop()
        snapshot = entry.get("snapshot") or {}
        _apply_state(state, snapshot)
        state["undo"] = stack
        state.setdefault("redo", []).append(
            {
                "seq": entry.get("seq"),
                "action": entry.get("action"),
                "snapshot": redo_snapshot,
            }
        )
        undone.append({"seq": entry.get("seq"), "action": entry.get("action")})
        redo_snapshot = _snapshot(state)

    if not undone:
        return {
            "undone": False,
            "action": None,
            "count": 0,
            "redo_available": bool(state.get("redo")),
            "remaining_undo": len(state.get("undo") or []),
            "reason": "没有可撤销的变更。",
            "policy": "undoable",
        }

    if state.get("journal"):
        last = state["journal"][-1]
        last["undone"] = True

    return {
        "undone": True,
        "action": undone[-1]["action"],
        "entries": undone,
        "count": len(undone),
        "redo_available": True,
        "remaining_undo": len(state.get("undo") or []),
        "remaining_redo": len(state.get("redo") or []),
        "reason": f"已撤销 {len(undone)} 步：{', '.join(e['action'] for e in undone)}。",
        "policy": "undoable",
    }


def _redo_result(state, steps):
    """反向撤销：把 redo 栈里的快照重新应用回去，同时把当前状态压回 undo 栈。"""
    redone = []
    for _ in range(steps):
        stack = state.get("redo") or []
        if not stack:
            break
        entry = stack.pop()
        restore = entry.get("snapshot") or {}
        back = _snapshot(state)
        _apply_state(state, restore)
        state["redo"] = stack
        state.setdefault("undo", []).append(
            {"seq": entry.get("seq"), "action": entry.get("action"), "snapshot": back}
        )
        redone.append({"seq": entry.get("seq"), "action": entry.get("action")})

    return {
        "undone": False,
        "redone": bool(redone),
        "action": redone[-1]["action"] if redone else None,
        "count": len(redone),
        "redo_available": bool(state.get("redo")),
        "remaining_undo": len(state.get("undo") or []),
        "remaining_redo": len(state.get("redo") or []),
        "reason": (
            f"已重做 {len(redone)} 步：{', '.join(e['action'] for e in redone)}。"
            if redone else "没有可重做的变更。"
        ),
        "policy": "undoable",
    }


def isd_feature_distance(feature_a=None, feature_b=None, *extra, **kwargs) -> int:
    """返回两张图特征之间的汉明距离（0 = 完全一致，64 = 完全不同）。

    参数可以是整数 / 十六进制字符串 / 物品字典 / 路径清单元素。
    只给一个参数时视为“与自身比较”，返回 0；特征缺失时返回 64，
    并由 ``isd_similarity_reason`` 给出“无法判定”的解释。
    ``kind="exact"`` 时只比较内容摘要：相同为 0，不同为 64。
    """
    kind = kwargs.get("kind")
    if not isinstance(kind, str):
        kind = extra[0] if extra and isinstance(extra[0], str) else "phash"
    kind = kind.lower()

    compare_self = feature_b is None
    if compare_self:
        feature_b = feature_a

    if kind in ("exact", "digest", "content"):
        key_a = _content_key_of(feature_a)
        key_b = _content_key_of(feature_b)
        if key_a is None or key_b is None:
            return HASH_BITS
        return 0 if key_a == key_b else HASH_BITS

    def _feat(value):
        return _feature_of(value)

    fa = _feat(feature_a)
    fb = _feat(feature_b)
    if compare_self and fa is not None:
        return 0
    return _distance_between(fa, fb)


def isd_similarity_reason(feature_a=None, feature_b=None, threshold=DEFAULT_THRESHOLD, *extra, **kwargs) -> dict:
    """给出“是否同组”的完整判定说明。

    返回字段包括 ``verdict``（similar / different / unknown）、``distance``、
    ``similarity``、``threshold``、``borderline``、``factors`` 和中文
    ``explanation``。判为 different 且接近阈值时，还会给出可操作的阈值建议。
    """
    threshold = _coerce_threshold(threshold)
    label_a = _label_of(feature_a)
    label_b = _label_of(feature_b) if feature_b is not None else label_a

    fa = _feature_of(feature_a)
    fb = _feature_of(feature_b)
    if feature_b is None:
        feature_b = feature_a
        fb = fa
        label_b = label_a
        self_compare = True
    else:
        self_compare = False

    missing = fa is None or fb is None
    if missing:
        distance = HASH_BITS
        similarity = 0.0
        verdict = "unknown"
        explanation = (
            "至少一张图缺少感知特征，无法用特征距离判定相似；"
            "请先补算特征，或改用 fallback（按内容摘要）处理。"
        )
        borderline = False
    else:
        distance = _hamming(fa, fb)
        similarity = _similarity_of(distance)
        borderline = threshold < distance <= threshold + NEAR_MISS_MARGIN
        if distance <= threshold:
            verdict = "similar"
            if self_compare:
                explanation = "与自身比较，特征距离为 0，因此判定为同一张图。"
            else:
                explanation = (
                    f"两张图的感知哈希相差 {distance} 位（共 {HASH_BITS} 位，"
                    f"相似度 {_percent(similarity)}），不超过阈值 {threshold} 位，"
                    "按特征距离判定为相似，归入同一组。"
                )
        else:
            verdict = "different"
            if borderline:
                explanation = (
                    f"两张图的感知哈希相差 {distance} 位，超过阈值 {threshold} 位 "
                    f"{distance - threshold} 位（相似度 {_percent(similarity)}），"
                    f"因此当前没有归组；属于边界样例，若业务允许可把阈值调到 "
                    f"{min(distance, HASH_BITS)} 位后再合并。"
                )
            else:
                explanation = (
                    f"两张图的感知哈希相差 {distance} 位（相似度 {_percent(similarity)}），"
                    f"超过阈值 {threshold} 位，判定为不同组。"
                )

    factors = [
        {
            "name": "特征类型",
            "value": "dHash 64 位感知哈希",
            "ok": not missing,
        },
        {
            "name": "汉明距离",
            "value": distance,
            "threshold": threshold,
            "max": HASH_BITS,
            "ok": not missing and distance <= threshold,
        },
        {
            "name": "相似度",
            "value": round(similarity, 4),
            "percent": _percent(similarity),
            "ok": not missing,
        },
        {
            "name": "阈值边界",
            "value": "接近阈值" if borderline else "常规",
            "ok": not borderline,
        },
    ]

    return {
        "verdict": verdict,
        "same_group": verdict == "similar",
        "distance": distance,
        "similarity": round(similarity, 4),
        "threshold": threshold,
        "hash_bits": HASH_BITS,
        "borderline": borderline,
        "self_compare": self_compare,
        "missing_feature": missing,
        "label_a": label_a,
        "label_b": label_b,
        "factors": factors,
        "explanation": explanation,
        "policy": "feature-distance",
    }


def _content_key_of(value):
    """读取精确内容摘要：sha256 / md5 / digest / content_key / 长十六进制 hash。"""
    if isinstance(value, dict):
        for key in ("sha256", "content_key", "digest", "md5", "blake2", "checksum"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip().lower()
        long_hash = value.get("hash")
        if isinstance(long_hash, str) and _DIGEST_RE.match(long_hash.strip()):
            return long_hash.strip().lower()
        return None
    if isinstance(value, (str, Path)):
        return None
    return None


# ---------------------------------------------------------------------------
# 装载 / 分组 / 渲染 / 校验
# ---------------------------------------------------------------------------


def _payload_of(payload):
    """把读取输入归一化为 (物品清单, 元信息)。支持 JSON 字符串 / 目录 / 清单文件。"""
    if payload is None:
        return [], {}
    if isinstance(payload, (list, tuple)):
        return list(payload), {}
    if isinstance(payload, dict):
        for key in MANIFEST_KEYS:
            if isinstance(payload.get(key), (list, tuple)):
                meta = {k: v for k, v in payload.items() if k not in MANIFEST_KEYS}
                return list(payload[key]), meta
        if any(k in payload for k in ("path", "phash", "dhash", "feature", "id")):
            return [payload], {}
        return [], dict(payload)
    if isinstance(payload, Path):
        payload = str(payload)
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return [], {}
        if text.startswith("{") or text.startswith("["):
            try:
                return _payload_of(json.loads(text))
            except json.JSONDecodeError:
                return [], {"warning": "清单 JSON 无法解析"}
        candidate = Path(text)
        if candidate.is_dir():
            found = sorted(
                p for p in candidate.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
            return [{"path": str(p)} for p in found], {"directory": str(candidate)}
        if candidate.is_file() and candidate.suffix.lower() in (".json", ".jsonl", ".txt"):
            try:
                return _payload_of(json.loads(candidate.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return [], {"warning": f"清单文件无法解析：{candidate}"}
        return [{"path": text}], {}
    return [], {"warning": f"无法识别的输入类型：{type(payload).__name__}"}


def _canonical_item(raw, index, probe=True):
    """把一条原始记录归一化为物品：id / path / feature / 尺寸 / 派生缩略图说明。"""
    if isinstance(raw, (str, Path)):
        raw = {"path": str(raw)}
    if not isinstance(raw, dict):
        return {
            "id": f"img{index + 1}",
            "name": str(raw),
            "path": None,
            "feature": _feature_of(raw),
            "thumbnail": None,
            "warnings": ["无法识别的物品记录"],
        }
    data = dict(raw)
    path_value = data.get("path")
    path = Path(path_value) if isinstance(path_value, (str, Path)) and str(path_value) else None

    item_id = data.get("id") or data.get("name")
    if not item_id and path is not None:
        item_id = path.name
    if not item_id:
        item_id = f"img{index + 1}"

    feature = _feature_of(data)
    width = _as_int(data.get("width"))
    height = _as_int(data.get("height"))
    warnings = []
    probed = None

    needs_probe = probe and path is not None and path.exists() and (
        feature is None or width is None or height is None
    )
    if needs_probe:
        probed = _probe_image(path)
        if probed.get("readable"):
            feature = probed["phash"] if feature is None else feature
            width = probed["width"] if width is None else width
            height = probed["height"] if height is None else height
            data.setdefault("sha256", probed["sha256"])
        else:
            warnings.append(f"图片不可读：{probed.get('error')}")

    thumb = data.get("thumbnail") or data.get("thumb")
    if isinstance(thumb, str):
        thumb = {"source": thumb}
    if not isinstance(thumb, dict):
        thumb = None
    if thumb is not None and (thumb.get("source") or thumb.get("source_size") or thumb.get("ok")):
        thumb = dict(thumb)
        thumb.setdefault("ok", True)
        thumb["policy"] = "derived-from-original"
    elif path is not None or (width and height):
        source = probed if probed is not None else {"path": str(path) if path else None, "width": width, "height": height}
        derived = isd_thumb_derive(source)
        thumb = {
            "source": derived.get("source"),
            "source_size": derived.get("source_size"),
            "thumb_size": derived.get("thumb_size"),
            "ok": derived.get("ok", False),
            "generated": derived.get("generated", False),
            "preserved_aspect": derived.get("preserved_aspect"),
            "policy": "derived-from-original",
        }
        if not derived.get("ok"):
            warnings.append(derived.get("reason", "缩略图无法由原图派生"))

    return {
        "id": str(item_id),
        "name": str(data.get("name") or item_id),
        "path": str(path) if path is not None else (str(path_value) if path_value else None),
        "feature": feature,
        "content_key": _content_key_of(data),
        "width": width,
        "height": height,
        "thumbnail": thumb,
        "group": None,
        "warnings": warnings,
    }


def _unique_items(raw_items, probe):
    items = []
    seen = {}
    for index, raw in enumerate(raw_items):
        item = _canonical_item(raw, index, probe=probe)
        base = item["id"]
        count = seen.get(base, 0) + 1
        seen[base] = count
        if count > 1:
            item["id"] = f"{base}#{count}"
        items.append(item)
    return items


class _UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, node):
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != root:
            self.parent[node], node = root, self.parent[node]
        return root

    def union(self, left, right):
        root_l, root_r = self.find(left), self.find(right)
        if root_l != root_r:
            self.parent[max(root_l, root_r)] = min(root_l, root_r)


def _cluster(items, threshold, mode="similarity"):
    """按特征距离做单链聚簇；缺特征或精确模式的物品按内容摘要分组。"""
    size = len(items)
    uf = _UnionFind(size)
    pairs = []

    if mode == "exact":
        keys = {}
        for index, item in enumerate(items):
            key = item.get("content_key")
            if key is None:
                continue
            if key in keys:
                uf.union(keys[key], index)
                pairs.append({"a": items[keys[key]]["id"], "b": item["id"], "kind": "exact", "distance": 0})
            else:
                keys[key] = index
    else:
        for left in range(size):
            if items[left].get("feature") is None:
                continue
            for right in range(left + 1, size):
                if items[right].get("feature") is None:
                    continue
                distance = _hamming(items[left]["feature"], items[right]["feature"])
                if distance <= threshold:
                    uf.union(left, right)
                    pairs.append({"a": items[left]["id"], "b": items[right]["id"], "distance": distance})

    clusters = {}
    for index in range(size):
        clusters.setdefault(uf.find(index), []).append(index)

    groups = []
    for position, (root, indexes) in enumerate(sorted(clusters.items())):
        members = [items[i] for i in sorted(indexes)]
        features = [m.get("feature") for m in members]
        known = [f for f in features if f is not None]
        if len(known) > 1:
            best = None
            for candidate in known:
                total = sum(_hamming(candidate, other) for other in known)
                if best is None or total < best[0] or (total == best[0] and candidate < best[1]):
                    best = (total, candidate)
            cover_feature = best[1]
            cover = next(m["id"] for m in members if m.get("feature") == cover_feature)
        else:
            cover = members[0]["id"]

        cover_feature = next((m.get("feature") for m in members if m["id"] == cover), None)
        member_distances = [_distance_between(m.get("feature"), cover_feature) for m in members]
        group_id = f"g{position + 1}"
        max_distance = max(member_distances) if member_distances else 0

        if len(members) == 1:
            explanation = (
                f"{members[0]['id']} 与库内其他图片的特征距离都超过阈值 {threshold} 位，"
                "因此单独成组。"
                if mode != "exact" else
                f"{members[0]['id']} 的内容摘要唯一，单独成组。"
            )
        else:
            explanation = (
                f"{len(members)} 张图通过特征距离（阈值 {threshold} 位）连成一簇；"
                f"主图 {cover} 是组内到其余成员距离之和最小的图，"
                f"组内距主图最远 {max_distance} 位（相似度 {_percent(_similarity_of(max_distance))}）。"
            )

        for index in indexes:
            items[index]["group"] = group_id

        groups.append(
            {
                "id": group_id,
                "cover": cover,
                "members": [m["id"] for m in members],
                "size": len(members),
                "threshold": threshold,
                "max_distance": max_distance,
                "avg_similarity": round(
                    sum(_similarity_of(d) for d in member_distances) / len(member_distances), 4
                ) if member_distances else 1.0,
                "explanation": explanation,
                "pairs": [p for p in pairs if any(p["a"] == m["id"] for m in members) and any(p["b"] == m["id"] for m in members)],
                "policy": "member-expandable",
            }
        )
    return groups


def _build_state(items, threshold, mode="similarity"):
    state = _empty_state()
    state["items"] = copy.deepcopy(items)
    state["threshold"] = threshold
    state["mode"] = mode
    for item in state["items"]:
        item["group"] = None
        state["warnings"].extend(item.get("warnings", []))
    state["groups"] = _cluster(state["items"], threshold, mode)
    state["journal"] = []
    state["undo"] = []
    state["redo"] = []
    state["seq_counter"] = 0
    return state


def load_imgdedup(payload=None, *extra, **kwargs):
    """装载图片清单并算出特征，返回可继续操作的初始状态（不分组）。

    - 接受 JSON 字符串 / JSON 文件 / 图片目录 / 物品列表 / 物品字典；
    - 图片存在且有 Pillow 时补算 64 位特征与内容摘要，缩略图说明由原图派生；
    - 无法识别的记录保留下来并给出 warning，不会被静默丢弃。
    """
    raw_items, meta = _payload_of(payload)
    threshold = _coerce_threshold(
        kwargs.get("threshold", meta.get("threshold", extra[0] if extra and _as_int(extra[0]) is not None else DEFAULT_THRESHOLD))
    )
    mode = str(kwargs.get("mode", meta.get("mode", "similarity"))).lower()
    if mode not in ("similarity", "exact"):
        mode = "similarity"
    probe = bool(kwargs.get("probe", True))

    state = _empty_state()
    state["items"] = _unique_items(raw_items, probe)
    state["threshold"] = threshold
    state["mode"] = mode
    state["warnings"] = [meta["warning"]] if meta.get("warning") else []
    for item in state["items"]:
        state["warnings"].extend(item.get("warnings", []))
    state["groups"] = []
    state["baseline"] = _snapshot(state)
    return state


def build_imgdedup(payload=None, *extra, **kwargs):
    """按特征距离分组，生成主图、成员列表与逐组解释；变更可撤销。

    传入 ``load_imgdedup`` 的结果或原始清单均可。返回的状态里每个组都保留
    完整成员，主图只是展示代表，不会吞掉其余图片。
    """
    if isinstance(payload, dict) and "items" in payload and "policy" in payload:
        state = copy.deepcopy(payload)
        state.setdefault("groups", [])
        state.setdefault("trash", [])
        state.setdefault("journal", [])
        state.setdefault("undo", [])
        state.setdefault("redo", [])
        state.setdefault("seq_counter", 0)
    else:
        state = load_imgdedup(payload, *extra, **kwargs)
        state["journal"] = []
        state["undo"] = []
        state["redo"] = []
        state["seq_counter"] = 0

    threshold = _coerce_threshold(kwargs.get("threshold", state.get("threshold", DEFAULT_THRESHOLD)))
    mode = str(kwargs.get("mode", state.get("mode", "similarity"))).lower()
    if mode not in ("similarity", "exact"):
        mode = state.get("mode", "similarity")

    _record_change(
        state,
        "group",
        {"threshold": threshold, "mode": mode, "reason": "按特征距离重新分组"},
    )
    state["threshold"] = threshold
    state["mode"] = mode
    for item in state["items"]:
        item["group"] = None
    state["groups"] = _cluster(state["items"], threshold, mode)
    _finish_change(state)
    return state


def _state_groups(state):
    """把 state 中的组 + 物品连接成可渲染的组（含完整成员）。"""
    by_id = {item["id"]: item for item in state.get("items", [])}
    trash_ids = {entry.get("id") for entry in state.get("trash", [])}
    rendered = []
    for group in state.get("groups", []):
        members = [by_id[mid] for mid in group.get("members", []) if mid in by_id and mid not in trash_ids]
        cover = group.get("cover")
        if cover not in {m["id"] for m in members}:
            cover = members[0]["id"] if members else None
        rendered.append({"group": group, "members": members, "cover": cover})
    return rendered


def _explain_members(group, members):
    cover = group.get("cover")
    cover_feature = next((m.get("feature") for m in members if m["id"] == cover), None)
    out = []
    for member in members:
        reason = isd_similarity_reason(
            {"id": member["id"], "phash": member.get("feature")},
            {"id": cover, "phash": cover_feature},
            threshold=group.get("threshold", DEFAULT_THRESHOLD),
        )
        out.append(
            {
                "member_id": member["id"],
                "label": member.get("name") or member["id"],
                "path": member.get("path"),
                "feature": member.get("feature"),
                "thumbnail": member.get("thumbnail"),
                "thumbnail_source": (member.get("thumbnail") or {}).get("source"),
                "role": "cover" if member["id"] == cover else "member",
                "distance_to_cover": reason["distance"],
                "similarity": reason["similarity"],
                "explanation": reason["explanation"],
                "verdict": reason["verdict"],
                "borderline": reason["borderline"],
            }
        )
    return out


def render_imgdedup(state=None, *extra, **kwargs):
    """输出 UI 视图：每组默认折叠只露主图，但每个成员都可展开点开。

    ``expand`` 可指定组 id 或 ``"all"``；``member`` 可指定某成员输出距离明细。
    视图中的缩略图只引用由原图派生的结果，并带上来源，避免缩略图与原件对不上。
    """
    if not isinstance(state, dict):
        state = build_imgdedup(state, *extra, **kwargs)
    elif "groups" not in state or not state.get("groups"):
        state = build_imgdedup(state, *extra, **kwargs)
    expand = kwargs.get("expand", extra[0] if extra else None)
    expand_all = isinstance(expand, str) and expand.lower() in ("all", "*", "全部")
    expand_ids = set()
    if isinstance(expand, str) and not expand_all:
        expand_ids.add(expand)
    elif isinstance(expand, (list, tuple, set)):
        expand_ids.update(str(value) for value in expand)
    selected_member = kwargs.get("member")

    groups_view = []
    for entry in _state_groups(state):
        group = entry["group"]
        members = _explain_members(group, entry["members"])
        expanded = expand_all or group["id"] in expand_ids
        cover = next((m for m in members if m["role"] == "cover"), members[0] if members else None)
        groups_view.append(
            {
                "group_id": group["id"],
                "collapsed": not expanded,
                "cover": cover["member_id"] if cover else None,
                "collapsed_view": [cover["member_id"]] if cover else [],
                "expanded": expanded,
                "members": members,
                "member_ids": [m["member_id"] for m in members],
                "expandable": len(members) > 1,
                "expand_available": True,
                "size": len(members),
                "thumbnail_ok": all(
                    (m.get("thumbnail") or {}).get("ok", False) for m in members
                ),
                "explanation": group.get("explanation"),
                "avg_similarity": group.get("avg_similarity"),
                "threshold": group.get("threshold"),
                "delete_policy": "single-member",
                "single_delete_available": True,
                "selected": selected_member if selected_member in {m["member_id"] for m in members} else None,
            }
        )

    total_members = sum(g["size"] for g in groups_view)
    undo_depth = len(state.get("undo") or [])
    return {
        "groups": groups_view,
        "group_count": len(groups_view),
        "items_in_groups": total_members,
        "trashed": len(state.get("trash", [])),
        "threshold": state.get("threshold", DEFAULT_THRESHOLD),
        "mode": state.get("mode", "similarity"),
        "undo_depth": undo_depth,
        "undo_available": undo_depth > 0,
        "redo_available": bool(state.get("redo")),
        "warnings": list(state.get("warnings", []))[:10],
        "policy": _policy(),
        "summary": (
            f"共 {total_members} 张图，分为 {len(groups_view)} 组；"
            f"每组可展开查看全部成员，删除只影响组内单张，最近 {undo_depth} 步可撤销。"
            if groups_view else "暂无图片可分组。"
        ),
        "state": state,
    }


def _check(name, ok, detail=None):
    return {"check": name, "ok": bool(ok), "detail": detail}


def validate_imgdedup(state=None, *extra, **kwargs):
    """检查六条业务约定是否真的成立，返回逐项结论与问题列表。

    不做真实文件 IO：只验证状态自洽性（成员完整、主图属于组、缩略图派生有来源、
    删除只单删、组有解释、变更可撤销）。
    """
    if not isinstance(state, dict) or "groups" not in state:
        state = build_imgdedup(state, *extra, **kwargs)

    items = state.get("items", [])
    groups = state.get("groups", [])
    ids = [item["id"] for item in items]
    trash_ids = {t.get("id") for t in state.get("trash", [])}
    issues = []

    duplicated_ids = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated_ids:
        issues.append(f"物品 id 重复：{duplicated_ids[:5]}")

    live = [i for i in ids if i not in trash_ids]
    grouped = set()
    empty_or_unknown = set()
    for group in groups:
        members = list(group.get("members") or [])
        grouped.update(members)
        if not members:
            empty_or_unknown.add(group.get("id"))
            issues.append(f"组 {group.get('id')} 没有成员，却仍出现在结果中")
        if group.get("cover") not in members:
            issues.append(f"组 {group.get('id')} 的主图不在成员列表中")
        if group.get("size") != len(members):
            issues.append(f"组 {group.get('id')} 的 size 与成员数不一致")
        if not group.get("explanation"):
            issues.append(f"组 {group.get('id')} 缺少相似度说明")
        for member_id in members:
            if member_id not in ids:
                issues.append(f"组 {group.get('id')} 引用了不存在的成员 {member_id}")

    missing = [i for i in live if i not in grouped]
    if missing:
        issues.append(f"{len(missing)} 张图没有分进任何组：{missing[:5]}")
    double = [i for i in live if sum(i in (g.get("members") or []) for g in groups) > 1]
    if double:
        issues.append(f"{len(double)} 张图出现在多个组：{double[:5]}")

    thumb_missing = [i["id"] for i in items if not i.get("thumbnail")]
    thumb_underived = [
        i["id"] for i in items
        if i.get("thumbnail") and not (i["thumbnail"].get("source") or i["thumbnail"].get("source_size"))
    ]
    thumb_bad = [
        i["id"] for i in items
        if i.get("thumbnail") and not i["thumbnail"].get("ok", True)
    ]
    if thumb_bad:
        issues.append(
            f"{len(thumb_bad)} 张图的缩略图无法由原图派生（原图不可读或缺失）：{thumb_bad[:5]}"
        )
    if thumb_underived:
        issues.append(f"{len(thumb_underived)} 张图的缩略图没有标注原图来源：{thumb_underived[:5]}")
    if thumb_missing:
        issues.append(f"{len(thumb_missing)} 张图完全没有派生缩略图：{thumb_missing[:5]}")

    member_total = sum(len(g.get("members") or []) for g in groups)
    checks = [
        _check("similar_by_feature_distance", all(
            g.get("threshold") == state.get("threshold", DEFAULT_THRESHOLD) for g in groups
        ), "所有分组沿用同一阈值"),
        _check("group_members_expandable", member_total == len(grouped) and not double, "每组保留完整成员且互不重叠"),
        _check("delete_single_member", "trash" in state and len(items) == len(live) + len(trash_ids), "删除只进回收站，不破坏组结构"),
        _check("decision_explained", all(g.get("explanation") for g in groups), "每组都有相似度说明"),
        _check("thumbnail_derived", not thumb_underived and not thumb_missing, "缩略图均标注原图来源"),
        _check("result_undoable", not state.get("journal") or bool(state.get("undo")), "每次变更都有快照"),
        _check("thumbnails_render", not thumb_bad, "缩略图全部由原图成功派生"),
    ]

    return {
        "ok": not issues and all(c["ok"] for c in checks),
        "checks": checks,
        "issues": issues,
        "item_count": len(items),
        "group_count": len(groups),
        "member_total": member_total,
        "trash_count": len(trash_ids),
        "policy": _policy(),
        "summary": (
            "全部约定通过校验。"
            if not issues and all(c["ok"] for c in checks)
            else f"发现 {len(issues)} 个问题：" + "；".join(issues[:5])
        ),
    }


def metrics_imgdedup(state=None, *extra, **kwargs):
    """去重效果指标：组数、重复张数、平均相似度、可撤销深度等。"""
    if not isinstance(state, dict) or "groups" not in state:
        state = build_imgdedup(state, *extra, **kwargs)
    items = state.get("items", [])
    groups = state.get("groups", [])
    sizes = [g.get("size", len(g.get("members") or [])) for g in groups]
    involved = sum(sizes)
    duplicate_items = sum(max(0, s - 1) for s in sizes)
    avg_similarity = (
        round(sum(g.get("avg_similarity", 0) for g in groups) / len(groups), 4) if groups else None
    )
    thumb_ok = sum(
        1 for item in items
        if (item.get("thumbnail") or {}).get("ok", False)
    )
    return {
        "total_images": len(items),
        "groups": len(groups),
        "items_in_groups": involved,
        "duplicate_images": duplicate_items,
        "dedup_ratio": round(duplicate_items / len(items), 4) if items else 0.0,
        "singleton_groups": sum(1 for s in sizes if s == 1),
        "largest_group": max(sizes) if sizes else 0,
        "avg_group_similarity": avg_similarity,
        "threshold": state.get("threshold", DEFAULT_THRESHOLD),
        "mode": state.get("mode", "similarity"),
        "thumbnails_derived": thumb_ok,
        "thumbnails_total": len(items),
        "journal_steps": len(state.get("journal", [])),
        "undo_depth": len(state.get("undo", [])),
        "redo_depth": len(state.get("redo", [])),
        "trash_count": len(state.get("trash", [])),
        "policy": _policy(),
    }


def audit_imgdedup(state=None, *extra, **kwargs):
    """审计每一次分组 / 删除 / 阈值调整是否可解释、可回退。"""
    if not isinstance(state, dict) or "groups" not in state:
        state = build_imgdedup(state, *extra, **kwargs)
    journal = state.get("journal", [])
    entries = [
        {
            "seq": entry.get("seq"),
            "action": entry.get("action"),
            "undoable": bool(entry.get("undoable", True)),
            "has_reason": bool(entry.get("details", {}).get("reason") or entry.get("action") == "group"),
            "details": entry.get("details", {}),
        }
        for entry in journal
    ]
    unexplained_groups = [g.get("id") for g in state.get("groups", []) if not g.get("explanation")]
    unexplained_members = [
        item["id"] for item in state.get("items", [])
        if item.get("group") is None and item["id"] not in {t.get("id") for t in state.get("trash", [])}
    ]
    ok = (
        not unexplained_groups
        and not unexplained_members
        and all(e["undoable"] for e in entries)
    )
    return {
        "ok": ok,
        "entries": entries,
        "entry_count": len(entries),
        "unexplained_groups": unexplained_groups,
        "ungrouped_items": unexplained_members,
        "undoable_actions": sum(1 for e in entries if e["undoable"]),
        "undo_depth": len(state.get("undo", [])),
        "summary": (
            "所有分组与删除均有说明，且可撤销。"
            if ok else "存在未说明的分组或不可撤销的变更。"
        ),
        "policy": _policy(),
    }


def fallback_imgdedup(payload=None, *extra, **kwargs):
    """特征缺失时的兜底：按内容摘要（sha256）判定完全重复，仍保留单删与撤销。

    返回状态 ``mode="exact"``，并明确记录为什么降级；没有摘要的图片各自成组，
    不会因为缺特征而被误判成“相似”或直接吞掉。
    """
    kwargs = dict(kwargs)
    kwargs.setdefault("mode", "exact")
    state = build_imgdedup(payload, *extra, **kwargs)
    state["mode"] = "exact"
    state["fallback"] = True
    state["warnings"].append(
        "感知特征不足，已降级为内容摘要（sha256）精确去重；仅合并字节级相同的图片。"
    )
    exact_groups = [g for g in state["groups"] if g.get("size", 0) > 1]
    return {
        "state": state,
        "mode": "exact",
        "degraded": True,
        "reason": state["warnings"][-1],
        "groups": state["groups"],
        "group_count": len(state["groups"]),
        "exact_duplicate_groups": len(exact_groups),
        "policy": _policy(),
        "journal": state.get("journal", []),
        "undo_available": bool(state.get("undo")),
    }


def determinism_imgdedup(payload=None, *extra, **kwargs):
    """同一输入重复分组，验证结果与顺序完全一致；返回稳定摘要供回归比对。"""
    runs = max(1, _as_int(kwargs.get("runs", extra[0] if extra else 3)) or 3)
    if isinstance(payload, dict) and "items" in payload and payload.get("groups"):
        payload = {"items": payload["items"], "threshold": payload.get("threshold"), "mode": payload.get("mode")}
    signatures = []
    states = []
    for _ in range(runs):
        state = build_imgdedup(copy.deepcopy(payload), **{k: v for k, v in kwargs.items() if k != "runs"})
        states.append(state)
        signature = json.dumps(
            {
                "items": [[i["id"], i.get("feature"), i.get("group")] for i in state["items"]],
                "groups": [[g["id"], g["cover"], g["members"], g["explanation"]] for g in state["groups"]],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        signatures.append(signature)
    digest = hashlib.sha256(signatures[0].encode("utf-8")).hexdigest() if signatures else None
    stable = len(set(signatures)) == 1
    return {
        "deterministic": stable,
        "runs": runs,
        "digest": digest,
        "group_count": len(states[0]["groups"]) if states else 0,
        "item_count": len(states[0]["items"]) if states else 0,
        "summary": (
            f"{runs} 次分组结果完全一致（摘要 {digest[:12]}…）。"
            if stable else "重复运行得到不同结果，分组不稳定。"
        ),
        "policy": _policy(),
    }


def replay_imgdedup(state=None, *extra, **kwargs):
    """从物品与阈值重放分组，并与当前结果对照，确认可复现、可审计。"""
    if isinstance(state, dict) and "items" in state:
        snapshot = state
    else:
        snapshot = build_imgdedup(state, *extra, **kwargs)
    rebuilt = _build_state(
        snapshot.get("items", []),
        _coerce_threshold(snapshot.get("threshold", DEFAULT_THRESHOLD)),
        snapshot.get("mode", "similarity"),
    )
    current_groups = [
        {"id": g["id"], "cover": g.get("cover"), "members": list(g.get("members") or [])}
        for g in snapshot.get("groups", [])
    ]
    replayed_groups = [
        {"id": g["id"], "cover": g.get("cover"), "members": list(g.get("members") or [])}
        for g in rebuilt.get("groups", [])
    ]
    journal = snapshot.get("journal", [])
    return {
        "replayed": True,
        "match": current_groups == replayed_groups,
        "journal_steps": len(journal),
        "actions": [entry.get("action") for entry in journal],
        "groups_replayed": len(replayed_groups),
        "items_replayed": len(rebuilt.get("items", [])),
        "threshold": snapshot.get("threshold", DEFAULT_THRESHOLD),
        "mode": snapshot.get("mode", "similarity"),
        "undo_depth": len(snapshot.get("undo", [])),
        "summary": (
            f"重放 {len(journal)} 步日志得到 {len(replayed_groups)} 组，与当前结果"
            + ("一致。" if current_groups == replayed_groups else "不一致，请检查日志。")
        ),
        "policy": _policy(),
    }
