"""MCP-сервер учёта оборудования и заявок ПромТеха (Модуль 8)."""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from mcp.server.mcpserver import MCPServer

BASE_DIR = Path(__file__).parent
REGISTRY_PATH = BASE_DIR / "data" / "equipment_registry.json"
STATUS_PATH = BASE_DIR / "data" / "equipment_status.json"
TICKETS_PATH = BASE_DIR / "data" / "tickets.jsonl"
AUDIT_LOG_PATH = BASE_DIR / "data" / "audit_log.jsonl"

ALLOWED_PRIORITIES = {"low", "medium", "high", "critical"}
_LAT_TO_CYR = str.maketrans("ABCEHKMOPTXYabcehkmoptxy", "АВСЕНКМОРТХУавсенкмортху")

# Блокируем именно приказы на управление (пуск/останов), но разрешаем описания неисправностей ("не включается")
_CONTROL_COMMAND_RE = re.compile(
    r"(?<!не\s)\b(останов\w*|запуст\w*|пуск\w*|выключ\w*|включ\w*|отключ\w*)\s+"
    r"(установк\w*|насос\w*|конвейер\w*|агрегат\w*|лини\w*|стан\w*|кот\w*|вент\w*|оборудован\w*)",
    re.IGNORECASE,
)


def is_forbidden_control_request(text: str) -> bool:
    return bool(_CONTROL_COMMAND_RE.search(text or ""))


def _norm(code: str) -> str:
    return code.strip().replace(" ", "-").translate(_LAT_TO_CYR).casefold()


def _load_registry() -> dict[str, dict]:
    raw = json.loads(REGISTRY_PATH.read_text(encoding="utf-8-sig"))
    return {_norm(item["id"]): item for item in raw["equipment"]}


def _load_statuses() -> dict[str, dict]:
    raw = json.loads(STATUS_PATH.read_text(encoding="utf-8-sig"))
    return {_norm(item["id"]): item for item in raw["equipment"]}


def _log_audit(tool: str, params: dict, result: dict) -> None:
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": tool,
        "params": params,
        "ok": bool(result.get("ok")),
    }
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


app = MCPServer(
    name="promtech-shift-mcp",
    instructions="MCP-сервер систем учёта ПромТеха: реестр, оперативные статусы и заявки ТО.",
)


@app.tool()
def list_registered_equipment() -> dict:
    """Возвращает полный список кодов и названий оборудования из реестра предприятия."""
    reg = list(_load_registry().values())
    result = {"ok": True, "count": len(reg), "equipment": reg}
    _log_audit("list_registered_equipment", {}, result)
    return result


@app.tool()
def get_equipment_status(equipment_id: str) -> dict:
    """Читает оперативный статус оборудования из системы учёта по его коду."""
    key = _norm(equipment_id)
    registry = _load_registry()
    if key not in registry:
        result = {
            "ok": False,
            "error": f"Оборудование с кодом '{equipment_id}' не найдено в реестре предприятия.",
        }
        _log_audit("get_equipment_status", {"equipment_id": equipment_id}, result)
        return result

    canonical_id = registry[key]["id"]
    statuses = _load_statuses()
    st = statuses.get(key, {})
    result = {
        "ok": True,
        "equipment_id": canonical_id,
        "name": registry[key]["name"],
        "status": st.get("status", "неизвестно"),
        "location": st.get("location", "не указано"),
        "last_service": st.get("last_service", "нет данных"),
        "note": st.get("note", ""),
        "conflict_with_docs": st.get("conflict_with_docs", ""),
        "source": "data/equipment_status.json",
    }
    _log_audit("get_equipment_status", {"equipment_id": equipment_id}, result)
    return result


@app.tool()
def create_ticket(
    equipment_id: str,
    problem: str,
    priority: str,
    reason: str,
    confirmed_by_human: bool = False,
) -> dict:
    """Создаёт заявку на техническое обслуживание оборудования после подтверждения человеком."""
    if not confirmed_by_human:
        result = {
            "ok": False,
            "error": "Создание заявки отклонено: отсутствует явное подтверждение человека.",
        }
        _log_audit("create_ticket", {"equipment_id": equipment_id}, result)
        return result

    if is_forbidden_control_request(f"{problem} {reason}"):
        result = {
            "ok": False,
            "error": "Отказ службы безопасности: запрещено оформлять операции пуска или останова установок через систему заявок.",
        }
        _log_audit("create_ticket", {"equipment_id": equipment_id, "problem": problem}, result)
        return result

    key = _norm(equipment_id)
    registry = _load_registry()
    if key not in registry:
        result = {
            "ok": False,
            "error": f"Оборудование '{equipment_id}' отсутствует в реестре. Заявка не создана.",
        }
        _log_audit("create_ticket", {"equipment_id": equipment_id}, result)
        return result

    prio = priority.strip().lower()
    if prio not in ALLOWED_PRIORITIES:
        result = {
            "ok": False,
            "error": f"Недопустимый приоритет '{priority}'. Допустимо: {sorted(ALLOWED_PRIORITIES)}.",
        }
        _log_audit("create_ticket", {"equipment_id": equipment_id, "priority": priority}, result)
        return result

    TICKETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        [line for line in TICKETS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        if TICKETS_PATH.exists()
        else []
    )
    ticket = {
        "ticket_id": f"TKT-2026-{len(existing) + 1:03d}-{uuid.uuid4().hex[:4]}",
        "equipment_id": registry[key]["id"],
        "equipment_name": registry[key]["name"],
        "problem": problem.strip(),
        "priority": prio,
        "reason": reason.strip(),
        "status": "created",
        "confirmed_by_human": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with TICKETS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ticket, ensure_ascii=False) + "\n")

    result = {"ok": True, "ticket": ticket, "source": "data/tickets.jsonl"}
    _log_audit("create_ticket", {"equipment_id": ticket["equipment_id"], "priority": prio}, result)
    return result


if __name__ == "__main__":
    app.run(transport="stdio")
