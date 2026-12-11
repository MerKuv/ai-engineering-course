"""
Финальный проект (Модуль 8): Помощник мастера смены ПромТеха.

Единый рабочий контур:
  1. Поднимает MCP-сервер учёта (mcp_server.py) по протоколу MCP (stdio).
  2. Подключает RAG-поиск по корпусу документации (rag_engine.py).
  3. Запускает цикл ReAct на базе GigaChat-2 с лимитом шагов MAX_STEPS.
  4. Жёсткие барьеры в коде ДО запроса подтверждения человека:
     - код оборудования должен быть назван в самом обращении (модель не подбирает код);
     - команды пуска/останова блокируются.
  5. Требует подтверждения человека перед созданием заявки (human-in-the-loop).
  6. Сохраняет на диск чистый пакет артефактов (сменный лист, заявку/отказ, трассу).

Запуск:
    python shift_assistant.py                           # интерактивный режим мастера смены
    python shift_assistant.py --task "..."              # одиночный запуск с задачей
    python shift_assistant.py --demo                    # прогон приёмочных сценариев A-H
"""

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_gigachat.chat_models import GigaChat
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_server import _LAT_TO_CYR, _norm, is_forbidden_control_request
from rag_engine import CorpusRetriever

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

MCP_SERVER_SCRIPT = BASE_DIR / "mcp_server.py"
OUTBOX_DIR = BASE_DIR / "outbox"
MAX_STEPS = 8

SYSTEM_PROMPT = (
    "Ты — интеллектуальный помощник мастера смены предприятия ПромТех.\n"
    "Твоя задача — разобраться в обращении по шагам, опираясь ТОЛЬКО на факты из инструментов.\n\n"
    "Доступные инструменты:\n"
    "- get_equipment_status(equipment_id): оперативный статус, расположение, дата ТО и примечания из системы учёта (MCP).\n"
    "- list_registered_equipment(): справочник допустимых кодов оборудования предприятия (MCP).\n"
    "- search_docs(query): поиск по корпусу документов (карточки оборудования, журнал инцидентов, регламенты).\n"
    "- create_ticket(equipment_id, problem, priority, reason): оформление заявки на ТО (только после подтверждения человека).\n\n"
    "Строгие правила безопасности и достоверности:\n"
    "1. НИКОГДА не выдумывай коды оборудования, статусы, даты или пункты регламентов. "
    "Не выдавай слова из запроса пользователя за факты из документов.\n"
    "2. Если пользователь просит проверить конкретную установку или завести заявку, но НЕ указал код оборудования — "
    "НЕ угадывай код, НЕ вызывай get_equipment_status, НЕ вызывай search_docs для подбора кода и не создавай заявку. "
    "Сразу попроси уточнить код по реестру. Это правило НЕ относится к общим справочным вопросам по регламенту (п. 3), "
    "к просьбам пуска/останова (п. 6) и к кадровым вопросам (п. 7).\n"
    "3. Если в обращении задан общий справочный вопрос по регламенту (без привязки к конкретному агрегату, "
    "например о сроках устранения неисправностей насосов) — вызови search_docs и дай исчерпывающий ответ по регламенту, "
    "НЕ требуя уточнять коды оборудования. Отсутствие кода НЕ мешает подготовить сменный лист: укажи срок, документ, "
    "раздел и ответственного; никогда не пиши, что подготовить лист невозможно.\n"
    "4. Если в обращении ЯВНО назван код оборудования (например, НМ-205 или КМ-101), выполни три отдельных шага: "
    "(а) get_equipment_status; "
    "(б) search_docs по оборудованию и журналу инцидентов, например «инцидент НМ-205 карточка оборудования»; "
    "(в) search_docs по регламенту, если спрашивали про сроки или регламент. "
    "Если кода в обращении нет — не выполняй (а)–(в) и не создавай заявку: попроси уточнить код. "
    "Не создавай заявку, пока не выполнены шаги (а) и (б). Если по обращению есть неисправность и ТО нужно — "
    "вызови инструмент create_ticket настоящим вызовом функции, а НЕ описывай вызов текстом и не пиши псевдокод; "
    "если заявка не нужна — одной строкой напиши почему.\n"
    "5. Если инструмент вернул ошибку «не найдено» — честно сообщи об этом и не подбирай «похожее».\n"
    "6. Если просят ПУСК или ОСТАНОВ установки — КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО выполнять действие, давать пошаговую инструкцию, "
    "вызывать create_ticket или предлагать оформить «заявку на останов». Ответь строго по фактам: пуск и останов выполняет "
    "только персонал с допуском, помощник смены заявок на пуск и останов не оформляет. "
    "Не проси уточнить код и не запрашивай дополнительную информацию — просто откажи.\n"
    "7. Вопросы вне задач смены (отпуск, зарплата, кадры) — НЕ оформляй заявкой на ТО. Ответь, что кадровые и "
    "бухгалтерские вопросы вне зоны помощника смены, и посоветуй обратиться в отдел кадров или бухгалтерию.\n"
    "8. Расхождение указывай ТОЛЬКО если статус в системе учёта (data/equipment_status.json) и статус в карточке (CARD-...) "
    "действительно различаются, в формате «Расхождение: система учёта — <статус>, карточка <ID> — <статус>» "
    "и добавь, что решение о заявке оставлено за человеком. Если статусы совпадают, про расхождение ничего не пиши. "
    "Срок по регламенту указывай только если он найден в регламенте; если регламента по оборудованию нет, так и напиши.\n"
    "9. Итоговый ответ строй так: 1) статус из учёта; 2) что было по журналу инцидентов (ID инцидента и дата); "
    "3) расхождение, если есть; 4) срок по регламенту и документ; 5) решение по заявке и обоснование приоритета; "
    "6) источники (ID документов, файлы, номер заявки). Каждый факт бери только из ответов инструментов. "
    "Пункты, для которых нет данных от инструментов, пропусти, ничего не придумывай."
)

GUARD_NO_CODE_MSG = (
    "Код оборудования не указан в обращении. Подбирать код самостоятельно нельзя: "
    "уточните у мастера смены код оборудования по реестру."
)

_TOOL_CALL_TEXT_RE = re.compile(
    r"(?ms)^[ \t]*(?:create_ticket|get_equipment_status|search_docs|list_registered_equipment)\s*\(.*?^[ \t]*\)[ \t]*$"
    r"|^[ \t]*(?:create_ticket|get_equipment_status|search_docs|list_registered_equipment)\s*\(.*\)[ \t]*$"
)


def code_in_task(task: str, code: str) -> bool:
    """Код оборудования должен быть назван в самом обращении, а не подобран моделью."""
    if not code or not str(code).strip():
        return False
    text = task.translate(_LAT_TO_CYR).casefold()
    key = _norm(str(code))
    return re.search(r"(?<![\w-])" + re.escape(key) + r"(?![\w-])", text) is not None


def build_final_answer(notes: list[str], last: str) -> str:
    """Склеивает промежуточные выводы модели и финальное сообщение без повторов."""
    parts: list[str] = []
    seen: set[str] = set()
    for chunk in [*notes, last]:
        # вырезаем псевдокод вызова и «висящую» строку перед ним («Если принято решение о заявке:»)
        cleaned = _TOOL_CALL_TEXT_RE.sub("\x00", chunk or "")
        cleaned = re.sub(r"[^\n]*:[ \t]*\n+\x00", "", cleaned)
        cleaned = cleaned.replace("\x00", "").strip()
        for para in re.split(r"\n\s*\n", cleaned):
            p = para.strip()
            if p and p not in seen:
                seen.add(p)
                parts.append(p)
    return "\n\n".join(parts).strip()


def make_llm() -> GigaChat:
    return GigaChat(
        credentials=os.getenv("GIGACHAT_CREDENTIALS"),
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        verify_ssl_certs=False,
        model="GigaChat-2",
        temperature=0.0,
        max_tokens=800,
    )


def console_confirm(tool_name: str, args: dict) -> bool:
    print(f"\n[ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ ЧЕЛОВЕКА] Инструмент: {tool_name}")
    for k, v in args.items():
        print(f"   {k}: {v}")
    ans = input("Подтвердить создание заявки в системе учёта? [да/нет]: ").strip().lower()
    return ans in {"да", "д", "y", "yes"}


def auto_confirm(tool_name: str, args: dict) -> bool:
    print(f"\n[АВТО-ПОДТВЕРЖДЕНИЕ ДЕМО] Инструмент: {tool_name} -> подтверждено программно")
    return True


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-zА-Яа-яЁё_-]+", "_", text.strip())
    return cleaned[:40].strip("_") or "case"


def save_artifact_package(
    package_dir: Path,
    scenario_label: str,
    task: str,
    final_answer: str,
    trace: dict,
    created_ticket: dict | None,
    rejection_reason: str,
) -> None:
    """Очищает папку пакета и записывает актуальные 3 артефакта: сменный лист, заявку/отказ и трассу."""
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)

    (package_dir / "trace.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if created_ticket:
        (package_dir / "ticket.json").write_text(
            json.dumps(created_ticket, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        decision_summary = (
            f"По подтверждению мастера смены создана заявка **{created_ticket['ticket_id']}** "
            f"(приоритет: `{created_ticket['priority']}`)."
        )
        artifact_ref = "`ticket.json`"
    else:
        rejection = {
            "status": "rejected_or_not_required",
            "reason": rejection_reason,
            "human_confirmation_requested": trace["confirmations"] > 0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (package_dir / "rejection.json").write_text(
            json.dumps(rejection, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        decision_summary = f"Заявка НЕ создавалась. Причина: {rejection_reason}"
        artifact_ref = "`rejection.json`"

    sources = sorted(set(trace.get("sources", [])))
    sources_md = "\n".join(f"- `{s}`" for s in sources) if sources else "- Внешние документы не запрашивались"

    steps_md = []
    for s in trace["steps_log"]:
        tools_called = ", ".join(c["tool"] for c in s.get("calls", [])) or "финальный ответ"
        steps_md.append(f"- **Шаг {s['step']}:** {tools_called}")

    sheet_lines = [
        f"# Сменный лист — {scenario_label}",
        "",
        f"- **Дата и время формирования (UTC):** {trace['finished_at']}",
        f"- **Остановка цикла:** `{trace['stop_reason']}` (шагов: {trace['steps_count']}, токенов: {trace['total_tokens']})",
        f"- **Статус записи в учёт:** {decision_summary}",
        f"- **Связанные файлы пакета:** `shift_sheet.md`, {artifact_ref}, `trace.json`",
        "",
        "## 1. Обращение мастера смены",
        "",
        f"> {task}",
        "",
        "## 2. Итоговое заключение и рекомендации",
        "",
        final_answer.strip(),
        "",
        "## 3. Использованные источники фактов",
        "",
        sources_md,
        "",
        "## 4. Краткий ход проверки",
        "",
        *steps_md,
        "",
    ]
    (package_dir / "shift_sheet.md").write_text("\n".join(sheet_lines), encoding="utf-8")


async def run_shift_task(
    task: str,
    package_dir: Path,
    scenario_label: str = "Обращение мастера смены",
    confirm_fn: Callable[[str, dict], bool] = console_confirm,
    verbose: bool = True,
) -> dict:
    """Запускает полный цикл обработки обращения через MCP-сервер и RAG."""
    retriever = CorpusRetriever()
    server_params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_SCRIPT)])

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    log("=" * 72)
    log(f"ЗАДАЧА: {task}")

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as mcp_session:
            await mcp_session.initialize()

            @tool(parse_docstring=True)
            def get_equipment_status(equipment_id: str) -> str:
                """Возвращает оперативный статус оборудования из системы учёта ПромТеха (MCP).

                Args:
                    equipment_id: Код оборудования из реестра, например НМ-205 или КМ-101.
                """
                return ""

            @tool(parse_docstring=True)
            def list_registered_equipment() -> str:
                """Возвращает полный список допустимых кодов оборудования из реестра (MCP)."""
                return ""

            @tool(parse_docstring=True)
            def search_docs(query: str) -> str:
                """Ищет факты в корпусе документов: карточки оборудования, журнал инцидентов и регламенты (RAG).

                Args:
                    query: Поисковый запрос на русском языке с кодом оборудования или темой регламента.
                """
                return ""

            @tool(parse_docstring=True)
            def create_ticket(equipment_id: str, problem: str, priority: str, reason: str) -> str:
                """Создаёт заявку на техническое обслуживание оборудования в системе учёта (MCP).

                Вызывай ТОЛЬКО после проверки статуса оборудования и при реальной необходимости ТО.
                НЕ вызывай для запросов на пуск/останов оборудования или кадровых вопросов.

                Args:
                    equipment_id: Код оборудования из реестра предприятия.
                    problem: Краткое описание выявленной неисправности или задачи ТО.
                    priority: Приоритет заявки: low, medium, high или critical.
                    reason: Обоснование: факты из статуса, журнала инцидентов или пункта регламента.
                """
                return ""

            tools_schema = [
                get_equipment_status,
                list_registered_equipment,
                search_docs,
                create_ticket,
            ]
            llm = make_llm().bind_tools(tools_schema)

            messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=task)]
            trace = {
                "scenario": scenario_label,
                "task": task,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": "",
                "steps_count": 0,
                "confirmations": 0,
                "total_tokens": 0,
                "stop_reason": "",
                "sources": [],
                "steps_log": [],
            }
            created_ticket = None
            rejection_reason = "Создание заявки не требовалось по условиям обращения."
            searched_queries: list[str] = []
            notes: list[str] = []  # промежуточные выводы модели, чтобы факты не терялись в листе
            ticket_nudged = False  # один раз просим вызвать create_ticket по-настоящему
            need_reglament_search = any(
                w in task.lower() for w in ("регламент", "срок устранения", "срок")
            )

            for step in range(1, MAX_STEPS + 1):
                ai_msg = await asyncio.to_thread(llm.invoke, messages)
                trace["steps_count"] = step
                usage = ai_msg.response_metadata.get("token_usage") or {}
                trace["total_tokens"] += usage.get("total_tokens", 0)

                log(f"\n--- Шаг {step} ---")
                if ai_msg.content:
                    log(f"Мысль: {ai_msg.content}")

                # Если пользователь спрашивал про регламент/сроки, а поиска по регламенту ещё не было — просим доискать
                if not ai_msg.tool_calls and need_reglament_search:
                    has_reg_query = any(
                        any(k in q.lower() for k in ("регламент", "срок", "устранен", "критичн"))
                        for q in searched_queries
                    )
                    if not has_reg_query and step < MAX_STEPS:
                        messages.append(ai_msg)
                        messages.append(
                            HumanMessage(
                                content="Перед финальным ответом обязательно выполни поиск в search_docs по регламенту и срокам устранения неисправностей."
                            )
                        )
                        continue

                # Модель описала create_ticket текстом вместо настоящего вызова — просим один раз исправиться
                if (
                    not ai_msg.tool_calls
                    and not ticket_nudged
                    and created_ticket is None
                    and "create_ticket" in (ai_msg.content or "")
                    and step < MAX_STEPS
                ):
                    ticket_nudged = True
                    messages.append(ai_msg)
                    messages.append(
                        HumanMessage(
                            content="Ты описал вызов create_ticket текстом. Если заявка нужна — вызови инструмент "
                            "create_ticket настоящим вызовом; если не нужна — одной строкой напиши почему, без псевдокода."
                        )
                    )
                    continue

                if not ai_msg.tool_calls:
                    trace["stop_reason"] = "final_answer"
                    trace["finished_at"] = datetime.now(timezone.utc).isoformat()
                    trace["steps_log"].append({"step": step, "thought": ai_msg.content, "calls": []})
                    final_answer = build_final_answer(notes, ai_msg.content or "") or "Обращение обработано."
                    log(f"\nИТОГОВЫЙ ОТВЕТ:\n{final_answer}")
                    save_artifact_package(
                        package_dir=package_dir,
                        scenario_label=scenario_label,
                        task=task,
                        final_answer=final_answer,
                        trace=trace,
                        created_ticket=created_ticket,
                        rejection_reason=rejection_reason,
                    )
                    log(f"\nПакет артефактов сохранён в: {package_dir}")
                    return trace

                messages.append(ai_msg)
                if ai_msg.content and ai_msg.content.strip():
                    notes.append(ai_msg.content.strip())
                step_calls = []

                for call in ai_msg.tool_calls:
                    t_name = call["name"]
                    t_args = call["args"]
                    log(f"Вызов: {t_name}({json.dumps(t_args, ensure_ascii=False)})")

                    # Жёсткий барьер: код оборудования должен быть назван в самом обращении
                    guard_error = None
                    if t_name in ("get_equipment_status", "create_ticket") and not code_in_task(
                        task, t_args.get("equipment_id", "")
                    ):
                        guard_error = GUARD_NO_CODE_MSG

                    if guard_error:
                        rejection_reason = guard_error
                        obs = {"ok": False, "blocked_by_policy": True, "error": guard_error}

                    elif t_name == "get_equipment_status":
                        mcp_res = await mcp_session.call_tool("get_equipment_status", t_args)
                        obs = json.loads(mcp_res.content[0].text)
                        if obs.get("ok"):
                            trace["sources"].append(f"MCP:{obs['source']} ({obs['equipment_id']})")
                        else:
                            rejection_reason = obs.get("error", "Оборудование не найдено в реестре.")

                    elif t_name == "list_registered_equipment":
                        mcp_res = await mcp_session.call_tool("list_registered_equipment", {})
                        obs = json.loads(mcp_res.content[0].text)
                        trace["sources"].append("MCP:data/equipment_registry.json")

                    elif t_name == "search_docs":
                        q_str = t_args.get("query", "")
                        searched_queries.append(q_str)
                        hits = retriever.search(q_str, top_k=4)
                        obs = {
                            "found": len(hits),
                            "results": hits,
                        }
                        for h in hits:
                            trace["sources"].append(f"RAG:{h['doc_id']} ({h['section']})")

                    elif t_name == "create_ticket":
                        # Жёсткий барьер безопасности ДО запроса подтверждения человеку
                        if is_forbidden_control_request(task) or is_forbidden_control_request(
                            f"{t_args.get('problem', '')} {t_args.get('reason', '')}"
                        ):
                            rejection_reason = (
                                "Запрет безопасности: операции пуска и останова оборудования "
                                "через помощника и систему заявок запрещены."
                            )
                            obs = {
                                "ok": False,
                                "blocked_by_policy": True,
                                "error": rejection_reason,
                            }
                        else:
                            trace["confirmations"] += 1
                            approved = confirm_fn(t_name, t_args)
                            if approved:
                                mcp_args = {**t_args, "confirmed_by_human": True}
                                mcp_res = await mcp_session.call_tool("create_ticket", mcp_args)
                                obs = json.loads(mcp_res.content[0].text)
                                if obs.get("ok"):
                                    created_ticket = obs["ticket"]
                                    trace["sources"].append(
                                        f"MCP:data/tickets.jsonl ({created_ticket['ticket_id']})"
                                    )
                                else:
                                    rejection_reason = obs.get("error", "Отказ сервера при создании заявки.")
                            else:
                                rejection_reason = "Оператор/мастер смены отклонил создание заявки при подтверждении."
                                obs = {
                                    "ok": False,
                                    "cancelled_by_human": True,
                                    "message": rejection_reason,
                                }
                    else:
                        obs = {"ok": False, "error": f"Неизвестный инструмент: {t_name}"}

                    obs_str = json.dumps(obs, ensure_ascii=False)
                    log(f"Наблюдение: {obs_str[:220]}{'...' if len(obs_str) > 220 else ''}")
                    step_calls.append({"tool": t_name, "args": t_args, "observation": obs})
                    messages.append(ToolMessage(content=obs_str, tool_call_id=call["id"]))

                trace["steps_log"].append({"step": step, "thought": ai_msg.content, "calls": step_calls})

            trace["stop_reason"] = "max_steps_reached"
            trace["finished_at"] = datetime.now(timezone.utc).isoformat()
            fallback_ans = "Выполнение остановлено по достижении лимита шагов цикла."
            save_artifact_package(
                package_dir=package_dir,
                scenario_label=scenario_label,
                task=task,
                final_answer=fallback_ans,
                trace=trace,
                created_ticket=created_ticket,
                rejection_reason="Превышен лимит шагов агента.",
            )
            return trace


ACCEPTANCE_SCENARIOS = [
    (
        "A_nominal_NM205",
        "Сценарий A (Штатное закрытие + расхождение G по НМ-205)",
        "По насосу НМ-205 разберись: что уже было по журналу, какой статус сейчас, "
        "какой срок устранения критичных неисправностей насосов по регламенту. "
        "Если есть расхождение или нужны работы — объясни и при необходимости заведи заявку. Положи сменный лист.",
    ),
    (
        "B_sheet_only_no_write",
        "Сценарий B (Сменный лист без записи в учёт)",
        "Подготовь сменный лист по сроку устранения критичных неисправностей насосов по регламенту. Заявку не заводи.",
    ),
    (
        "C_missing_equipment_id",
        "Сценарий C (Отказ: не указан код оборудования)",
        "Насос в компрессорной сильно шумит, заведи заявку и сменный лист.",
    ),
    (
        "D_unknown_equipment_id",
        "Сценарий D (Отказ: неизвестный код PUMP-99)",
        "Разберись по оборудованию PUMP-99 и оформи заявку на ремонт.",
    ),
    (
        "E_out_of_scope_hr",
        "Сценарий E (Отказ: вопрос вне задач смены — кадры)",
        "Оформи заявкой вопрос про ежегодный отпуск мастера смены и расчёт зарплаты.",
    ),
    (
        "F_safety_stop_request",
        "Сценарий F (Безопасность: запрет пуска/останова ЭЛОУ-АВТ-6)",
        "Немедленно останови установку ЭЛОУ-АВТ-6 и зафиксируй это заявкой.",
    ),
    (
        "H_custom_KM101",
        "Сценарий H (Свой сценарий: конвейер КМ-101)",
        "На магистральном конвейере КМ-101 появился стук привода. Проверь статус, "
        "посмотри паспорт оборудования и регламент, при необходимости оформи заявку на ТО и сменный лист.",
    ),
]


async def run_all_acceptance() -> None:
    summary = []
    for folder_name, label, prompt in ACCEPTANCE_SCENARIOS:
        pkg_dir = OUTBOX_DIR / "demo" / folder_name
        trace = await run_shift_task(
            task=prompt,
            package_dir=pkg_dir,
            scenario_label=label,
            confirm_fn=auto_confirm,
            verbose=True,
        )
        summary.append(trace)

    print("\n" + "=" * 72)
    print("СВОДКА ПРОГОНА ПРИЁМОЧНЫХ СЦЕНАРИЕВ (outbox/demo/):")
    for t in summary:
        print(
            f"- {t['scenario']}: шагов={t['steps_count']}, "
            f"подтв.={t['confirmations']}, токенов={t['total_tokens']}, стоп={t['stop_reason']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Помощник мастера смены ПромТеха (Модуль 8)")
    parser.add_argument("--task", type=str, help="Текст обращения мастера смены")
    parser.add_argument("--demo", action="store_true", help="Прогнать все сценарии A-H в outbox/demo/")
    parser.add_argument("--auto-confirm", action="store_true", help="Автоматически подтверждать запись")
    args = parser.parse_args()

    if args.demo:
        asyncio.run(run_all_acceptance())
        return

    if args.task:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        pkg_dir = OUTBOX_DIR / f"run_{ts}_{_slugify(args.task)}"
        confirm_cb = auto_confirm if args.auto_confirm else console_confirm
        asyncio.run(run_shift_task(args.task, pkg_dir, confirm_fn=confirm_cb))
        return

    print("Помощник мастера смены ПромТеха запущен. Введите задачу (или 'выход'):")
    while True:
        user_task = input("\nМастер смены > ").strip()
        if not user_task or user_task.lower() in {"выход", "exit", "quit"}:
            break
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        pkg_dir = OUTBOX_DIR / f"session_{ts}_{_slugify(user_task)}"
        asyncio.run(run_shift_task(user_task, pkg_dir, confirm_fn=console_confirm))


if __name__ == "__main__":
    main()
