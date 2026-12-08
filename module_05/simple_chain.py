"""
Модуль 5, Занятие 9 — цепочка LCEL: сценарий ПромТеха целиком.

    обращение -> классификация -> выбор ветки -> ответ/поиск -> итоговая карточка

Категории — те же, что в Модуле 2: регламент / доступ / инцидент / документация.
Разница в том, что теперь классификация — не финал, а первое звено конвейера:
от её результата зависит, какая ветка сформирует ответ.

  * регламент, документация -> поиск по базе знаний (RAG-звено Модуля 4;
    пока модуль в разработке — заглушка rag_stub с тем же контрактом);
  * инцидент, доступ        -> генерация ответа по промпту категории;
  * ничего не распознано    -> обращение уходит человеку.

ТВОЯ РАБОТА — TODO 1-5: промпт классификации, парсер категории, сборка
classify-цепочки, RAG-ветка и выбор ветки. Каркас, промпты ответов и main
уже готовы.

Запуск (из папки module_05):
    python simple_chain.py
Заглушка базы работает без ключей и сети:
    python rag_stub.py
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_gigachat.chat_models import GigaChat

from rag_stub import answer as rag_answer

load_dotenv(Path(__file__).parent.parent / ".env")

CATEGORIES = ["регламент", "доступ", "инцидент", "документация"]

REQUESTS = json.loads(
    (Path(__file__).parent / "data" / "requests.json").read_text(encoding="utf-8")
)["requests"]


def make_llm() -> GigaChat:
    """Модель как звено цепочки. Параметры — как в Модулях 1-2."""
    return GigaChat(
        credentials=os.getenv("GIGACHAT_CREDENTIALS"),
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        verify_ssl_certs=False,
        model="GigaChat-2",   # модель ВСЕГДА явно: алиасов «по умолчанию» на новом API нет
        temperature=0.0,     # классификация и ответы должны быть повторяемыми
        max_tokens=300,
    )


# ====================================================================
#  ЗВЕНО 1. Классификация обращения
# ====================================================================

CLASSIFY_PROMPT = (
    "Ты классификатор обращений сотрудников промышленного предприятия.\n"
    "Определи категорию обращения. Ответь РОВНО ОДНИМ словом из списка: "
    "регламент, доступ, инцидент, документация.\n"
    "Не добавляй пояснений, знаков препинания и других слов.\n\n"
    "Примеры:\n"
    "Обращение: \"В какой срок должны устраняться критичные неисправности насосов?\" -> регламент\n"
    "Обращение: \"Нужен доступ в систему SAP для нового инженера Петрова И.И.\" -> доступ\n"
    "Обращение: \"На участке водоподготовки сработала аварийная блокировка и течёт клапан!\" -> инцидент\n"
    "Обращение: \"Какое рабочее давление нагнетания указано в паспорте насоса НМ-205?\" -> документация\n\n"
    "Обращение: \"{question}\" ->"
)


def pick_category(raw: str) -> str:
    """Достаёт категорию из сырого ответа модели."""
    text = raw.lower()
    if "категория" in text:
        text = text.split("категория", 1)[1]

    found = []
    for cat in CATEGORIES:
        pos = text.find(cat)
        if pos != -1:
            found.append((pos, cat))

    if not found:
        return "не определено"

    found.sort(key=lambda item: item[0])
    return found[0][1]


def build_classify_chain(model):
    """Цепочка классификации: промпт -> модель -> строка -> категория."""
    return (
        ChatPromptTemplate.from_template(CLASSIFY_PROMPT)
        | model
        | StrOutputParser()
        | RunnableLambda(pick_category)
    )


# ====================================================================
#  ЗВЕНО 2. Ветки ответа
# ====================================================================

ANSWER_PROMPTS = {
    "инцидент": (
        "Ты дежурный диспетчер промышленного предприятия. Поступило сообщение "
        "об инциденте:\n\"{question}\"\n"
        "Дай 2-3 коротких первых шага (безопасность людей, остановка оборудования, "
        "кого известить). Не выдумывай технических деталей, которых нет в сообщении. "
        "В конце сообщи, что заявка передана дежурному инженеру."
    ),
    "доступ": (
        "Ты ассистент службы ИТ промышленного предприятия. Поступила заявка "
        "на доступ:\n\"{question}\"\n"
        "Вежливо и коротко ответь: заявка зарегистрирована, доступ выдаётся после "
        "согласования руководителем подразделения. Уточни, какие данные нужны "
        "(ФИО, подразделение, система), если их нет в заявке."
    ),
}

# какие категории закрывает база знаний, а какие — генерация по промпту
RAG_CATEGORIES = ("регламент", "документация")


def rag_node(payload: dict) -> dict:
    """Ветка поиска: вопрос уходит в RAG-звено, ответ — с источниками."""
    rag_res = rag_answer(payload["question"])
    sources = rag_res.get("sources") or []
    action = "ответ" if sources else "специалисту"
    return {
        "category": payload["category"],
        "answer": rag_res["answer"],
        "sources": sources,
        "action": action,
    }


def generate_node(payload: dict, model) -> dict:
    """Ветка генерации: ответ по промпту категории. Источников у неё нет."""
    prompt = ChatPromptTemplate.from_template(ANSWER_PROMPTS[payload["category"]])
    chain = prompt | model | StrOutputParser()
    return {
        "category": payload["category"],
        "answer": chain.invoke({"question": payload["question"]}),
        "sources": [],
        "action": "специалисту",   # инцидент и доступ всегда закрывает человек
    }


def route_answer(payload: dict, model) -> dict:
    """Выбор ветки по категории."""
    category = payload["category"]
    if category in RAG_CATEGORIES:
        return rag_node(payload)
    if category in ANSWER_PROMPTS:
        return generate_node(payload, model)
    return {
        "category": category,
        "sources": [],
        "action": "специалисту",
        "answer": "Не удалось определить тип обращения — передаю оператору.",
    }


def build_full_chain(model):
    """Полная цепочка сценария.

    Первый шаг — словарь из двух ветвей, которые LCEL выполняет над одним
    и тем же входом: classify-цепочка даёт категорию, лямбда прокидывает
    исходный вопрос дальше. Второй шаг — выбор ветки ответа.
    """
    return {
        "category": build_classify_chain(model),
        "question": RunnableLambda(lambda x: x["question"]),
    } | RunnableLambda(lambda payload: route_answer(payload, model))


def main():
    llm = make_llm()
    chain = build_full_chain(llm)

    for req in REQUESTS:
        result = chain.invoke({"question": req["text"]})
        print("=" * 70)
        print(f"Обращение : {req['text']}")
        print(f"Категория : {result['category']}")
        print(f"Действие  : {result['action']}")
        print(f"Ответ     : {result['answer']}")
        if result["sources"]:
            print(f"Источники : {', '.join(result['sources'])}")


if __name__ == "__main__":
    main()
