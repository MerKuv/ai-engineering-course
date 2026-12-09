"""RAG-поисковик по нормативному и техническому корпусу ПромТеха (Модуль 8)."""

import json
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CORPUS_DIR = Path(__file__).parent / "data" / "corpus"


class CorpusRetriever:
    """Индексирует документы data/corpus/*.json и выполняет retrieval с метаданными."""

    def __init__(self, corpus_dir: Path = CORPUS_DIR):
        self.corpus_dir = corpus_dir
        self.chunks: list[dict] = []
        self._build_index()

    @staticmethod
    def _split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
        clean = text.strip()
        if len(clean) <= chunk_size:
            return [clean]
        parts = []
        start = 0
        while start < len(clean):
            end = start + chunk_size
            parts.append(clean[start:end])
            start += chunk_size - overlap
        return parts

    def _build_index(self) -> None:
        for path in sorted(self.corpus_dir.glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
            doc_id = doc.get("doc_id", path.stem)
            doc_type = doc.get("type", "документ")
            title = doc.get("title", doc_id)
            equipment = ", ".join(doc.get("equipment", []))

            for idx, rec in enumerate(doc.get("records", []), start=1):
                section = rec.get("section") or f"Раздел {idx}"
                raw_text = rec.get("text", "").strip()
                if not raw_text:
                    continue
                for sub_idx, piece in enumerate(self._split_text(raw_text), start=1):
                    searchable = f"{doc_id} {doc_type} {title} {equipment} {section}\n{piece}"
                    self.chunks.append({
                        "chunk_id": f"{doc_id}#r{idx}-c{sub_idx}",
                        "doc_id": doc_id,
                        "type": doc_type,
                        "title": title,
                        "section": section,
                        "equipment": doc.get("equipment", []),
                        "source_path": f"data/corpus/{path.name}",
                        "text": piece,
                        "searchable": searchable,
                    })

        corpus_texts = [c["searchable"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(corpus_texts)

    def search(self, query: str, top_k: int = 4, min_score: float = 0.06) -> list[dict]:
        if not query.strip() or not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()

        # Небольшой бонус за точное совпадение кода оборудования или номера документа в запросе
        q_upper = query.upper()
        boosted = []
        for i, base_score in enumerate(scores):
            score = float(base_score)
            chunk = self.chunks[i]
            if chunk["doc_id"].upper() in q_upper:
                score += 0.25
            for eq in chunk["equipment"]:
                if eq.upper() in q_upper:
                    score += 0.18
            boosted.append((score, i))

        boosted.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        for score, idx in boosted[:top_k]:
            if score < min_score:
                continue
            item = dict(self.chunks[idx])
            item.pop("searchable", None)
            item["score"] = round(score, 4)
            results.append(item)
        return results
