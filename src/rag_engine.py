
import re
import unicodedata
from pathlib import Path

import numpy as np

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)


class RAGEngine:

    def __init__(
        self,
        root=None,
        word_weight=0.6,
        char_weight=0.4,
        min_score=0.12
    ):

        self.root = (
            Path(root).resolve()
            if root is not None
            else Path(__file__).resolve().parents[1]
        )

        self.kb_dir = self.root / "knowledge_base"

        if not self.kb_dir.exists():

            raise FileNotFoundError(
                "Knowledge base not found"
            )

        if (
            word_weight < 0
            or char_weight < 0
            or word_weight + char_weight <= 0
        ):
            raise ValueError("Invalid retrieval weights")

        total = word_weight + char_weight

        self.word_weight = word_weight / total
        self.char_weight = char_weight / total

        self.min_score = min_score

        self.documents = []
        self.chunks = []

        self.load_documents()

        self.build_index()


    # =============================================
    # TEXT NORMALIZATION
    # =============================================

    @staticmethod
    def normalize(text):

        text = unicodedata.normalize(
            "NFKC", str(text)
        )

        text = text.casefold()

        # Remove Arabic diacritics and tatweel
        text = re.sub(
            r"[\u064B-\u065F\u0670\u0640]",
            "",
            text
        )

        # Normalize common Arabic spelling variants
        text = re.sub(r"[أإآ]", "ا", text)

        text = text.replace("ى", "ي")

        text = re.sub(
            r"\s+", " ", text
        ).strip()

        # Remove common non-informative query words
        english_stopwords = {
            "what", "is", "the", "a", "an",
            "of", "to", "in", "on", "at",
            "for", "and", "or", "with",
            "how", "did", "do", "does",
            "we", "you", "our", "it",
            "was", "were", "are", "be",
            "which", "could", "would",
            "please", "me", "can", "i"
        }

        arabic_stopwords = {
            "ايه", "اي", "ما", "ماذا",
            "هو", "هي", "هل", "في",
            "من", "علي", "عن", "الي",
            "و", "اللي", "التي", "الذي",
            "ده", "دي", "ذلك", "هذه",
            "ممكن", "احنا", "انا",
            "انت", "ازاي", "كيف",
            "لو", "عايز", "عايزه"
        }

        stopwords = (
            english_stopwords
            | arabic_stopwords
        )

        # Keep technical terms and symbols
        words = text.split()

        words = [
            word for word in words
            if word.strip(
                ".,!?؟،:;()"
            ) not in stopwords
        ]

        text = " ".join(words)

        return text


    # =============================================
    # DOCUMENT CHUNKING
    # =============================================

    def chunk_document(
        self,
        text,
        filename,
        max_words=180,
        overlap=30
    ):

        title = filename
        section = ""
        subsection = ""
        content = []

        def add_chunk():

            body = "\n".join(content).strip()

            if not body:
                return

            words = body.split()

            step = max_words - overlap

            for start in range(
                0, len(words), step
            ):

                if len(words) <= max_words:
                    chunk_text = body

                else:
                    chunk_text = " ".join(
                        words[start:start + max_words]
                    )

                heading = " | ".join([
                    item for item in [
                        section,
                        subsection
                    ]
                    if item
                ])

                search_text = (
                    f"{title}\n"
                    f"{heading}\n"
                    f"{chunk_text}"
                )

                self.chunks.append({

                    "chunk_id": len(self.chunks),

                    "source": filename,

                    "title": title,

                    "section": heading,

                    "text": chunk_text,

                    "search_text": search_text

                })

                if start + max_words >= len(words):
                    break


        for line in text.splitlines():

            if line.startswith("# "):

                add_chunk()
                content.clear()

                title = line[2:].strip()

            elif line.startswith("## "):

                add_chunk()
                content.clear()

                section = line[3:].strip()
                subsection = ""

            elif line.startswith("### "):

                add_chunk()
                content.clear()

                subsection = line[4:].strip()

            else:

                content.append(line)

        add_chunk()


    # =============================================
    # LOAD DOCUMENTS
    # =============================================

    def load_documents(self):

        files = sorted(
            self.kb_dir.rglob("*.md")
        )

        if not files:

            raise ValueError(
                "Knowledge base is empty"
            )

        for path in files:

            text = path.read_text(
                encoding="utf-8"
            )

            if not text.strip():
                continue

            filename = str(
                path.relative_to(self.kb_dir)
            )

            self.documents.append({

                "filename": filename,

                "text": text

            })

            self.chunk_document(
                text=text,
                filename=filename
            )


    # =============================================
    # BUILD HYBRID INDEX
    # =============================================

    def build_index(self):

        corpus = [

            self.normalize(
                chunk["search_text"]
            )

            for chunk in self.chunks

        ]

        self.word_vectorizer = TfidfVectorizer(

            analyzer="word",

            ngram_range=(1, 2),

            token_pattern=r"(?u)\b\w+\b",

            sublinear_tf=True,

            min_df=1

        )

        self.char_vectorizer = TfidfVectorizer(

            analyzer="char_wb",

            ngram_range=(3, 5),

            sublinear_tf=True,

            min_df=1

        )

        self.word_matrix = (
            self.word_vectorizer.fit_transform(
                corpus
            )
        )

        self.char_matrix = (
            self.char_vectorizer.fit_transform(
                corpus
            )
        )


    # =============================================
    # RETRIEVE RELEVANT CHUNKS
    # =============================================

    def retrieve(
        self,
        question,
        top_k=5,
        min_score=None
    ):

        question = str(question).strip()

        if not question:
            return []

        if top_k < 1:
            raise ValueError("top_k must be positive")

        if min_score is None:

            min_score = self.min_score

        query = self.normalize(question)

        word_query = (
            self.word_vectorizer.transform(
                [query]
            )
        )

        char_query = (
            self.char_vectorizer.transform(
                [query]
            )
        )

        word_scores = cosine_similarity(
            word_query,
            self.word_matrix
        ).flatten()

        char_scores = cosine_similarity(
            char_query,
            self.char_matrix
        ).flatten()

        hybrid_scores = (

            self.word_weight * word_scores

            +

            self.char_weight * char_scores

        )

        ranking = np.argsort(
            -hybrid_scores,
            kind="stable"
        )

        results = []

        for index in ranking:

            score = float(
                hybrid_scores[index]
            )

            if score < min_score or score <= 0:
                continue

            result = self.chunks[index].copy()

            result["score"] = score

            result["word_score"] = float(
                word_scores[index]
            )

            result["char_score"] = float(
                char_scores[index]
            )

            results.append(result)

            if len(results) >= top_k:
                break

        return results


    # =============================================
    # EXTRACTIVE ANSWERING
    # =============================================

    def answer(
        self,
        question,
        top_k=3
    ):

        is_arabic = bool(
            re.search(
                r"[\u0600-\u06FF]",
                str(question)
            )
        )

        results = self.retrieve(
            question,
            top_k=top_k
        )

        if not results:

            message = (

                "لم أجد معلومات كافية مرتبطة "
                "بالسؤال في مستندات المشروع."

                if is_arabic else

                "I could not find sufficiently "
                "relevant evidence in the project "
                "documentation."

            )

            return {

                "question": question,

                "answer": message,

                "sources": [],

                "answered": False,

                "mode": "extractive_retrieval"

            }

        # Preserve the best retrieved passage
        best = results[0]

        heading = (

            "المعلومات المسترجعة من توثيق المشروع:"

            if is_arabic else

            "Retrieved project evidence:"

        )

        answer_text = (

            f"{heading}\n\n"

            f'{best["text"]}\n\n'

            "[1]"

        )

        sources = []

        for rank, result in enumerate(
            results, start=1
        ):

            sources.append({

                "citation": rank,

                "filename": result["source"],

                "section": result["section"],

                "score": result["score"],

                "excerpt": result["text"]

            })

        return {

            "question": question,

            "answer": answer_text,

            "sources": sources,

            "answered": True,

            "mode": "extractive_retrieval"

        }


    # =============================================
    # ENGINE STATISTICS
    # =============================================

    def info(self):

        return {

            "documents": len(self.documents),

            "chunks": len(self.chunks),

            "word_features":
                len(
                    self.word_vectorizer.vocabulary_
                ),

            "character_features":
                len(
                    self.char_vectorizer.vocabulary_
                ),

            "word_weight": self.word_weight,

            "character_weight": self.char_weight,

            "minimum_similarity": self.min_score,

            "retrieval_method":
                "Hybrid Word + Character TF-IDF",

            "answer_mode":
                "Extractive retrieval",

            "external_api_required": False

        }
