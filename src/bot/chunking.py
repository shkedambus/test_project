from dataclasses import dataclass
from typing import Dict, List, Union
import os

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from transformers import AutoTokenizer


@dataclass
class Chunk:
    text: str
    metadata: Dict[str, Union[str, int, List[str], List[int]]]

    def as_dict(self) -> Dict:
        return {"text": self.text, "metadata": dict(self.metadata)}

    
def process_chunks(chunks: List[Dict]):
    texts = [ch.text for ch in chunks]
    payloads = [ch.metadata for ch in chunks]
    return texts, payloads


def make_markdown_header_splitter(
    headers: List[tuple[str, str]] = [("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers: bool = False,
) -> MarkdownHeaderTextSplitter:
    return MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=strip_headers)


def make_recursive_splitter_chars(
    chunk_size_chars: int = 1600,
    chunk_overlap_chars: int = 240,
    separators: List[str] = ["\n\n", "\n", " ", ""],
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_chars,
        chunk_overlap=chunk_overlap_chars,
        separators=separators,
    )


def make_recursive_splitter_tokens(
    tokenizer_name: str = "Alibaba-NLP/gte-multilingual-base",
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 60,
    separators: List[str] = ["\n\n", "\n", " ", ""],
) -> RecursiveCharacterTextSplitter:

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def length_fn(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_tokens,
        chunk_overlap=chunk_overlap_tokens,
        length_function=length_fn,
        separators=separators,
    )


def chunk_markdown_text(
    owner: int,
    md_text: str,
    source_path: str,
    doc_id: str,
    header_splitter: MarkdownHeaderTextSplitter,
    leaf_splitter: RecursiveCharacterTextSplitter,
) -> List[Chunk]:
    """
    Markdown -> (по заголовкам) -> recursive-сплит.
    """
    sections = header_splitter.split_text(md_text) # List[Document]
    out = []

    global_idx = 0
    for sec in sections:
        sec_text = sec.page_content
        sec_meta = dict(sec.metadata or {})
        # Поддержка разных версий: иногда заголовки лежат как {"h1":"...", "h2":"..."}
        section_path = []
        for k in ("h1", "h2", "h3", "h4", "h5", "h6"):
            if k in sec_meta and sec_meta[k]:
                section_path.append(str(sec_meta[k]))

        leaf_docs = leaf_splitter.split_text(sec_text)
        for i, piece in enumerate(leaf_docs):
            meta = {
                "source": source_path,
                "doc_id": doc_id,
                "chunk_idx": global_idx,
                "splitter": "header+recursive",
                "section_path": section_path,
                "h1": sec_meta.get("h1", ""),
                "h2": sec_meta.get("h2", ""),
                "h3": sec_meta.get("h3", ""),
                "owners": [owner],
            }
            out.append(Chunk(text=piece, metadata=meta))
            global_idx += 1
    return out


def chunk_pdf_file(
    owner: int,
    pdf_path: str,
    doc_id: str,
    leaf_splitter: RecursiveCharacterTextSplitter,
) -> List[Chunk]:
    """
    PDF -> PyPDFLoader -> recursive-сплит по страницам.
    """
    loader = PyPDFLoader(pdf_path)
    pages = loader.load() # Document на каждую страницу, metadata={"source": path, "page": N}

    split_docs = leaf_splitter.split_documents(pages)

    out = []
    for i, d in enumerate(split_docs):
        meta = dict(d.metadata or {})
        out.append(
            Chunk(
                text=d.page_content,
                metadata={
                    "source": meta.get("source", pdf_path),
                    "doc_id": doc_id or "",
                    "chunk_idx": i,
                    "splitter": "recursive",
                    "page": meta.get("page", -1),
                    "owners": [owner],
                },
            )
        )
    return out


def chunk_path(
    owner: int,
    path: str,
    mode: str = "tokens", # "tokens" | "chars"
    tokenizer_name: str = "Alibaba-NLP/gte-multilingual-base",
    md_headers: List[tuple[str, str]] = [("#", "h1"), ("##", "h2"), ("###", "h3")],
    # преднастройки под эмбеддинг-модель:
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 60,
    chunk_size_chars: int = 1600,
    chunk_overlap_chars: int = 240,
) -> List[Chunk]:
    """
    Определяет тип по расширению и вызывает нужный пайплайн.
    mode="tokens" - точный контроль в токенах (HF токенайзер).
    mode="chars" - символы (без зависимости от transformers).
    """
    ext = os.path.splitext(path.lower())[1]

    if mode == "tokens":
        leaf = make_recursive_splitter_tokens(
            tokenizer_name=tokenizer_name,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
    else:
        leaf = make_recursive_splitter_chars(
            chunk_size_chars=chunk_size_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )

    if ext == ".md" or ext == ".markdown":
        with open(path, "r", encoding="utf-8") as f:
            md_text = f.read()
        header = make_markdown_header_splitter(headers=md_headers, strip_headers=False)
        return chunk_markdown_text(
            owner=owner,
            md_text=md_text,
            source_path=path,
            doc_id=os.path.basename(path),
            header_splitter=header,
            leaf_splitter=leaf,
        )
    elif ext == ".pdf":
        return chunk_pdf_file(
            owner=owner,
            pdf_path=path,
            doc_id=os.path.basename(path),
            leaf_splitter=leaf,
        )
    else:
        # для .txt и прочих просто recursive-сплит текста
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        docs = leaf.split_text(text)
        chunks = []
        for i, piece in enumerate(docs):
            chunks.append(
                Chunk(
                    text=piece,
                    metadata={
                        "source": path,
                        "doc_id": os.path.basename(path),
                        "chunk_idx": i,
                        "splitter": "recursive",
                        "owners": [owner],
                    },
                )
            )

        return chunks
    

def can_merge(a_meta, b_meta) -> bool:
    # Разрешаем склейку только если это один и тот же документ и та же секция
    return (
        a_meta.get("doc_id") == b_meta.get("doc_id") and
        a_meta.get("section_path", []) == b_meta.get("section_path", []) and
        a_meta.get("page", "") == b_meta.get("page", "")
    )


def merge_short_chunks(
    chunks: List[Chunk],
    min_length: int = 300,
) -> List[Chunk]:
    """
    Объединяет слишком короткие чанки с предыдущим, чтобы снизить шум для BM25/dense.
    """
    if not chunks:
        return chunks

    out = []
    i = 0
    n = len(chunks)

    while i < n:
        cur = chunks[i]
        # если короткий и есть следующий из той же секции - склеиваем ВПЕРЕД, сохраняя метаданные ТЕКУЩЕГО (новой секции)
        if len(cur.text) < min_length and i + 1 < n and can_merge(cur.metadata, chunks[i+1].metadata):
            nxt = chunks[i+1]
            merged = Chunk(
                text=(cur.text.rstrip() + "\n\n" + nxt.text.lstrip()).strip(),
                metadata=dict(cur.metadata),
            )
            out.append(merged)
            i += 2
            continue

        # иначе - если короткий и можем склеить НАЗАД (та же секция), то дописываем к предыдущему
        if len(cur.text) < min_length and out and can_merge(out[-1].metadata, cur.metadata):
            prev = out[-1]
            out[-1] = Chunk(
                text=(prev.text.rstrip() + "\n\n" + cur.text.lstrip()).strip(),
                metadata=dict(prev.metadata),
            )
            i += 1
            continue

        # иначе - оставляем как есть
        out.append(cur)
        i += 1

    return out
