"""Load the source CSVs into a clean, unified corpus of citable units.

The Gita file carries five English translations plus Sanskrit; the Yoga Sutra
file carries a translation and word-by-word meanings. Per-verse question sets
and theme tags are merged in where available, since both improve retrieval.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd

from sage.config import Settings
from sage.schema import CorpusUnit, Source, make_reference

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"[ \t\u00a0]+")

# The Gita CSV names speakers in Devanagari; present them in Latin script.
_SPEAKER_NAMES = {
    "धृतराष्ट्र": "Dhritarashtra",
    "संजय": "Sanjaya",
    "सञ्जय": "Sanjaya",
    "भगवान": "Krishna (Bhagavan)",
    "अर्जुन": "Arjuna",
    "श्रीभगवानुवाच": "Krishna (Bhagavan)",
}


def _clean(value: object) -> str:
    """Normalise a CSV cell: unicode, whitespace, and stray artefact text."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = unicodedata.normalize("NFC", str(value))
    text = text.replace("\ufffd", "")
    return _WS_RE.sub(" ", text).strip()


def _norm_verse(value: object) -> str:
    text = _clean(value)
    # Verse cells are plain integers in practice; keep anything else verbatim.
    return str(int(text)) if text.isdigit() else text


def _verse_sort_key(verse: str) -> tuple[int, str]:
    return (int(verse), verse) if verse.isdigit() else (10**6, verse)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Corpus file missing: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [_clean(c) for c in df.columns]
    return df


def _column(df: pd.DataFrame, *candidates: str) -> str:
    """Case/trailing-space insensitive column lookup."""
    by_norm = {_clean(c).casefold(): c for c in df.columns}
    for candidate in candidates:
        hit = by_norm.get(_clean(candidate).casefold())
        if hit is not None:
            return hit
    raise KeyError(f"No column among {candidates!r} in {list(df.columns)!r}")


def _load_gita(settings: Settings) -> dict[str, CorpusUnit]:
    path = settings.data_dir / "Bhagwad_Gita_Verses_English.csv"
    df = _read_csv(path)
    chapter_col = _column(df, "Chapter")
    verse_col = _column(df, "Verse")
    sanskrit_col = _column(df, "Sanskrit", "Sanskrit ")
    speaker_col = _column(df, "Speaker")

    translation_cols = [c for c in df.columns if c not in {chapter_col, verse_col, sanskrit_col, speaker_col}]
    primary_col = _column(df, settings.primary_gita_translation)

    units: dict[str, CorpusUnit] = {}
    for _, row in df.iterrows():
        chapter = int(_clean(row[chapter_col]))
        verse = _norm_verse(row[verse_col])
        ref = make_reference(Source.GITA, chapter, verse)
        translations = {c: _clean(row[c]) for c in translation_cols if _clean(row[c])}
        units[ref] = CorpusUnit(
            id=f"gita:{chapter}.{verse}",
            source=Source.GITA,
            chapter=chapter,
            verse=verse,
            reference=ref,
            sanskrit=_clean(row[sanskrit_col]),
            translation=translations.get(primary_col) or next(iter(translations.values()), ""),
            translations=translations,
            speaker=_SPEAKER_NAMES.get(_clean(row[speaker_col]), _clean(row[speaker_col])),
        )

    _enrich_gita_concepts(settings, units)
    _enrich_questions(settings.data_dir / "Bhagwad_Gita_Verses_English_Questions.csv", units)
    return units


def _enrich_gita_concepts(settings: Settings, units: dict[str, CorpusUnit]) -> None:
    path = settings.data_dir / "Bhagwad_Gita_Verses_Concepts.csv"
    if not path.exists():
        return
    df = _read_csv(path)
    chapter_col = _column(df, "chapter")
    verse_col = _column(df, "verse")
    for _, row in df.iterrows():
        ref = make_reference(Source.GITA, int(_clean(row[chapter_col])), _norm_verse(row[verse_col]))
        unit = units.get(ref)
        if unit is None:
            continue
        tags = [t for t in (_clean(row.get("concept", "")), _clean(row.get("keyword", ""))) if t]
        for tag in tags:
            if tag not in unit.concepts:
                unit.concepts.append(tag)


def _load_yoga(settings: Settings) -> dict[str, CorpusUnit]:
    path = settings.data_dir / "Patanjali_Yoga_Sutras_Verses_English.csv"
    df = _read_csv(path)
    chapter_col = _column(df, "Chapter")
    verse_col = _column(df, "Verse")
    sanskrit_col = _column(df, "Sanskrit", "Sanskrit ")
    meanings_col = _column(df, "Word Meanings")
    translation_col = _column(df, "Translation", "Translation ")

    units: dict[str, CorpusUnit] = {}
    for _, row in df.iterrows():
        chapter = int(_clean(row[chapter_col]))
        verse = _norm_verse(row[verse_col])
        ref = make_reference(Source.YOGA, chapter, verse)
        translation = _clean(row[translation_col])
        units[ref] = CorpusUnit(
            id=f"yoga:{chapter}.{verse}",
            source=Source.YOGA,
            chapter=chapter,
            verse=verse,
            reference=ref,
            sanskrit=_clean(row[sanskrit_col]),
            translation=translation,
            translations={"Patanjali (English)": translation} if translation else {},
            word_meanings=_clean(row[meanings_col]),
        )

    _enrich_questions(settings.data_dir / "Patanjali_Yoga_Sutras_Verses_English_Questions.csv", units)
    return units


def _enrich_questions(path: Path, units: dict[str, CorpusUnit]) -> None:
    """Attach the curated per-verse questions; they are strong retrieval signal."""
    if not path.exists():
        return
    df = _read_csv(path)
    chapter_col = _column(df, "chapter", "Chapter")
    verse_col = _column(df, "verse", "Verse")
    question_col = _column(df, "question")
    for _, row in df.iterrows():
        chapter = int(_clean(row[chapter_col]))
        verse = _norm_verse(row[verse_col])
        question = _clean(row[question_col])
        if not question:
            continue
        # Either corpus may be referenced; try both prefixes.
        for source in (Source.GITA, Source.YOGA):
            unit = units.get(make_reference(source, chapter, verse))
            if unit is not None:
                if question not in unit.questions:
                    unit.questions.append(question)
                break


def _build_embed_text(unit: CorpusUnit) -> str:
    """English-first retrieval text.

    Devanagari is deliberately excluded: the embedding model is English-trained
    and Sanskrit text only adds noise. It is still returned in API responses.
    """
    parts = [unit.reference]
    if unit.speaker:
        parts.append(f"spoken by {unit.speaker}")
    parts.append(unit.translation)
    if unit.concepts:
        parts.append("themes: " + ", ".join(unit.concepts))
    if unit.word_meanings:
        parts.append("terms: " + unit.word_meanings)
    if unit.questions:
        parts.append("questions: " + " ".join(unit.questions[:3]))
    return ". ".join(p.strip(" .") for p in parts if p.strip())


def load_corpus(settings: Settings) -> list[CorpusUnit]:
    """Load, merge, de-duplicate and sort the full corpus."""
    units = _load_gita(settings)
    for ref, unit in _load_yoga(settings).items():
        if ref in units:  # pragma: no cover - sources are disjoint by prefix
            logger.warning("duplicate reference %s across corpora; keeping first", ref)
            continue
        units[ref] = unit

    ordered = sorted(units.values(), key=lambda u: (u.source.value, u.chapter, _verse_sort_key(u.verse)))
    for unit in ordered:
        unit.embed_text = _build_embed_text(unit)

    logger.info(
        "corpus loaded: %d units (%d gita, %d yoga)",
        len(ordered),
        sum(u.source is Source.GITA for u in ordered),
        sum(u.source is Source.YOGA for u in ordered),
    )
    return ordered


def corpus_fingerprint(settings: Settings) -> str:
    """Fingerprint inputs so a stale persisted index can be detected."""
    digest = hashlib.sha256()
    for name in (
        "Bhagwad_Gita_Verses_English.csv",
        "Bhagwad_Gita_Verses_Concepts.csv",
        "Bhagwad_Gita_Verses_English_Questions.csv",
        "Patanjali_Yoga_Sutras_Verses_English.csv",
        "Patanjali_Yoga_Sutras_Verses_English_Questions.csv",
    ):
        path = settings.data_dir / name
        digest.update(name.encode())
        if path.exists():
            digest.update(path.read_bytes())
    digest.update(settings.primary_gita_translation.encode())
    digest.update(settings.embed_model.encode())
    return digest.hexdigest()[:16]
