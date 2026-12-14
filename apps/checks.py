"""What a page needs before it can run: data files and the Gemini API key.

A page calls need() with the files it reads: if one is missing it says which and how to get it, in
Italian and English, and stops, instead of failing with a traceback. has_key() tells whether a
Gemini key is set (in the environment or in .env), so a page can say so before a button that calls
the model, instead of failing silently.
"""

from pathlib import Path

import streamlit as st

from parliament.rag import llm

ROOT = Path(__file__).resolve().parent.parent

MISSING = {
    "it": "Mancano i dati per questa pagina: {files}. Scarica i dati del progetto ed estraili nella cartella "
          "`data/` (vedi il README, sezione «Data»), oppure ricostruiscili con: `{build}`.",
    "en": "The data for this page is missing: {files}. Download the project's data and extract it into "
          "`data/` (see the README, section \"Data\"), or rebuild it with: `{build}`.",
}
NO_KEY = {
    "it": "Manca la chiave di Gemini: le previsioni e le risposte non possono essere calcolate. Scrivi "
          "`GEMINI_API_KEY=...` nel file `.env` nella cartella del progetto (una chiave gratuita si ottiene "
          "su Google AI Studio) e ricarica la pagina.",
    "en": "The Gemini key is missing: predictions and answers cannot be computed. Write "
          "`GEMINI_API_KEY=...` in the `.env` file in the project folder (a free key comes from Google AI "
          "Studio) and reload the page.",
}


def missing(paths: list) -> list[str]:
    return [str(Path(p).relative_to(ROOT)) if Path(p).is_absolute() else str(p)
            for p in paths if not Path(p).exists()]


def need(paths: list, build: str, lang: str = "en") -> None:
    """Stop the page with a clear message when a file it reads is missing."""
    gone = missing(paths)
    if gone:
        st.error(MISSING[lang].format(files=", ".join(f"`{g}`" for g in gone), build=build))
        st.stop()


@st.cache_data(show_spinner=False, ttl=60)
def has_key() -> bool:
    try:
        return bool(llm.api_keys())
    except SystemExit:  # api_keys() exits when no key is set
        return False


def warn_no_key(lang: str = "en") -> bool:
    """Show the missing-key message; True when the key is there."""
    if has_key():
        return True
    st.warning(NO_KEY[lang])
    return False
