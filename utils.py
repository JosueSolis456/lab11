from __future__ import annotations
import pandas as pd, numpy as np, re, json, io
from typing import List, Tuple
from dateutil import parser

SPANISH_POS = set("""
excelente bueno buena bien genial óptimo ok mejora satisfactorio rápido fluido libre ágil seguro
perfecto fantástico maravilloso increíble estupendo magnífico positivo favorable agradable
""".split())

SPANISH_NEG = set("""
malo mala mal lento fatal choque accidente colapsado tráfico trafico congestionado cerrado bloqueo
pésimo horrible terrible desastre caos problema dificultad complicado negativo desfavorable
""".split())

MENTION_RE = re.compile(r'@([A-Za-z0-9_]+)')
HASHTAG_RE = re.compile(r'#(\w+)')
URL_RE = re.compile(r'https?://\S+')
RT_RE = re.compile(r'\brt\b\s*@\w+:?', re.I)

def _decode_bytes(b: bytes):
    for enc in ("utf-8", "utf-16", "utf-8-sig", "latin-1"):
        try:
            return b.decode(enc)
        except Exception:
            continue
    return b.decode("utf-8", errors="ignore")

def _clean_text(s: str) -> str:
    s = str(s)
    s = URL_RE.sub("", s)
    s = RT_RE.sub("", s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def try_parse_date(x: str):
    try:
        return parser.parse(x)
    except Exception:
        return pd.NaT

def load_any(path_or_buffer) -> pd.DataFrame:
    """
    Carga CSV, TXT (un tweet por línea), o JSONL (tweets) posiblemente UTF-16.
    Retorna dataframe con al menos columna 'text' y opcional 'date','user'.
    """
    name = getattr(path_or_buffer, "name", None)
    raw_bytes = None
    if hasattr(path_or_buffer, "read"):
        raw = path_or_buffer.read()
        raw_bytes = raw if isinstance(raw, (bytes, bytearray)) else str(raw).encode("utf-8")
        text = _decode_bytes(raw_bytes)
        buf = io.StringIO(text)
    else:
        with open(path_or_buffer, "rb") as f:
            raw_bytes = f.read()
        text = _decode_bytes(raw_bytes)
        buf = io.StringIO(text)

    # Detección JSONL
    if (name and name.lower().endswith((".jsonl",".ndjson"))) or text.lstrip().startswith("{"):
        try:
            df = pd.read_json(io.StringIO(text), lines=True)
        except ValueError:
            rows = []
            for ln in text.splitlines():
                ln = ln.strip()
                if not ln: continue
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    rows.append({"text": ln})
            df = pd.DataFrame(rows)
    else:
        # Detección CSV/TSV
        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception:
            try:
                df = pd.read_csv(io.StringIO(text), sep="\t")
            except Exception:
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                df = pd.DataFrame({"text": lines})

    # Normalizar columnas
    df.columns = [str(c).lower() for c in df.columns]
    
    if "text" not in df.columns:
        for c in ("tweet","full_text","content","message","body","rawcontent"):
            if c in df.columns:
                df = df.rename(columns={c: "text"})
                break
    if "text" not in df.columns:
        df["text"] = df.iloc[:, 0].astype(str)
    
    if "rawcontent" in df.columns:
        df["text"] = df["rawcontent"].astype(str).map(_clean_text)
    else:
        df["text"] = df["text"].astype(str).map(_clean_text)

    def _normalize_list_field(val):
        if isinstance(val, list):
            out = []
            for v in val:
                if isinstance(v, dict):
                    for k in ("tag","text","name","hashtag","screen_name","username"):
                        if v.get(k):
                            out.append(str(v.get(k)).lower().lstrip("#@"))
                            break
                else:
                    out.append(str(v).lower().lstrip("#@"))
            return [x for i, x in enumerate(out) if x and x not in out[:i]]
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
                return _normalize_list_field(parsed)
            except Exception:
                return [t.lower().lstrip("#") for t in HASHTAG_RE.findall(val)] if HASHTAG_RE.findall(val) else []
        return []

    def _extract_row_hashtags(r):
        if "hashtags" in r and isinstance(r["hashtags"], (list, str)):
            out = _normalize_list_field(r["hashtags"])
            if out:
                return out
        ents = r.get("entities") if isinstance(r.get("entities"), dict) else None
        if ents:
            h = ents.get("hashtags") or ents.get("tags") or ents.get("topics")
            if h:
                out = _normalize_list_field(h)
                if out:
                    return out
        for col in ("rawcontent","content","text"):
            if col in r and isinstance(r[col], str) and r[col].strip():
                found = HASHTAG_RE.findall(str(r[col]))
                if found:
                    return [f.lower().lstrip("#") for f in found]
        return []

    def _extract_row_mentions(r):
        if "mentions" in r and isinstance(r["mentions"], (list, str)):
            out = _normalize_list_field(r["mentions"])
            if out:
                return out
        ents = r.get("entities") if isinstance(r.get("entities"), dict) else None
        if ents:
            ums = ents.get("user_mentions") or ents.get("mentionedUsers")
            if ums:
                out = []
                for u in _normalize_list_field(ums):
                    out.append(u)
                if out:
                    return out
        txt = str(r.get("text") or "")
        found = MENTION_RE.findall(txt)
        return [f.lower() for f in found] if found else []

    df["mentions"] = df.apply(lambda r: _extract_row_mentions(r), axis=1)
    df["hashtags"] = df.apply(lambda r: _extract_row_hashtags(r), axis=1)

    # Inferencia de fecha
    date_col = None
    for c in ("date","created_at","fecha","time","timestamp","datetime"):
        if c in df.columns:
            date_col = c
            break
    if date_col:
        df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    else:
        df["date"] = pd.NaT

    # Inferencia de usuario
    if "user" not in df.columns:
        for c in ("usuario","author","screen_name","username","from","user.name"):
            if c in df.columns:
                df = df.rename(columns={c:"user"})
                break
    if "user" not in df.columns:
        df["user"] = df["text"].str.extract(r'^@([A-Za-z0-9_]+)')[0]
    
    def extract_username(u):
        if isinstance(u, dict):
            if "username" in u:
                return u["username"]
            if "user" in u and isinstance(u["user"], dict):
                return u["user"].get("username")
            if "screen_name" in u:
                return u["screen_name"]
            return str(u)
        return u
    
    if "user" in df.columns:
        df["user"] = df["user"].apply(extract_username)

    def sent_score(txt: str) -> int:
        toks = re.findall(r'\w+', str(txt).lower())
        pos = sum(1 for w in toks if w in SPANISH_POS)
        neg = sum(1 for w in toks if w in SPANISH_NEG)
        return pos - neg
    
    df["sentiment_score"] = df["text"].apply(sent_score)
    df["sentiment_label"] = pd.cut(
        df["sentiment_score"], 
        bins=[-999, -1, 0, 999], 
        labels=["Negativo","Neutro","Positivo"]
    )

    return df

def build_mention_edges(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construye un dataframe de aristas (src, dst, weight) desde las menciones.
    """
    rows = []
    for _, r in df.iterrows():
        src = r.get("user", None)
        for dst in r.get("mentions", []):
            if pd.notna(src) and dst:
                rows.append((str(src), str(dst)))
    if not rows:
        return pd.DataFrame(columns=["src","dst","weight"])
    edf = pd.DataFrame(rows, columns=["src","dst"])
    edf["weight"] = 1
    edf = edf.groupby(["src","dst"], as_index=False)["weight"].sum()
    return edf
