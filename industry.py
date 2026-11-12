import difflib
import json
import re
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv

RAW_PATH = "/Users/davidli/Downloads/cyqdjvzj3a9x9p4v.csv"
PANEL_PATH = "data/crsp_daily.parquet"
SUBMISSIONS_PATH = "data/sec/submissions/submissions.zip"
TICKERS_PATH = "data/sec/tickers/company_tickers.json"
FF48_PATH = "data/ff48/Siccodes48.zip"
OUT_PATH = "data/industry.csv"
START, END = "2009-01-01", "2023-12-31"
EXCHANGES = ["N", "A", "Q"]
DROP_WORDS = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "LP", "LLC",
    "THE", "NEW", "HOLDINGS", "HOLDING", "HLDGS", "GROUP", "GRP", "SA", "NV", "AG", "SE", "CL", "COS",
}
TRAILING_WORDS = {
    "DEL", "DE", "MASS", "MA", "OH", "OHIO", "NY", "PA", "MD", "VA", "NJ", "CALIF", "CA", "TEX", "TX", "FLA", "FL",
    "MINN", "MN", "WIS", "WI", "IND", "ILL", "MICH", "GA", "NC", "SC", "CONN", "COLO", "ORE", "WASH", "MO", "KY",
    "TENN", "LA", "NEV", "ARIZ", "OKLA", "IOWA", "KAN", "UT", "IN", "I", "CORPORA",
}
ABBREVIATIONS = {
    "ACQ": "ACQUISITION", "FINL": "FINANCIAL", "SVCS": "SERVICES", "SVC": "SERVICE", "NATL": "NATIONAL",
    "PUB": "PUBLIC", "MGMT": "MANAGEMENT", "INDS": "INDUSTRIES", "LABS": "LABORATORIES", "INTL": "INTERNATIONAL",
    "PHARMA": "PHARMACEUTICALS", "PHARMS": "PHARMACEUTICALS", "BANCSHS": "BANCSHARES", "SYS": "SYSTEMS",
}
SIMILARITY = 0.6
FUZZY_SIMILARITY = 0.85


def norm_name(s):
    s = re.sub(r"\s*[/\\][A-Z]{2,3}[/\\]?\s*$", "", str(s).upper())
    s = re.sub(r"[^A-Z0-9]+", " ", s.replace("&", " AND "))
    s = re.sub(r"\b([A-Z]) (?=[A-Z]\b)", r"\1", s)
    words = [ABBREVIATIONS.get(w, w) for w in s.split() if w not in DROP_WORDS]
    while len(words) > 1 and words[-1] in TRAILING_WORDS:
        words.pop()
    return " ".join(words)


def similar(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def norm_ticker(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def crsp_ids():
    cols = ["PERMNO", "Ticker", "IssuerNm", "PrimaryExch", "DlyCalDt"]
    reader = pv.open_csv(
        RAW_PATH,
        read_options=pv.ReadOptions(block_size=1 << 26),
        convert_options=pv.ConvertOptions(include_columns=cols, column_types={c: pa.string() for c in cols}),
    )
    parts = []
    for b in reader:
        date = b.column("DlyCalDt")
        keep = pc.and_(
            pc.is_in(b.column("PrimaryExch"), value_set=pa.array(EXCHANGES)),
            pc.and_(pc.greater_equal(date, START), pc.less_equal(date, END)),
        )
        parts.append(b.filter(keep).select(["PERMNO", "Ticker", "IssuerNm"]).to_pandas().drop_duplicates())
    ids = pd.concat(parts).drop_duplicates()
    ids["PERMNO"] = ids["PERMNO"].astype(int)
    return ids


def sec_companies():
    rows = []
    with zipfile.ZipFile(SUBMISSIONS_PATH) as zf:
        for info in zf.infolist():
            if "-submissions-" in info.filename or not info.filename.endswith(".json"):
                continue
            with zf.open(info) as f:
                buf = b""
                while b'"filings"' not in buf:
                    chunk = f.read(1 << 16)
                    if not chunk:
                        break
                    buf += chunk
            cut = buf.find(b',"filings"')
            try:
                d = json.loads(buf[:cut] + b"}") if cut >= 0 else json.loads(buf)
            except json.JSONDecodeError:
                continue
            if not str(d.get("sic") or "").strip():
                continue
            rows.append({
                "cik": int(d["cik"]),
                "sec_name": d.get("name", ""),
                "sic": int(d["sic"]),
                "tickers": d.get("tickers") or [],
                "former": [x.get("name", "") for x in d.get("formerNames") or []],
            })
    return pd.DataFrame(rows)


def ff48_map():
    with zipfile.ZipFile(FF48_PATH) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")
    ranges, names, current = [], {}, None
    for line in text.splitlines():
        head = re.match(r"^\s*(\d+)\s+(\S+)\s+(.+?)\s*$", line)
        rng = re.match(r"^\s*(\d{4})-(\d{4})", line)
        if rng:
            ranges.append((int(rng.group(1)), int(rng.group(2)), current))
        elif head:
            current = int(head.group(1))
            names[current] = head.group(2)
    return ranges, names


def to_ff48(sic, ranges):
    for lo, hi, ind in ranges:
        if lo <= sic <= hi:
            return ind
    return 48


def main():
    ids = crsp_ids()
    sec = sec_companies()
    with open(TICKERS_PATH) as f:
        listed = pd.DataFrame(json.load(f).values())
    print(f"CRSP stocks {ids['PERMNO'].nunique():,}  SEC companies with SIC {len(sec):,}")

    name_index, tick_index, sec_names, word_index = {}, {}, {}, {}
    for r in sec.itertuples():
        names = {norm_name(r.sec_name), *map(norm_name, r.former)} - {""}
        sec_names[r.cik] = names
        for n in names:
            name_index.setdefault(n, set()).add(r.cik)
            word_index.setdefault(n.split()[0], set()).add(n)
        for t in r.tickers:
            for key in {norm_ticker(t), norm_ticker(str(t).split("-")[0])}:
                tick_index.setdefault(key, set()).add(r.cik)
    for r in listed.itertuples():
        if r.cik_str in sec_names:
            for key in {norm_ticker(r.ticker), norm_ticker(str(r.ticker).split("-")[0])}:
                tick_index.setdefault(key, set()).add(r.cik_str)

    def best_similarity(names, cik):
        return max((similar(a, b) for a in names for b in sec_names[cik]), default=0)

    def fuzzy(names):
        scores = {}
        for a in names:
            for b in word_index.get(a.split()[0], ()):
                score = similar(a, b)
                if score >= FUZZY_SIMILARITY:
                    for cik in name_index[b]:
                        scores[cik] = max(scores.get(cik, 0), score)
        if not scores:
            return set()
        top = max(scores.values())
        return {c for c, v in scores.items() if v == top}

    rows = []
    for permno, g in ids.groupby("PERMNO"):
        names = {norm_name(n) for n in g["IssuerNm"].dropna()} - {""}
        ticks = {norm_ticker(t) for t in g["Ticker"].dropna()} - {""}
        by_name = set().union(*(name_index.get(n, set()) for n in names))
        by_tick = set().union(*(tick_index.get(t, set()) for t in ticks))
        both = by_name & by_tick
        tick_ok = {c for c in by_tick if best_similarity(names, c) >= SIMILARITY}
        fuzzy_c = fuzzy(names) if not by_name and not tick_ok else set()
        if len(both) == 1:
            cik, method = next(iter(both)), "name_and_ticker"
        elif len(by_name) == 1:
            cik, method = next(iter(by_name)), "name"
        elif len(tick_ok) == 1:
            cik, method = next(iter(tick_ok)), "ticker_and_similar_name"
        elif len(fuzzy_c) == 1:
            cik, method = next(iter(fuzzy_c)), "similar_name"
        else:
            cik, method = None, "ambiguous" if by_name or tick_ok or fuzzy_c else "none"
        rows.append({"PERMNO": permno, "cik": cik, "method": method})
    out = pd.DataFrame(rows).merge(sec[["cik", "sec_name", "sic"]], on="cik", how="left")
    out["cik"] = out["cik"].astype("Int64")
    out["sic"] = out["sic"].astype("Int64")

    ranges, ff_names = ff48_map()
    out["ff48"] = out["sic"].map(lambda s: to_ff48(int(s), ranges) if pd.notna(s) and s > 0 else pd.NA).astype("Int64")
    out["ff48_name"] = out["ff48"].map(ff_names)
    crsp_name = ids.groupby("PERMNO")["IssuerNm"].last()
    out.insert(1, "crsp_name", out["PERMNO"].map(crsp_name))
    out.to_csv(OUT_PATH, index=False)

    panel = pd.read_parquet(PANEL_PATH, columns=["PERMNO", "DlyPrc", "DlyVol"])
    dv = (panel["DlyPrc"].abs() * panel["DlyVol"]).groupby(panel["PERMNO"]).sum()
    matched = out.set_index("PERMNO")["ff48"].notna()
    print(out["method"].value_counts().to_string())
    print(f"matched stocks {matched.mean():.3f}  matched share of dollar volume {dv[matched.reindex(dv.index, fill_value=False)].sum() / dv.sum():.3f}")
    print(out["ff48_name"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
