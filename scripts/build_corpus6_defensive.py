#!/usr/bin/env python3
"""Offline-capable defensive dataset builder. Python 3.10+, standard library."""

import argparse, collections, csv, datetime, gzip, hashlib, html, io, json
import re, shutil, sqlite3, sys, time, unicodedata, urllib.parse, urllib.request
import zipfile
from pathlib import Path

LANG = ("en", "ja", "id", "ko", "ar", "zh-Hans")
PARTS = ("train", "validation", "test")
RAW = "https://raw.githubusercontent.com/"
ZIP = "https://codeload.github.com/"
ASVS = "OWASP_Application_Security_Verification_Standard_5.0.0_"
GB = 1024**3
csv.field_size_limit(16 * 1024**2)
# Match only reviewed project URLs in the catalogue. Never follow arbitrary Markdown links.
# ID -> URL marker, license profile, attribution.
REG = {
    "asvs": (
        "github.com/OWASP/ASVS",
        "CC-BY-SA-4.0",
        "OWASP Foundation, ASVS 5.0.0 and translators incl. owasp-ja (draft)",
    ),
    "kev": ("github.com/cisagov/kev-data", "CC0-1.0", "CISA KEV"),
    "masvs": ("github.com/OWASP/masvs", "CC-BY-SA-4.0", "OWASP MASVS contributors"),
    "cwe": ("cwe.mitre.org/data/downloads", "MITRE-CWE", "MITRE CWE"),
    "top10": ("owasp.org/Top10/2025", "CC-BY-3.0", "OWASP Top 10 Team 2025"),
    "capa": ("github.com/mandiant/capa-rules", "Apache-2.0", "Mandiant capa-rules contributors"),
    "sigma": ("github.com/SigmaHQ/sigma", "DRL-1.1", "SigmaHQ and individual rule authors"),
    "ocsf": ("github.com/ocsf/ocsf-schema", "Apache-2.0", "OCSF contributors"),
    "attack": (
        "attack.mitre.org/resources/attack-data-and-tools",
        "MITRE-ATTACK",
        "The MITRE Corporation",
    ),
    "ghsa": ("github.com/github/advisory-database", "CC-BY-4.0", "GitHub Advisory Database"),
    "nvd": (
        "nvd.nist.gov/vuln/data-feeds",
        "NIST-NVD-metrics",
        "NIST NVD, numeric scores and identifiers only",
    ),
    "ctu": (
        "stratosphereips.org/datasets-ctu13",
        "CC-BY",
        "Garcia et al., An Empirical Comparison of Botnet Detection Methods, 2014. CTU-13",
    ),
    "uwf": ("datasets.uwf.edu", "CC-BY", "University of West Florida Network Traffic Flow Datasets"),
    "ember": (
        "huggingface.co/datasets/mayfloret/EMBER2024",
        "Apache-2.0",
        "EMBER2024, mayfloret on Hugging Face, derived feature counts only",
    ),
}
TERMS = {
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "Apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0",
    "DRL-1.1": "https://github.com/SigmaHQ/Detection-Rule-License",
    "MITRE-CWE": "https://cwe.mitre.org/about/termsofuse.html",
    "MITRE-ATTACK": "https://attack.mitre.org/resources/legal-and-branding/terms-of-use/",
    "NIST-NVD-metrics": "https://nvd.nist.gov/developers/start-here",
}


def sha(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def clean(x):
    return " ".join(unicodedata.normalize("NFKC", str(x)).split())


def norm(x):
    return clean(x).casefold()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def links(text):
    return sorted(set(re.findall(r"https://[^\s\])<>\x60]+", text)))


def match(url):
    for k, (marker, _, _) in REG.items():
        if any(
            url == prefix or url.startswith(prefix + "/") or url.startswith(prefix + ".html")
            for prefix in ("https://" + marker, "https://www." + marker)
        ):
            return k
    return ""


def plan(text, args):
    urls = links(text)
    mapped = {match(url) for url in urls}
    selected = [k for k in REG if k in mapped and (not args.only or k in args.only)]
    require(set(args.only or []) <= set(selected), "Sumber tidak ditemukan di katalog")
    listing = []
    for url in urls:
        k = match(url)
        if k:
            reason = "project reference; selected fields only" if k in selected else "excluded by --only"
        elif re.search("ro.ecu.edu.au", url):
            reason = "CC BY-NC; intended use not established"
        elif re.search("unb.ca|androzoo|drebin|sorel|bodmas|mal-net|mcfp|malware_c2", url, re.I):
            reason = "access terms, separate approval, mixed archive or data reuse unresolved"
        elif re.search("github.com|developer|docs|learn.microsoft|cheatsheet|raw.github", url):
            reason = "code, docs, mirror or reference; no separate dataset adapter"
        else:
            reason = "portal, license, duplicate reference or unverified data rights"
        listing.append(dict(url=url, adapter=k, reason=reason))
    return selected, listing


def fetch(url, expected=None):
    """Immutable, URL-keyed cache. Never extract an archive to the filesystem."""
    global transferred
    dest = cache / sha(url)
    info = dest.with_suffix(".sha256")
    tmp = dest.with_suffix(".part")
    if dest.exists() and not args.refresh:
        h = hashlib.sha256()
        with dest.open("rb") as f:
            for b in iter(lambda: f.read(1024 * 1024), b""):
                h.update(b)
        digest = h.hexdigest()
        if info.exists():
            require(info.read_text().strip() == digest, "cache checksum mismatch, run --refresh")
    else:
        require(not args.offline, "offline cache miss: " + url)
        require(transferred < args.max_gib * GB, "download budget exhausted")
        for attempt in range(args.retries + 1):
            try:
                h = hashlib.sha256()
                request = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Corpus6/1.0 academic-data-client",
                        "Accept-Encoding": "identity",
                    },
                )
                with urllib.request.urlopen(request, timeout=args.timeout) as r, tmp.open("wb") as f:
                    require(r.status == 200 and r.url.startswith("https://"), "invalid response")
                    size = int(r.headers.get("Content-Length", "0"))
                    require(transferred + size <= args.max_gib * GB, "download budget exceeded")
                    require(
                        shutil.disk_usage(cache).free > size + 128 * 1024**2, "insufficient disk space"
                    )
                    for block in iter(lambda: r.read(1024 * 1024), b""):
                        transferred += len(block)
                        require(transferred <= args.max_gib * GB, "download budget exceeded")
                        h.update(block)
                        f.write(block)
                    require(f.tell() > 0 and (not size or size == f.tell()), "truncated response")
                digest = h.hexdigest()
                if expected:
                    require(digest == expected, "remote checksum mismatch")
                tmp.replace(dest)
                break
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                if attempt == args.retries or isinstance(exc, ValueError):
                    raise
                time.sleep(min(12, 2**attempt))
    if expected:
        require(expected == digest, "unexpected content checksum")
    info.write_text(digest)
    report["files"][url] = {"bytes": dest.stat().st_size, "sha256": digest, "source": current}
    return dest


def note(name, content):
    (out / "notices" / name).write_bytes(content)


def textfile(p):
    return p.read_text(encoding="utf-8-sig")


def getjson(url):
    return json.loads(textfile(fetch(url)))


def err(unit, e):
    stats["errors"].append([unit, str(e)[:360]])
    print("  !", unit, str(e)[:160], file=sys.stderr, flush=True)


def member(z, suffix):
    return next(x for x in z.namelist() if x.endswith("/" + suffix) or x == suffix)


def preserve(z, project):
    evidence = []

    for m in z.infolist():
        if (
            re.fullmatch(r"[^/]+/(?:LICENSE|COPYING|NOTICE)(?:\.[\w-]+)?", m.filename, re.I)
            and m.file_size < 500000
        ):
            evidence.append(z.read(m))
            note(project + "-" + Path(m.filename).name + ".txt", evidence[-1])
    conditions = {
        "kev": (b"cc0 1.0",),
        "sigma": (b"detection rule license", b"1.1"),
        "ocsf": (b"apache license", b"version 2.0"),
        "capa": (b"apache license", b"version 2.0"),
        "ghsa": (b"attribution 4.0 international",),
    }
    evidence = b" ".join(evidence).lower()
    require(
        all(x in evidence for x in conditions[project]), "review changed project license: " + project
    )


def index(url):
    refs = re.findall(r'href="([^"]+)"', textfile(fetch(url)), re.I)
    for ref in sorted(set(refs)):
        name = urllib.parse.unquote(ref.rstrip("/"))
        if not name or name.startswith(".") or not re.fullmatch(r"[\w .,()+-]+", name):
            continue
        yield url + urllib.parse.quote(name) + ("/" if ref.endswith("/") else "")


def six(s):
    v = s.split("|")
    require(len(v) == 6, "language count")
    return v


# Hand-authored prompts. Names, IDs, quoted evidence and numeric data remain unchanged.
PROMPTS = {
    "asvs": six(
        "What does ASVS 5.0.0 require for {}?|ASVS 5.0.0 の {} の要件は何ですか。|Apa persyaratan ASVS 5.0.0 untuk {}?|ASVS 5.0.0의 {} 요구 사항은 무엇인가요?|ما متطلب {} في معيار ASVS 5.0.0؟|ASVS 5.0.0 对 {} 有什么要求？"
    ),
    "kev": six(
        "When was {} added to the KEV catalog?|{} が KEV に登録された日付はいつですか。|Kapan {} masuk katalog KEV?|{}의 KEV 등록일은 언제인가요?|متى أُضيف {} إلى سجل KEV؟|{} 何时被列入 KEV 目录？"
    ),
    "ghsa": six(
        "Which fixes are recorded for {}? Check the applicable release branch.|{} の修正バージョンは何ですか。対象ブランチも確認してください。|Versi perbaikan apa yang tercatat untuk {}? Periksa cabang rilis terkait.|{}에 기록된 수정 버전은 무엇인가요? 해당 릴리스 브랜치도 확인하세요.|ما الإصدارات المصححة المسجلة في {}؟ تحقق من فرع الإصدار المعني.|{} 记录了哪些修复版本？请核对相应的发布分支。"
    ),
    "nvd": six(
        "What base score is recorded for {}?|{} の基本値はいくつですか。|Berapa skor dasar yang tercatat untuk {}?|{}의 기본 점수는 얼마인가요?|ما الدرجة الأساسية المسجلة لـ {}؟|{} 的基础评分是多少？"
    ),
    "cwe": six(
        "What is the official English weakness name for {}?|{} の弱点の英語名は何ですか。|Apa nama resmi kelemahan {} dalam bahasa Inggris?|{}의 공식 영문 약점 이름은 무엇인가요?|ما الاسم الإنجليزي الرسمي لنقطة الضعف {}؟|{} 的官方英文弱点名称是什么？"
    ),
    "lookup": six(
        "Which identifier corresponds to this reference in {}?|{} で次の項目に対応する識別子は何ですか。|Apa pengenal untuk entri berikut di {}?|{}에서 다음 항목의 식별자는 무엇인가요?|ما معرّف هذا البند في {}؟|下列条目在 {} 中的标识符是什么？"
    ),
    "count": six(
        "Which category has the highest count in {}? Report ties.|{} で件数が最多の区分はどれですか。同数の場合はすべて挙げてください。|Kategori mana yang jumlahnya terbanyak di {}? Sertakan semua jika seri.|{}에서 건수가 가장 많은 범주는 무엇인가요? 동률이면 모두 답하세요.|ما الفئة الأكثر عددًا في {}؟ اذكر كل الفئات المتعادلة.|{} 中哪个类别的数量最多？如有并列请列出全部。"
    ),
}
PREFIX = {
    "kev": six("Date added|登録日|Tanggal masuk|등록일|تاريخ الإضافة|收录日期"),
    "ghsa": six(
        "Recorded fixes|記載の修正バージョン|Versi perbaikan tercatat|기록된 수정 버전|الإصدارات المصححة المسجلة|记录的修复版本"
    ),
    "nvd": six("Base score|基本値|Skor dasar|기본 점수|الدرجة الأساسية|基础评分"),
    "cwe": six("English name|英語名|Nama Inggris|영문 이름|الاسم الإنجليزي|英文名称"),
    "lookup": six("Identifier|識別子|Pengenal|식별자|المعرّف|标识符"),
    "count": six("Highest count|最多件数|Jumlah terbanyak|최다 건수|أعلى عدد|最高计数"),
}


def find(g):
    while g in parent:
        target = parent[g]
        if target in parent:
            parent[g] = parent[target]
        g = target
    return g


def merge(a, b):
    a, b = find(a), find(b)
    if a != b:
        parent[max(a, b)] = min(a, b)


def emit(group, kind, key, value, evidence="", author="", aliases=()):
    # One logical example always holds six languages. Split only after linking aliases.
    group = clean(group)
    aliases = set(aliases)
    for alias in aliases:
        merge(group, alias)
    values = value if isinstance(value, list) else [str(value)] * 6
    require(len(values) == 6 and all(str(v).strip() for v in values), "incomplete record")
    q = clean(key)
    record = [kind, q, values if kind == "asvs" else clean(values[0]), clean(evidence)]
    fp = sha(dump([kind, norm(q), [norm(v) for v in values], norm(evidence)]))
    cur = db.execute(
        "INSERT OR IGNORE INTO facts VALUES(?,?,?,?,?)", (fp, group, current, dump(record), author)
    )
    if cur.rowcount:
        stats["kept"] += 1
    else:
        stats["duplicates"] += 1
        merge(group, db.execute("SELECT g FROM facts WHERE id=?", (fp,)).fetchone()[0])


def lookup(group, entry, identifier, title="", author=""):
    if title and identifier:
        emit(group, "lookup", entry, identifier, title, author)


def counts(group, name, c):
    if not c:
        return
    high = max(c.values())
    answer = ", ".join(sorted(k for k, v in c.items() if v == high)) + " = " + str(high)
    emit(group, "count", name, answer, dump(dict(sorted(c.items()))))


def asvs():
    note("ASVS-credits.md", fetch(RAW + "OWASP/ASVS/master/README.md").read_bytes())
    licence = fetch(RAW + "OWASP/ASVS/master/LICENSE.md").read_bytes()
    require(b"Attribution-ShareAlike 4.0 International" in licence, "verify ASVS terms")
    note("ASVS-license.txt", licence)
    tables = []
    for lang in ("en", "ja", "id", "ko", "ar", "zh-cn"):
        fname = ASVS + lang + ".csv"
        if lang == "ja":
            with zipfile.ZipFile(fetch(ZIP + "owasp-ja/asvs-ja/zip/HEAD")) as z:
                page = z.read(member(z, "5.0/ja/0x01-Frontispiece.md"))
                require(b"creativecommons.org/licenses/by-sa/4.0" in page, "check Japanese license")
                note("ASVS-ja.md", page)
                data = z.read(member(z, "5.0/docs_ja/" + fname))
        else:
            data = fetch(RAW + "OWASP/ASVS/v5.0.0/5.0/docs_" + lang + "/" + fname).read_bytes()
        rows = {}
        for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
            key = clean(r["req_id"]).lstrip("Vv")
            require(key and key not in rows, "ambiguous req_id " + key)
            rows[key] = r["req_description"].strip()
        tables.append(rows)
    for i in sorted(set.union(*(set(d) for d in tables))):
        a = [d.get(i) for d in tables]
        if not all(a) or any(norm(x) == norm(a[0]) for x in a[1:]):
            stats["filtered"] += 1
            continue
        emit("ASVS:" + i.rsplit(".", 1)[0], "asvs", "V" + i, a)


def kev():
    url = ZIP + "cisagov/kev-data/zip/refs/heads/develop"
    try:
        with zipfile.ZipFile(fetch(url)) as z:
            preserve(z, "kev")
            data = json.loads(z.read(member(z, "known_exploited_vulnerabilities.json")))
    except (OSError, zipfile.BadZipFile):
        data = getjson(
            "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
        )
    stats["version"] = data["catalogVersion"]
    for row in data["vulnerabilities"]:
        key = row["cveID"]
        emit(key, "kev", key, row["dateAdded"])


def masvs():
    data = textfile(fetch(RAW + "OWASP/masvs/master/OWASP_MASVS.yaml"))
    for key, statement in re.findall(r"(?m)^\s*- id: (MASVS-[A-Z]+-\d+)\s+statement: (.+)$", data):
        lookup(key, "OWASP MASVS", key, statement)


def top10():
    data = textfile(fetch(RAW + "OWASP/Top10/master/2025/docs/en/index.md"))
    for key, name in re.findall(r"\[(A\d\d:2025)\s*-\s*([^\]]+)\]", data):
        lookup(key, "OWASP Top 10 2025", key, name)


def cwe():
    legal = fetch(TERMS["MITRE-CWE"]).read_bytes()
    require(b"royalty-free" in legal, "CWE terms changed")
    note("CWE-terms.html.txt", legal)
    with zipfile.ZipFile(fetch("https://cwe.mitre.org/data/csv/2000.csv.zip")) as z:
        with z.open("2000.csv") as f:
            for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                if r["Status"].lower() in ("deprecated", "obsolete"):
                    continue
                k = "CWE-" + r["CWE-ID"]
                emit(k, "cwe", k, r["Name"])


def scalar(text, field):
    m = re.search(r"(?m)^[ \t]*" + field + r":[ \t]*([^\r\n]+)", text)
    return m.group(1).strip().strip("'" + chr(34)) if m else ""


def rules():
    url = (
        ZIP
        + {"capa": "mandiant/capa-rules", "ocsf": "ocsf/ocsf-schema", "sigma": "SigmaHQ/sigma"}[current]
        + "/zip/HEAD"
    )
    with zipfile.ZipFile(fetch(url)) as z:
        preserve(z, current)
        for entry in z.infolist():
            path = entry.filename.partition("/")[2]
            if entry.file_size > 2000000 or not path or path.startswith("."):
                continue
            if current == "ocsf" and path.startswith("events/") and path.endswith(".json"):
                data = json.loads(z.read(entry))
                lookup("ocsf:" + path, "OCSF", data.get("name"), data.get("caption"))
            elif current == "sigma" and path.startswith("rules/") and path.endswith(".yml"):
                text = z.read(entry).decode("utf-8-sig")
                title, rule, who = (scalar(text, k) for k in ["title", "id", "author"])
                if not who or who in [">", "|", ">-", "|-"] or not re.fullmatch("[a-f0-9-]{36}", rule):
                    stats["filtered"] += 1
                    continue
                product = scalar(text, "product")
                lookup("sigma:" + norm(title), "Sigma " + product, rule, title, who)
            elif current == "capa" and path.endswith(".yml"):
                text = z.read(entry).decode("utf-8-sig")
                ns = scalar(text, "namespace")
                if ns and not ns.startswith(("anti-analysis", "nursery")):
                    lookup("capa:" + ns, "capa namespace", ns, scalar(text, "name"))


def attack():
    license_data = fetch(RAW + "mitre-attack/attack-stix-data/master/LICENSE.txt").read_bytes()
    require(b"royalty-free" in license_data, "verify ATT&CK terms")
    note("ATTACK-LICENSE.txt", license_data)
    for domain in ("enterprise", "mobile", "ics"):
        for repo in ("mitre-attack/attack-stix-data", "mitre/cti"):
            try:
                data = getjson(RAW + repo + "/master/" + domain + "-attack/" + domain + "-attack.json")
                for obj in data["objects"]:
                    if (
                        obj["type"] != "course-of-action"
                        or obj.get("revoked")
                        or obj.get("x_mitre_deprecated")
                    ):
                        continue
                    key = next(
                        (
                            r.get("external_id")
                            for r in obj.get("external_references", [])
                            if re.fullmatch("M[0-9]+", r.get("external_id", ""))
                        ),
                        "",
                    )
                    lookup("mitigation:" + key, "ATT&CK " + domain, key, obj["name"])
                break
            except Exception as e:
                if repo == "mitre/cti":
                    err(domain, e)


def ghsa():
    with zipfile.ZipFile(fetch(ZIP + "github/advisory-database/zip/refs/heads/main")) as z:
        preserve(z, "ghsa")
        for item in z.infolist():
            if "/advisories/github-reviewed/" not in item.filename or not item.filename.endswith(
                ".json"
            ):
                continue
            if item.file_size > 8000000:
                stats["filtered"] += 1
                continue
            obj = json.loads(z.read(item))
            if obj.get("withdrawn"):
                continue
            fixes = set()
            for package in obj.get("affected", []):
                p = package.get("package", {})
                for r in package.get("ranges", []):
                    if r.get("type") not in ("SEMVER", "ECOSYSTEM"):
                        continue
                    for event in r.get("events", []):
                        if event.get("fixed"):
                            fixes.add(f"{p['ecosystem']}:{p['name']} {event['fixed']}")
            if not fixes:
                stats["filtered"] += 1
                continue
            aliases = [a for a in obj.get("aliases", []) if re.fullmatch(r"CVE-\d{4}-\d+", a)]
            emit(obj["id"], "ghsa", obj["id"], ", ".join(sorted(fixes)), aliases=aliases)


def stream_array(stream, key):
    """Incremental decoding for large gzip JSON arrays."""
    dec = json.JSONDecoder()
    buf = ""
    while True:
        piece = stream.read(65536)
        require(piece, "array not found")
        buf += piece
        m = re.search('"' + key + r'"\s*:\s*\[', buf)
        if m:
            buf = buf[m.end() :]
            break
        require(len(buf) < 1048576, "excess header")
    while True:
        buf = buf.lstrip(" \t\n\r,")
        if buf.startswith("]"):
            while stream.read(65536):
                pass
            return
        try:
            value, pos = dec.raw_decode(buf)
        except json.JSONDecodeError:
            piece = stream.read(65536)
            require(piece and len(buf) < 32000000, "truncated or malformed array")
            buf += piece
            continue
        yield value
        buf = buf[pos:]


def nvd():
    for year in range(args.since, datetime.date.today().year + 1):
        try:
            path = fetch(f"https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-{year}.json.gz")
            with gzip.open(path, "rt", encoding="utf8") as f:
                for r in stream_array(f, "vulnerabilities"):
                    c = r["cve"]
                    if c.get("vulnStatus") == "Rejected":
                        continue
                    metrics = c.get("metrics", {})
                    scores = [
                        s["cvssData"]
                        for k in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2")
                        for s in metrics.get(k, [])
                        if s.get("source") == "nvd@nist.gov" and "baseScore" in s.get("cvssData", {})
                    ]
                    if not scores:
                        stats["filtered"] += 1
                        continue
                    m = scores[0]
                    emit(c["id"], "nvd", c["id"] + " / NIST CVSS " + m["version"], m["baseScore"])
        except Exception as exc:
            err(str(year), exc)


def summarize_flows(path, ctu):
    c = collections.Counter()
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        first = next(reader)
        cols = [s.lower().strip().lstrip("#") for s in first]
        names = ["label"] if ctu else ["proto", "protocol", "id.proto", "proto_name", "ip_proto"]
        pos = next((cols.index(k) for k in names if k in cols), None)
        if pos is None and not ctu:
            # Only infer a protocol column if its values are recognizable.
            pos = next((i for i, s in enumerate(cols) if s in ("tcp", "udp", "icmp", "icmp6")), None)
            if pos is not None:
                c[cols[pos]] += 1
        require(pos is not None, "CSV lacks label/protocol column")
        for row in reader:
            if pos >= len(row):
                continue
            s = row[pos].strip().lower()
            if ctu:
                s = next((k for k in ("botnet", "normal", "background") if k in s), "other")
            elif s not in ("tcp", "udp", "icmp", "icmp6", "igmp", "ipv6", "sctp", "6", "17", "1"):
                s = "other"
            c[s] += 1
    require(c and set(c) != {"other"}, "no known categories")
    return c


def ctu():
    for number in range(42, 55):
        url = f"https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-{number}/detailed-bidirectional-flow-labels/"
        try:
            items = [u for u in index(url) if u.endswith(".binetflow")]
            require(items, "flow file not found")
            for u in items:
                c = summarize_flows(fetch(u), True)
                counts("ctu:" + str(number), "CTU-13 / " + u.split("/")[-1], c)
        except Exception as exc:
            err(url, exc)


def uwf():
    site = "https://datasets.uwf.edu/data/"
    collections_ = [u for u in index(site) if "/UWF-ZeekData" in u and u.endswith("/")]
    require(collections_, "empty UWF index")

    def walk(url, depth=0):
        require(depth <= 5, "unexpected index depth")
        for u in index(url):
            if u.endswith("/"):
                yield from walk(u, depth + 1)
            elif u.lower().endswith(".csv"):
                yield u

    for base in collections_:
        try:
            files = list(walk(base + "csv/"))
            require(files, "no CSV subset")
            for u in files:
                try:
                    c = summarize_flows(fetch(u), False)
                    counts("uwf:" + base, base.split("/")[-2] + " / " + sha(u)[:10], c)
                except Exception as e:
                    err(u, e)
        except Exception as e:
            err(base, e)


def ember():
    repo = "mayfloret/EMBER2024"
    api = "https://huggingface.co/api/datasets/" + repo
    card = getjson(api)
    require(card.get("cardData", {}).get("license") == "apache-2.0", "check dataset license")
    rev = card["sha"]
    stats["version"] = rev
    assets = getjson(api + "/tree/" + rev)
    for item in assets:
        name = item["path"]
        if not re.fullmatch(r"(APK|Dot_Net|ELF|PDF|Win32|Win64)_(train|test)\.zip", name):
            continue
        try:
            url = "https://huggingface.co/datasets/" + repo + "/resolve/" + rev + "/" + name
            path = fetch(url, item.get("lfs", {}).get("oid"))
            aggregate = collections.defaultdict(collections.Counter)
            with zipfile.ZipFile(path) as z:
                for m in z.infolist():
                    if not m.filename.lower().endswith((".jsonl", ".json", ".ndjson")):
                        continue
                    with z.open(m) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            obj = json.loads(line)
                            label = str(obj.get("label"))
                            if label not in ("0", "1"):
                                continue
                            week = str(obj.get("week_id", "NA"))
                            if not re.fullmatch(r"(?:\d{1,10}|NA)", week):
                                week = "NA"
                            aggregate[week][label] += 1
            require(aggregate, "unsupported feature archive structure")
            for week, c in aggregate.items():
                counts("ember:" + name.split("_")[0] + ":" + week, name[:-4] + " / week_id=" + week, c)
        except Exception as e:
            err(name, e)


def export():
    # Resolve transitive aliases before choosing a partition.
    db.execute("CREATE TABLE groups(g TEXT PRIMARY KEY, root TEXT, rank TEXT, part TEXT)")
    db.execute("CREATE INDEX by_group ON facts(g)")
    db.executemany(
        "INSERT INTO groups VALUES (?,?,?,NULL)",
        (
            (g, find(g), sha(args.seed + "|" + find(g)))
            for (g,) in db.execute("SELECT DISTINCT g FROM facts")
        ),
    )
    roots = [g for g, in db.execute("SELECT DISTINCT root FROM groups ORDER BY rank, root")]
    n = len(roots)
    require(n, "No usable data. See report.json.")
    if n < 3:
        report["warning"] = "Fewer than three independent groups. Validation and test empty."
    valid = round(n * args.split[1] / 100)
    test = round(n * args.split[2] / 100)
    if n >= 3:
        valid = max(1, valid)
        test = max(1, test)
        while valid + test >= n:
            if valid >= test:
                valid -= 1
            else:
                test -= 1
    else:
        valid = test = 0
    db.execute("CREATE INDEX by_root ON groups(root)")
    db.executemany(
        "UPDATE groups SET part=? WHERE root=?",
        (
            ("validation" if i < valid else "test" if i < valid + test else "train", g)
            for i, g in enumerate(roots)
        ),
    )
    report["group_counts"] = dict(train=n - valid - test, validation=valid, test=test)
    report["rows"] = {}
    with (out / "notices" / "credits.jsonl").open("w", encoding="utf8") as credits:
        for item_id, author in db.execute("SELECT id,author FROM facts WHERE author!='' ORDER BY id"):
            credits.write(dump(dict(item_id=item_id, author=author)) + "\n")
    for part in PARTS:
        size = 0
        sql = "SELECT id,root,source,payload,author FROM facts JOIN groups USING(g) WHERE part=? ORDER BY id"
        path = out / (part + ".jsonl")
        with path.with_suffix(".partial").open("w", encoding="utf8") as f:
            for fp, root, key, payload, author in db.execute(sql, (part,)):
                kind, topic, val, evidence = json.loads(payload)
                license_id = REG[key][1]
                for i, lang in enumerate(LANG):
                    q = PROMPTS[kind][i].format(topic)
                    if evidence:
                        q += "\n" + evidence
                    a = val[i] if kind == "asvs" else PREFIX[kind][i] + ": " + val
                    obj = dict(
                        id=fp + "-" + lang,
                        item_id=fp,
                        group_id=root,
                        language=lang,
                        split=part,
                        source=key,
                        license=license_id,
                        task=kind,
                        review_status="unreviewed",
                        provenance="aligned_source" if kind == "asvs" else "localized_template",
                        messages=[dict(role="user", content=q), dict(role="assistant", content=a)],
                    )
                    if author:
                        obj["author_ref"] = "notices/credits.jsonl#" + fp
                    f.write(dump(obj) + "\n")
                    size += 1
        path.with_suffix(".partial").replace(path)
        report["rows"][part] = size
    require(
        db.execute("SELECT COUNT(*) FROM groups WHERE part IS NULL").fetchone()[0] == 0, "split missing"
    )
    print("JSONL:", report["rows"], flush=True)


def main():
    global args, db, out, cache, report, stats, current, transferred, parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "catalog",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("MalwareResearch-6L_Dataset_Catalogue_Expanded.md"),
    )
    ap.add_argument("--out", type=Path, default=Path("corpus6"))
    ap.add_argument("--cache", type=Path, default=Path("cache6"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--all", action="store_true", help="All supported dataset profiles, including large archives"
    )
    mode.add_argument("--only", nargs="+", choices=REG)
    ap.add_argument("--plan", action="store_true", help="Show candidate sources, no download")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--seed", default="corpus6-v1")
    ap.add_argument("--split", nargs=3, type=int, default=[90, 5, 5], metavar=("TRAIN", "VALID", "TEST"))
    ap.add_argument("--since", type=int, default=2002, help="first NVD feed year")
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument(
        "--max-gib", type=float, default=64, help="max total network transfer per run in GiB"
    )
    args = ap.parse_args()
    if args.offline and args.refresh:
        ap.error("incompatible flags")
    if min(args.split) <= 0 or sum(args.split) != 100:
        ap.error("expected positive percentages totaling 100")
    if not (
        0 < args.max_gib
        and args.timeout > 0
        and 0 <= args.retries <= 10
        and 2002 <= args.since <= datetime.date.today().year
    ):
        ap.error("invalid budget, timeout, retries or year")
    catalog = textfile(args.catalog)
    candidates, listing = plan(catalog, args)
    if args.plan:
        for k in candidates:
            print(k, *REG[k], sep=" | ")
        print(len(listing), "catalog URLs. Default run: asvs kev masvs cwe top10. --all: all above.")
        return 0
    if not args.all and not args.only:
        candidates = [k for k in candidates if k in ("asvs", "kev", "masvs", "cwe", "top10")]
    require(candidates, "no supported dataset in catalog")
    if "asvs" in candidates:
        require(
            "https://github.com/owasp-ja/asvs-ja" in links(catalog),
            "missing Japanese source in catalogue",
        )
    out = args.out
    cache = args.cache
    require(not out.exists(), "output exists, choose a new --out directory")
    out.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)
    (out / "notices").mkdir()
    for row in listing:
        if row["adapter"] and row["adapter"] not in candidates:
            row["reason"] = "outside selected run"
    with (out / "catalog.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["url", "adapter", "reason"])
        w.writeheader()
        w.writerows(listing)
    transferred = 0
    parent = {}
    report = dict(
        started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        catalog_sha256=sha(catalog),
        requested=candidates,
        files={},
        sources={},
        split=args.split,
        seed=args.seed,
        changes="Selected fields, normalized names, original multilingual templates and grouped aggregates. No endorsement.",
        nvd_notice="This product uses data from the NVD API but is not endorsed or certified by the NVD.",
    )
    db = sqlite3.connect(out / "staging.sqlite3")
    db.execute("CREATE TABLE facts(id TEXT PRIMARY KEY,g TEXT,source TEXT,payload TEXT,author TEXT)")
    adapters = dict(
        asvs=asvs,
        kev=kev,
        masvs=masvs,
        cwe=cwe,
        top10=top10,
        ocsf=rules,
        sigma=rules,
        capa=rules,
        attack=attack,
        ghsa=ghsa,
        nvd=nvd,
        ctu=ctu,
        uwf=uwf,
        ember=ember,
    )
    failed = False
    try:
        for current in candidates:
            print("Processing", current, flush=True)
            marker, lic, author = REG[current]
            stats = dict(
                kept=0,
                duplicates=0,
                filtered=0,
                errors=[],
                license=lic,
                attribution=author,
                terms=TERMS.get(lic, "https://" + marker),
                url="https://" + marker,
            )
            report["sources"][current] = stats
            try:
                adapters[current]()
                require(stats["kept"] + stats["duplicates"], "no supported records")
            except Exception as e:
                err(current, e)
            db.commit()
            if stats["errors"]:
                failed = True
            stats["status"] = ("partial" if stats["kept"] else "failed") if stats["errors"] else "ok"
            print(current, stats["status"], stats["kept"], flush=True)
            write(out / "report.json", report)
        export()
        report["status"] = "partial" if failed else "ok"
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        report["download_bytes"] = transferred
        report["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write(out / "report.json", report)
        db.close()
    (out / "staging.sqlite3").unlink()
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
