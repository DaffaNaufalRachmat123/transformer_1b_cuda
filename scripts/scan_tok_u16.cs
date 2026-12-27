using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

class ScanTokU16 {
    static byte[] vocabBlob;
    static int[] tokOff = new int[65536];
    static int[] tokLen = new int[65536];

    // Bitflags for single-pass ASCII/Latin word dictionary
    const int F_EN    = 1 << 0;
    const int F_ID    = 1 << 1;
    const int F_EU    = 1 << 2;
    const int F_CODE  = 1 << 3;
    const int F_MATH  = 1 << 4;
    const int F_CYBER = 1 << 5;
    const int F_SCI   = 1 << 6;

    static Dictionary<string, int> WORD_FLAGS = new Dictionary<string, int>(StringComparer.Ordinal);

    static void AddWords(int flag, params string[] words) {
        foreach (string w in words) {
            int cur;
            WORD_FLAGS.TryGetValue(w, out cur);
            WORD_FLAGS[w] = cur | flag;
        }
    }

    static string[] JA_MATH  = { "数学","定理","証明","方程式","微分","積分" };
    static string[] JA_CYBER = { "脆弱性","セキュリティ","暗号化","認証" };
    static string[] JA_SCI   = { "科学","物理","化学","生物","医学","研究","実験","論文" };

    static string[] KO_MATH  = { "방정식","정리","미적분","수학","확률" };
    static string[] KO_CYBER = { "취약점","보안","암호화","인증" };
    static string[] KO_SCI   = { "과학","물리","화학","생물","의학","연구","실험" };

    static string[] ZH_MATH  = { "数学","方程","定理","证明","微积分","概率" };
    static string[] ZH_CYBER = { "漏洞","网络安全","加密","身份验证" };
    static string[] ZH_SCI   = { "科学","物理","化学","生物","医学","研究","实验" };

    static string[] AR_MATH  = { "معادلة","مبرهنة","رياضيات","التكامل","المصفوفة" };
    static string[] AR_CYBER = { "ثغرة","الأمن السيبراني","التشفير","المصادقة" };
    static string[] AR_SCI   = { "الفيزياء","الكيمياء","الأحياء","الطب","العلوم","تجربة","جزيء" };

    static void InitDict() {
        AddWords(F_EN, "the","and","of","to","in","is","that","for","with","was","are","have",
                 "this","from","not","which","by","be","on","as","at","or","were","been","their","they","would","about");
        AddWords(F_ID, "yang","dan","dengan","untuk","dari","dalam","pada","tidak","adalah","ini",
                 "saya","kamu","atau","oleh","tersebut","dapat","juga","akan","sebagai","menjadi","bahwa","karena","telah","antara","sebuah");
        AddWords(F_EU, "der","die","das","und","ein","eine","nicht","ist","mit","von","den","dem",
                 "les","des","une","est","pour","dans","que","qui","sur","avec","pas","plus",
                 "los","las","del","con","una","para","por","como","pero","sus",
                 "não","com","uma","dos","pelo","van","het","een","voor","met","zijn",
                 "och","att","det","som","för","med","nie","się","jest","oraz","przez",
                 "của","không","những","được","trong","với");
        AddWords(F_CODE, "include","function","return","struct","class","public","private",
                 "import","const","void","nullptr","def","package","func","typedef","printf",
                 "namespace","template","async","await","boolean","interface","implements","malloc","sizeof");
        AddWords(F_MATH, "theorem","lemma","corollary","equation","polynomial","derivative","integral",
                 "matrix","algebra","calculus","geometry","probability","eigenvalue","manifold",
                 "persamaan","teorema","matematika","turunan","kalkulus","integral","matriks");
        AddWords(F_CYBER, "cve","cwe","owasp","rfc","tls","aes","sha256","vulnerability","authentication",
                 "encryption","firewall","xss","cybersecurity","malware","penetration","cryptography",
                 "exploit","siem","kerentanan","enkripsi","otentikasi","keamanan","siber","phishing","ransomware");
        AddWords(F_SCI, "arxiv","doi","abstract","hypothesis","experiment","molecule","quantum",
                 "protein","genome","clinical","physics","chemistry","biology","astronomy",
                 "algorithm","neural","genetics","neuroscience","ecology","thermodynamics",
                 "spectroscopy","photosynthesis","chromosome","catalyst","relativity",
                 "fisika","kimia","biologi","penelitian","kedokteran","eksperimen","molekul");
    }

    static void LoadVocab(string path) {
        string[] lines = File.ReadAllLines(path, Encoding.UTF8);
        var c2b = new Dictionary<char, byte>(256);
        for (int b = 0; b < 256; b++) {
            string s = lines[16 + b];
            if (s.Length > 0) c2b[s[0]] = (byte)b;
        }
        using (var ms = new MemoryStream(1024 * 1024)) {
            int n = Math.Min(65536, lines.Length);
            for (int i = 0; i < n; i++) {
                tokOff[i] = (int)ms.Position;
                if (i < 16) {
                    byte[] raw = Encoding.UTF8.GetBytes(lines[i]);
                    ms.Write(raw, 0, raw.Length);
                    tokLen[i] = raw.Length;
                } else {
                    string s = lines[i];
                    for (int j = 0; j < s.Length; j++) {
                        byte bv;
                        if (c2b.TryGetValue(s[j], out bv)) ms.WriteByte(bv);
                    }
                    tokLen[i] = (int)ms.Position - tokOff[i];
                }
            }
            vocabBlob = ms.ToArray();
        }
    }

    static long[,,] docCube = new long[7, 6, 6];
    static long[,,] tokCube = new long[7, 6, 6];
    static long rawTokens, docTokens, eotCount, endCount, totalDocs, maxDocLen;
    static long qRepl, qForeign, qHtml, qWiki, qStrayS, qStub;

    // 160 head + 80 mid tokens = super fast & accurate
    static ushort[] headBuf = new ushort[160];
    static ushort[] midBuf  = new ushort[80];
    static byte[]   decBytes = new byte[12288];
    static char[]   decChars = new char[12288];
    static UTF8Encoding utf8Relaxed = new UTF8Encoding(false, false);

    static void ResetStats() {
        Array.Clear(docCube, 0, docCube.Length);
        Array.Clear(tokCube, 0, tokCube.Length);
        rawTokens = docTokens = eotCount = endCount = totalDocs = maxDocLen = 0;
        qRepl = qForeign = qHtml = qWiki = qStrayS = qStub = 0;
    }

    static int CountSub(string s, string[] arr) {
        int h = 0;
        for (int i = 0; i < arr.Length; i++) {
            if (s.IndexOf(arr[i], StringComparison.Ordinal) >= 0) {
                h++;
                if (h >= 2) return h;
            }
        }
        return h;
    }

    static void ClassifyAndRecord(long dlen, int headCount, int midCount, bool hasTranslate) {
        if (dlen <= 0) return;
        totalDocs++;
        docTokens += dlen;
        if (dlen > maxDocLen) maxDocLen = dlen;
        if (dlen < 64) qStub++;

        int bpos = 0;
        for (int i = 0; i < headCount; i++) {
            int tid = headBuf[i];
            int tl = tokLen[tid];
            if (bpos + tl > decBytes.Length - 4) break;
            Buffer.BlockCopy(vocabBlob, tokOff[tid], decBytes, bpos, tl);
            bpos += tl;
        }
        // Trim any trailing incomplete UTF-8 multi-byte sequence cut at token #160 boundary
        if (headCount == headBuf.Length && bpos > 3) {
            int k = bpos - 1;
            int back = 0;
            while (k >= 0 && back < 3 && (decBytes[k] & 0xC0) == 0x80) { k--; back++; }
            if (k >= 0 && (decBytes[k] & 0x80) != 0) {
                int need = (decBytes[k] & 0xE0) == 0xC0 ? 2 : ((decBytes[k] & 0xF0) == 0xE0 ? 3 : ((decBytes[k] & 0xF8) == 0xF0 ? 4 : 1));
                if (bpos - k < need) bpos = k;
            }
        }
        if (midCount > 0 && bpos < decBytes.Length - 8) {
            decBytes[bpos++] = (byte)' ';
            int mStart = bpos;
            for (int i = 0; i < midCount; i++) {
                int tid = midBuf[i];
                int tl = tokLen[tid];
                if (bpos + tl > decBytes.Length - 2) break;
                Buffer.BlockCopy(vocabBlob, tokOff[tid], decBytes, bpos, tl);
                bpos += tl;
            }
            // Trim leading continuation bytes at mid start and trailing incomplete UTF-8 at mid end
            while (mStart < bpos && (decBytes[mStart] & 0xC0) == 0x80) decBytes[mStart++] = (byte)' ';
            if (midCount == midBuf.Length && bpos > mStart + 3) {
                int k = bpos - 1;
                int back = 0;
                while (k >= mStart && back < 3 && (decBytes[k] & 0xC0) == 0x80) { k--; back++; }
                if (k >= mStart && (decBytes[k] & 0x80) != 0) {
                    int need = (decBytes[k] & 0xE0) == 0xC0 ? 2 : ((decBytes[k] & 0xF0) == 0xE0 ? 3 : ((decBytes[k] & 0xF8) == 0xF0 ? 4 : 1));
                    if (bpos - k < need) bpos = k;
                }
            }
        }
        int clen = utf8Relaxed.GetChars(decBytes, 0, bpos, decChars, 0);

        // Single pass: script counts + lowercase ASCII in-place + structural symbol triggers + code/latex syntax triggers
        int ja = 0, ko = 0, han = 0, ar = 0, oth = 0, lat = 0, extLat = 0;
        bool seenRepl = false, seenLt = false, seenBrace = false, seenBrack = false;
        int codeSym = 0, latexSym = 0;

        for (int i = 0; i < clen; i++) {
            char c = decChars[i];
            if (c >= 'A' && c <= 'Z') { decChars[i] = (char)(c + 32); lat++; continue; }
            if (c >= 'a' && c <= 'z') { lat++; continue; }
            if (c < 128) {
                if (c == '<') seenLt = true;
                else if (c == '{') seenBrace = true;
                else if (c == '[') seenBrack = true;
                else if (c == '}' && i + 1 < clen && decChars[i + 1] == ';') codeSym++;
                else if (c == '=' && i + 1 < clen && decChars[i + 1] == '>') codeSym++;
                else if (c == ':' && i + 1 < clen && decChars[i + 1] == ':') codeSym++;
                else if (c == '#' && i + 1 < clen && (decChars[i + 1] == 'i' || decChars[i + 1] == '!')) codeSym++;
                else if (c == '\\' && i + 1 < clen && (decChars[i + 1] == 'f' || decChars[i + 1] == 'b' || decChars[i + 1] == 's' || decChars[i + 1] == 'i')) latexSym++;
                else if (c == '$' && i + 1 < clen && decChars[i + 1] == '$') latexSym++;
                continue;
            }
            if (c == '\uFFFD') { seenRepl = true; continue; }
            if ((c >= 0x00C0 && c <= 0x024F) || (c >= 0x1E00 && c <= 0x1EFF)) { extLat++; continue; }
            if (c >= 0x3040 && c <= 0x30FF) { ja++; continue; }
            if ((c >= 0xAC00 && c <= 0xD7AF) || (c >= 0x1100 && c <= 0x11FF)) { ko++; continue; }
            if (c >= 0x4E00 && c <= 0x9FFF) { han++; continue; }
            if (c >= 0x0600 && c <= 0x06FF) { ar++; continue; }
            if ((c >= 0x0370 && c <= 0x05FF) || (c >= 0x0900 && c <= 0x109F) || (c >= 0x1200 && c <= 0x137F)) { oth++; continue; }
        }
        if (seenRepl) qRepl++;

        string lower = null;
        if (seenLt || seenBrace || seenBrack) {
            lower = new string(decChars, 0, clen);
            if (seenLt) {
                if (lower.IndexOf("<|im_start|>", StringComparison.Ordinal) >= 0 ||
                    lower.IndexOf("<|begin_of_thought|>", StringComparison.Ordinal) >= 0 ||
                    lower.IndexOf("<|eot_id|>", StringComparison.Ordinal) >= 0 ||
                    lower.IndexOf("<unk>", StringComparison.Ordinal) >= 0) qForeign++;
                if (lower.IndexOf("<div", StringComparison.Ordinal) >= 0 ||
                    lower.IndexOf("<span", StringComparison.Ordinal) >= 0 ||
                    lower.IndexOf("<table", StringComparison.Ordinal) >= 0 ||
                    lower.IndexOf("<script", StringComparison.Ordinal) >= 0) qHtml++;
                if (lower.IndexOf("</s>", StringComparison.Ordinal) >= 0) qStrayS++;
            }
            if (seenBrack && lower.IndexOf("[unk]", StringComparison.Ordinal) >= 0) qForeign++;
            if ((seenBrace && lower.IndexOf("{{infobox", StringComparison.Ordinal) >= 0) ||
                (seenBrack && (lower.IndexOf("[[category:", StringComparison.Ordinal) >= 0 ||
                               lower.IndexOf("[[file:", StringComparison.Ordinal) >= 0))) qWiki++;
        }

        // Single-pass Latin word scanner (only if Latin chars present!)
        int enHits = 0, idHits = 0, euHits = 0;
        int codeHits = codeSym, mathHits = latexSym, cyberHits = 0, sciHits = 0;
        if (lat + extLat >= 6) {
            int ws = -1;
            for (int i = 0; i <= clen; i++) {
                bool isL = (i < clen) && ((decChars[i] >= 'a' && decChars[i] <= 'z') ||
                                          (decChars[i] >= 0x00C0 && decChars[i] <= 0x024F) ||
                                          (decChars[i] >= 0x1E00 && decChars[i] <= 0x1EFF));
                if (isL) {
                    if (ws < 0) ws = i;
                } else if (ws >= 0) {
                    int wlen = i - ws;
                    if (wlen >= 2 && wlen <= 14) {
                        int fl;
                        if (WORD_FLAGS.TryGetValue(new string(decChars, ws, wlen), out fl)) {
                            if ((fl & F_EN) != 0) enHits++;
                            if ((fl & F_ID) != 0) idHits++;
                            if ((fl & F_EU) != 0) euHits++;
                            if ((fl & F_CODE) != 0) codeHits++;
                            if ((fl & F_MATH) != 0) mathHits++;
                            if ((fl & F_CYBER) != 0) cyberHits++;
                            if ((fl & F_SCI) != 0) sciHits++;
                        }
                    }
                    ws = -1;
                }
            }
        }

        // Language classification
        int tot = ja + ko + han + ar + oth + lat + extLat;
        int li;
        if (tot < 10) {
            li = (codeHits >= 2) ? 0 : 6;
        } else if ((ja + han) * 4 >= tot && ja * 12 >= tot) {
            li = 1; // ja
        } else if (ko * 4 >= tot) {
            li = 3; // ko
        } else if (han * 3 >= tot && ja * 20 < tot) {
            li = 4; // zh
        } else if (ar * 3 >= tot) {
            li = 5; // ar
        } else if (oth * 4 >= tot) {
            li = 6; // other
        } else if ((lat + extLat) * 2 >= tot) {
            if (idHits >= 2 && idHits >= enHits && idHits > euHits) li = 2;
            else if (enHits >= 2 && enHits >= euHits) li = 0;
            else if (codeHits >= 2) li = 0;
            else if (euHits >= 2 || extLat * 12 > lat) li = 6;
            else if (idHits > enHits && idHits >= 1) li = 2;
            else if (enHits >= 1) li = 0;
            else li = 6;
        } else {
            li = 6;
        }

        // Non-Latin script domain markers (ONLY run the 3 tiny arrays for the detected non-Latin language!)
        if (!hasTranslate && codeHits < 3 && (li == 1 || li == 3 || li == 4 || li == 5)) {
            if (lower == null) lower = new string(decChars, 0, clen);
            if (li == 1) {
                if (mathHits < 2) mathHits += CountSub(lower, JA_MATH);
                if (cyberHits < 2) cyberHits += CountSub(lower, JA_CYBER);
                if (sciHits < 2) sciHits += CountSub(lower, JA_SCI);
            } else if (li == 3) {
                if (mathHits < 2) mathHits += CountSub(lower, KO_MATH);
                if (cyberHits < 2) cyberHits += CountSub(lower, KO_CYBER);
                if (sciHits < 2) sciHits += CountSub(lower, KO_SCI);
            } else if (li == 4) {
                if (mathHits < 2) mathHits += CountSub(lower, ZH_MATH);
                if (cyberHits < 2) cyberHits += CountSub(lower, ZH_CYBER);
                if (sciHits < 2) sciHits += CountSub(lower, ZH_SCI);
            } else if (li == 5) {
                if (mathHits < 2) mathHits += CountSub(lower, AR_MATH);
                if (cyberHits < 2) cyberHits += CountSub(lower, AR_CYBER);
                if (sciHits < 2) sciHits += CountSub(lower, AR_SCI);
            }
        }

        int dom;
        if (hasTranslate) dom = 0;
        else if (codeHits >= 3) dom = 1;
        else if (mathHits >= 2) dom = 2;
        else if (cyberHits >= 2) dom = 3;
        else if (sciHits >= 2) dom = 4;
        else dom = 5;

        int ti;
        if (dlen <= 4096) ti = 0;
        else if (dlen <= 8192) ti = 1;
        else if (dlen <= 16384) ti = 2;
        else if (dlen <= 32768) ti = 3;
        else if (dlen <= 65536) ti = 4;
        else ti = 5;

        docCube[li, dom, ti]++;
        tokCube[li, dom, ti] += dlen;
    }

    static string EmitJson() {
        var sb = new StringBuilder(8192);
        sb.Append("{\"raw_tokens\":").Append(rawTokens)
          .Append(",\"doc_tokens\":").Append(docTokens)
          .Append(",\"eot_count\":").Append(eotCount)
          .Append(",\"end_count\":").Append(endCount)
          .Append(",\"total_docs\":").Append(totalDocs)
          .Append(",\"max_doc_len\":").Append(maxDocLen)
          .Append(",\"quality\":{\"repl\":").Append(qRepl)
          .Append(",\"foreign\":").Append(qForeign)
          .Append(",\"html\":").Append(qHtml)
          .Append(",\"wiki\":").Append(qWiki)
          .Append(",\"stray_s\":").Append(qStrayS)
          .Append(",\"stub\":").Append(qStub)
          .Append("},\"docs\":[");
        for (int l = 0; l < 7; l++) {
            if (l > 0) sb.Append(',');
            sb.Append('[');
            for (int d = 0; d < 6; d++) {
                if (d > 0) sb.Append(',');
                sb.Append('[');
                for (int t = 0; t < 6; t++) {
                    if (t > 0) sb.Append(',');
                    sb.Append(docCube[l, d, t]);
                }
                sb.Append(']');
            }
            sb.Append(']');
        }
        sb.Append("],\"toks\":[");
        for (int l = 0; l < 7; l++) {
            if (l > 0) sb.Append(',');
            sb.Append('[');
            for (int d = 0; d < 6; d++) {
                if (d > 0) sb.Append(',');
                sb.Append('[');
                for (int t = 0; t < 6; t++) {
                    if (t > 0) sb.Append(',');
                    sb.Append(tokCube[l, d, t]);
                }
                sb.Append(']');
            }
            sb.Append(']');
        }
        sb.Append("]}");
        return sb.ToString();
    }

    static bool ReadExact(Stream s, byte[] buf, int count) {
        int off = 0;
        while (off < count) {
            int got = s.Read(buf, off, count - off);
            if (got <= 0) return false;
            off += got;
        }
        return true;
    }

    static unsafe int Main(string[] args) {
        if (args.Length < 1) {
            Console.Error.WriteLine("Usage: scan_tok_u16.exe <vocab_65k.txt>");
            return 1;
        }
        InitDict();
        LoadVocab(args[0]);
        var stdin = Console.OpenStandardInput(1 << 20);
        var stdout = new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = true };

        byte[] hdr = new byte[4];
        byte[] chunk = new byte[4 << 20];

        long curDocLen = 0;
        int headCount = 0;
        int midCount = 0;
        bool hasTranslate = false;

        while (true) {
            if (!ReadExact(stdin, hdr, 4)) break;
            int clen = BitConverter.ToInt32(hdr, 0);
            if (clen < 0) break;
            if (clen == 0) {
                if (curDocLen > 0) {
                    ClassifyAndRecord(curDocLen, headCount, midCount, hasTranslate);
                }
                stdout.WriteLine(EmitJson());
                ResetStats();
                curDocLen = 0;
                headCount = 0;
                midCount = 0;
                hasTranslate = false;
                continue;
            }
            if (clen > chunk.Length) chunk = new byte[clen];
            if (!ReadExact(stdin, chunk, clen)) break;

            int nToks = clen >> 1;
            rawTokens += nToks;

            fixed (byte* bptr = chunk) {
                ushort* ptr = (ushort*)bptr;
                for (int i = 0; i < nToks; i++) {
                    ushort tid = ptr[i];
                    if (tid == 0) {
                        eotCount++;
                        if (curDocLen > 0) {
                            ClassifyAndRecord(curDocLen, headCount, midCount, hasTranslate);
                            curDocLen = 0;
                            headCount = 0;
                            midCount = 0;
                            hasTranslate = false;
                        }
                    } else if (tid == 4) {
                        endCount++;
                    } else {
                        if (tid == 7) hasTranslate = true;
                        if (headCount < 160) {
                            headBuf[headCount++] = tid;
                        } else if (curDocLen >= 2048 && midCount < 80) {
                            midBuf[midCount++] = tid;
                        }
                        curDocLen++;
                    }
                }
            }
        }
        return 0;
    }
}
