"""Read only pinned caption traces. No model runtime or generation dependency."""
import ast
from collections import Counter
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/recall-budget-stop.json"
PINS = ROOT / "configs/recall-budget-inputs.sha256"
SUMS = ROOT / "docs/stage10/SHA256SUMS"
WORD = re.compile(r"\b\w+\b")
ABBR = re.compile(r"(?:\b(?:mr|mrs|ms|dr|jr|sr|prof|st|mt|vs|no|etc|fig|inc|ave|dept|approx|e\.g|i\.e)|\b[a-z]|\d)\.$", re.I)


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda: stream.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def verify(root, sums):
    entries = [line.split(maxsplit=1) for line in sums.read_text().splitlines()]
    missing = [k for _, k in entries if not (root/k).is_file()]
    check(not missing, f"Missing inputs {missing}")
    for expected, name in entries:
        check(sha(root/name) == expected, name)


def load_lexicon(d, info):
    import inflect
    import nltk
    from tokenizers import Tokenizer
    folder = d / "visualsteering-upstream/Revis/utils"
    src = folder/"chair.py"
    synonyms = folder/"synonyms.txt"
    check(sha(src) == info["evaluator_sha256"] and sha(synonyms) == info["synonyms_sha256"], "CHAIR")
    check(all(version(pkg) == info[pkg] for pkg in ("nltk", "inflect")), "lexical packages")
    punkt = folder/"tokenizers/punkt_tab/english"
    check({x.name: sha(x) for x in punkt.iterdir()} == info["punkt_tab_sha256"], "punkt")
    nltk.data.path[:] = [str(folder)]
    tree = ast.parse(src.read_bytes())
    tree.body = [n for n in tree.body if getattr(n, "name", "") in {"singularize", "CHAIR"}]
    env = dict(nltk=nltk, _chair_inflect_engine=inflect.engine(), DEFAULT_SYNONYMS_FILE=str(synonyms))
    exec(compile(tree, str(src), "exec"), env)
    env["singularize"] = lru_cache(maxsize=50000)(env["singularize"])
    chair = env["CHAIR"]([], "", str(synonyms))
    tok = Tokenizer.from_file(str(d/"models/llava-1.5-7b-hf/tokenizer.json"))
    check(tok.token_to_id("</s>") == 2, "EOS")
    return tok, chair


def inputs(d):
    root = d/"outputs/visualsteering-v2/stage10"
    verify(d, PINS)
    verify(root, SUMS)
    labels = read(root/"labels.json")
    vocab = set(map(int, read(root/"vocabulary.json")))
    blocked = set(read(root/"excluded.json"))
    ids, hashes, groups, parts = set(), set(), {}, Counter()
    traces = []
    for b in range(1, 6):
        folder = root/str(b)
        path = folder/"results.jsonl"
        manifest = lines(folder/"manifest.jsonl")
        rows = lines(path)
        check(read(folder/"coverage.json") == {"rows": 300, "sha256": sha(path)}, path)
        check(len(rows) == len(manifest) == 300, folder)
        inv = read(folder/"images.json")
        for r, m in zip(rows, manifest):
            i, digest = r["image_id"], r["image_sha256"]
            check(all(r[k] == v for k, v in m.items()) and r["status"] == "ok", i)
            item = inv[m["image"]]
            check(i == item["image_id"] and digest == item["sha256"] and r["block"] == b, i)
            check(i not in ids and digest not in hashes and digest not in blocked, i)
            label = labels[str(i)]
            check(label["instances"] and set(label["instances"]) <= set(label["union"]), i)
            ids.add(i)
            hashes.add(digest)
            groups.setdefault(r["component"], []).append(m)
            parts[r["split"]] += 1
            cap = r["caption"]
            # Only check the event index. Never copy event features into the predictor.
            check(len(cap["ids"]) == len(cap["topk"]) <= 128 and 2 not in cap["ids"][:-1], i)
            check(all(len(set(k)) == len(k) == 10 and 2 not in k for k in cap["topk"]), i)
            check(all(e["token"] in vocab and e["token"] in cap["topk"][e["position"]]
                      for e in cap["events"]), i)
            traces.append((m, {k: cap[k] for k in ("ids", "answer", "topk")}, label))
    check(parts == dict(fit=1000, calibration=250, validation=250), parts)
    for comp, pair in groups.items():
        check(len(pair) == 2, comp)
        a, b = pair
        check(a["split"] == b["split"] and a["block"] == b["block"] and
              a["image_id"] == b["partner"] and b["image_id"] == a["partner"] and
              comp == min(a["image_id"], b["image_id"]), comp)
    tok, chair = load_lexicon(d, read(root/"pool.json")["scorer"])
    return traces, vocab, tok, chair


def boundary(text):
    # Conservative online convention: a digit followed by '.' might start a decimal.
    return bool(text and text[-1] in ".?!" and not ABBR.search(text))


def trajectory(ids, top, vocab, window):
    seq = top[-window:]
    ranks = [{t: j for j, t in enumerate(k)} for k in seq]
    adjacent = list(zip(ranks, ranks[1:]))
    shared = [a.keys() & b.keys() for a, b in adjacent]
    overlap = sum(map(len, shared)) / max(1, len(adjacent)*len(seq[0]))
    changes = [abs(a[t]-b[t]) for (a, b), common in zip(adjacent, shared) for t in common]
    counts = Counter(t for k in seq for t in k)
    seen = set(ids)
    repeated = sum(n >= 2 and t not in seen for t, n in counts.items()) / len(counts)
    prior = {t for k in top[:-window] for t in k}
    fresh = len((set(counts) & vocab) - prior)
    return [overlap, repeated, sum(changes)/max(1, len(changes)), fresh]


def opportunities(ids, top, decode, lex, vocab, cfg):
    """At t both the text and top lists are limited to tokens through t."""
    previous = ns = last_new = 0
    known = set()
    for t, token in enumerate(ids, 1):
        if token == 2:
            break
        text = decode(ids[:t])
        if not boundary(text):
            continue
        words = list(WORD.finditer(text.casefold()))
        n = len(words)
        if n == previous:  # repeated punctuation
            continue
        ns += 1
        labels = lex(text)
        new = set(labels) - known
        if new:
            # Locate the last first appearance inside the current sentence.
            for j in range(n-1, previous-1, -1):
                if not new.issubset(lex(text[:words[j].start()])):
                    last_new = j+1
                    break
        known.update(labels)
        if n >= cfg["min_words"]:
            strings = [w.group() for w in words]
            reps = 1 - len(set(zip(strings, strings[1:]))) / max(1, n-1)
            x = [n, ns, n-previous, reps, len(known), len(new), n-last_new]
            if top is not None:
                x += trajectory(ids[:t], top[:t], vocab, cfg["window"])
            yield t, x, text, labels
        previous = n


def count(text, mentions, label, t):
    instances = set(label["instances"])
    supported = set(label["union"])
    return dict(t=t, H=sum(k not in supported for k in mentions), N=len(mentions),
                T=len(set(mentions) & instances), D=len(instances),
                words=len(WORD.findall(text.casefold())), empty=int(not text))


def cache_row(m, cap, label, tok, chair, vocab, cfg):
    ids = cap["ids"]
    def decode(prefix):
        return tok.decode(prefix, skip_special_tokens=True).strip()

    def lex(text):
        return chair.caption_to_words(text)[1]

    full = decode(ids)
    check(full == cap["answer"], f"Decode mismatch {m['id']}")
    length = len(ids) - int(ids[-1] == 2)
    complete = lex(full)
    base = count(full, complete, label, length)
    options = []
    for t, x, text, labels in opportunities(ids, cap["topk"], decode, lex, vocab, cfg):
        check(t <= length and full.startswith(text) and decode(ids[:t]) == text, m["id"])
        check(set(labels).intersection(label["instances"]).issubset(complete), "Nonmonotone instance set")
        options.append(dict(x=x, **count(text, labels, label, t)))
    return dict(component=m["component"], base=base, ends=options)
