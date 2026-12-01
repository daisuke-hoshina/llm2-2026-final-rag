# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: L4
#     runtime_attributes:
#       runtime_version: '2026.07'
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: accelerator,colab
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 配布チャンクから「問い・答え・正解のチャンク」を作る（手元評価用 + 学習用の控え）
#
# 本番の点は 0.5 点刻み（answer と chunk を半分ずつ採点している可能性）なのに、手元評価の JEMHopQA には
# 正解のチャンクが無く、問いの構成も本番と違う（手元と本番の向きが 11 回中 5 回逆）。本番と同じ形
# （問い・答え・正解のチャンク 1 つ）の問いを、配布チャンクから Qwen3.5-0.8B で作る。
#
# 1. 配布チャンクを乱数で選ぶ（1 記事 1 チャンク、本文 `MIN_CHARS` 字以上）
# 2. Qwen3.5-0.8B（元の重み）に、そのチャンクだけで答えられる問いと、チャンクから書き写した答えを JSON で書かせる
# 3. 機械的にふるう: 答えがチャンクにそのままある / 問いに答えが入っていない / 問いに記事の主題がある / 長さ /
#    答えがいくつもある聞き方（「どのような」「主な」など）でない など
# 4. 往復の確かめ: 同じ Qwen3.5-0.8B に正解のチャンクと問いだけを渡して答えさせ、書かせた答えと合う問いだけ残す
# 5. 記事名のハッシュで dev（手元評価）と train（学習用の控え。dev と記事が重ならない）に分けて Drive に保存する
#
# `SYN_KIND = "bridge"`（2 段の問い）では、1 の前に「記事 X のチャンク A → A に名前が出てくる記事 Y の先頭チャンク B」を選び、
# B で 2〜4 を行ったあと、問いの中の Y を A から分かる X との関係で言い換える（`[syn4.3 bridge]`）。
#
# ## 使い方
#
# 1. ランタイムのタイプ: **T4・L4・A100 のどれでもよい**、ランタイムのバージョン **2026.07**
# 2. **Ctrl+F9**。初回はインストール後に自動で再起動する → **もう一度 Ctrl+F9**
# 3. 最後のセルに `SYN_DATA DONE` が出たら終わり。チャンク選び・生成・ふるい・往復の確かめ・言い換え・保存のセルの出力を貼る
#
# ## ルール上の注意
#
# - 合成データは「配布チャンクからの機械的作成、または Qwen3.5-0.8B で生成したもの」に限られる（ルール）。ここはその両方だけを使う
# - コンペの質問ファイルは読み込まない（提出用ノートの `[step2.1]` は実行しない。チャンクの取り出しはこのノートで行う）
# - データの処理はすべてこの Colab 上で行う（ルール 6.2）。実行するのは本人

# %%
# [syn0.1 setup]
import glob
import hashlib
import importlib.metadata as md
import json
import os
import random
import re
import time
import unicodedata
from collections import Counter

from google.colab import drive
from IPython.utils.capture import capture_output

os.environ.update(
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TRANSFORMERS_VERBOSITY="error",
)

drive.mount("/content/drive", force_remount=False)

BASELINE_NOTEBOOK = (
    "/content/drive/MyDrive/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb"
)


def find_baseline(path):
    if os.path.isfile(path):
        return path
    name = os.path.basename(path)
    hits = [
        h
        for depth in range(4)
        for h in glob.glob("/content/drive/MyDrive/" + "*/" * depth + glob.escape(name))
    ]
    if len(hits) != 1:
        raise FileNotFoundError(f"提出用ノート {name} が {len(hits)} 件見つかった: {hits}")
    return hits[0]


def load_steps(path):
    # セル1行目の "# [stepX.Y name]" をキーに、コードセルのソースを返す
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    steps = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        first = src.lstrip().split("\n", 1)[0]
        if first.startswith("# [step"):
            steps[first[3:].split("]", 1)[0].split()[0]] = src
    return steps


def apply_overrides(src, overrides):
    # "NAME = ..." の1行代入を置き換える。該当行がちょうど1つでなければ止める
    for name, value in overrides.items():
        pattern = re.compile(rf"^{re.escape(name)} = .*$", re.M)
        hits = pattern.findall(src)
        if len(hits) != 1:
            raise ValueError(f"{name} の代入行が {len(hits)} 個ある（1個のみ対応）")
        src = pattern.sub(lambda _m, n=name, v=value: f"{n} = {v!r}", src)
    return src


LOG_PATH = "/content/syn_data_steps.log"


def run_step(tag, src=None, quiet=False):
    # 提出用ノートのセルを、このノートの名前空間で実行する。出力はログに回す
    t0 = time.time()
    with capture_output(display=True) as cap:
        res = get_ipython().run_cell(src if src is not None else STEPS[tag])
    log = cap.stdout + cap.stderr
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{tag}] {time.strftime('%H:%M:%S')}\n{log}")
    if not res.success:
        print("\n".join(log.splitlines()[-40:]))
        err = res.error_in_exec or res.error_before_exec
        raise RuntimeError(f"[{tag}] の実行で失敗した: {err!r}（全出力は {LOG_PATH}）")
    if not quiet:
        print(f"  [{tag}] {time.time() - t0:.0f} s")


def cached_wheel_step(src):
    # sft_data と同じ: vLLM の wheel を Drive の控えから入れる（無ければ GitHub API から取って SHA-256 を照らして控える）
    import urllib.parse
    import urllib.request

    m = re.search(r'VLLM_WHEEL = "([^"]+)"', src)
    if not m:
        return src
    url = m.group(1)
    owner_repo, tag, name = re.match(
        r"https://github.com/([^/]+/[^/]+)/releases/download/([^/]+)/(.+)$", url
    ).groups()
    name = urllib.parse.unquote(name)
    cache_dir = "/content/drive/MyDrive/LLM講座最終コンペ_work/wheels"
    path = os.path.join(cache_dir, name)
    if os.path.isfile(path):
        return src.replace(m.group(0), f'VLLM_WHEEL = "{path}"')

    def get(u, headers=None):
        return urllib.request.urlopen(urllib.request.Request(u, headers=headers or {}), timeout=120)

    os.makedirs(cache_dir, exist_ok=True)
    for attempt in range(1, 21):
        try:
            with get(f"https://api.github.com/repos/{owner_repo}/releases/tags/{tag}") as r:
                asset = next(a for a in json.load(r)["assets"] if a["name"] == name)
            want = (asset.get("digest") or "").removeprefix("sha256:")
            if not want:
                raise OSError("API の応答に SHA-256 が無い")
            h, n = hashlib.sha256(), 0
            with (
                get(asset["url"], {"Accept": "application/octet-stream"}) as r,
                open(path + ".tmp", "wb") as f,
            ):
                while chunk := r.read(1 << 22):
                    h.update(chunk)
                    f.write(chunk)
                    n += len(chunk)
            if n != asset["size"] or h.hexdigest() != want:
                raise OSError(f"中身が一致しない（{n} / {asset['size']} バイト）")
            os.replace(path + ".tmp", path)
            print(f"vLLM の wheel を Drive に保存した（{n / 1e6:.0f} MB、SHA-256 一致）: {path}")
            return src.replace(m.group(0), f'VLLM_WHEEL = "{path}"')
        except Exception as e:  # noqa: BLE001
            print(
                f"vLLM の wheel の取得に失敗（{attempt} 回目）: {e}。30 秒後にやり直す", flush=True
            )
            time.sleep(30)
    raise RuntimeError("vLLM の wheel を GitHub から取れない。時間を置いてやり直すこと")


def installed(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


BASELINE_NOTEBOOK = find_baseline(BASELINE_NOTEBOOK)
STEPS = load_steps(BASELINE_NOTEBOOK)
print("提出用ノート:", BASELINE_NOTEBOOK)

import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU が無い。ランタイムのタイプで T4・L4・A100 のどれかを選ぶこと")
if not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError(
        f"torch が CUDA {torch.version.cuda} 向けになっている。ランタイムのバージョンを 2026.07 にすること"
    )
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

if (installed("vllm") or "").startswith("0.26.0") and installed("sudachidict-core"):
    print("インストール済み。続行する")
else:
    run_step("step0.1", cached_wheel_step(STEPS["step0.1"]))  # 提出用ノートと同じ版を入れる
    print("インストール完了。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

# %% [markdown]
# ## 設定

# %%
# [syn1.1 config]
# 保存先 WORK_DIR/syn/<SYN_ID>/。作り直すときは変える
# s1: 答えがいくつもある問い・問いと答えの取り違えが多く、物差しに使えなかった → s2: 頼み方・ふるいを直し、往復の確かめを足す
# b1: 2 段の問い（2026-11-11 合意）。s2 は 1 段の問いだけで、2 段の問いに効く検索の変更（run020 の HOP2Q tail、本番 +11）が見えなかった
SYN_ID = "b1"
# 問いの種類。"single" = 1 つのチャンクで答える問い（s1・s2）/ "bridge" = 2 段の問い（b1）:
# 記事 X のチャンク A に名前が出てくる記事 Y の先頭チャンク B で、single と同じ作り方・ふるい・往復の確かめで Y についての問いを作り、
# 問いの中の Y を、A から分かる X との関係で言い換える（Y の名前は出さない）。答えは B にあり A には無い = X → Y の 2 段で探す問い
SYN_KIND = "bridge"
SEED = 20261111  # s1・s2 は 20261110（作り直すときは meta.json の seed に合わせる）
# 問いを作らせるチャンクの数（single: 1 記事 1 チャンク / bridge: Y の先頭チャンク B の数 = A の数）。
# s1 は 4,000 → 797（2 割）で dev が 400 問に届かなかった。s2 は 12,000 → 1,240。bridge は言い換えのふるいでさらに減るので多くする
N_SAMPLE = 40000
MIN_CHARS = 200  # 本文がこれより短いチャンク（見出しだけ・表の断片など）は選ばない
# dev（手元評価）に残す問いの数。本番は 301 問。残りの dev 側の問いは捨てず dev_rest に置く
DEV_SIZE = 400
# 問いを書かせるモデル。ルールで合成に使えるのは Qwen3.5-0.8B（と自分の派生）だけ。元の重みを使う
GEN_MODEL = {
    "model": "Qwen/Qwen3.5-0.8B",
    "revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "max_model_len": 4096,
    "max_new_tokens": 256,
    "gpu_memory_utilization": 0.85,
}
# モデルカードの non-thinking の推奨値（temperature 0.7 / top_p 0.8 / top_k 20）。seed を固定するので再実行しても同じ
GEN_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
# ふるいの条件（機械的）
MIN_Q_CHARS = 8
MAX_Q_CHARS = 100
MAX_A_CHARS = 30
# 答えがいくつもある聞き方（機械的に落とす）。s1 の例:「どのような作品で知られているか」「主要な登場人物は」
OPEN_PHRASES = (
    "どのような",
    "どのように",
    "どういう",
    "どんな",
    "主な",
    "主要な",
    "代表的な",
    "代表作",
    "の一つ",
    "のひとつ",
    "何をした",
    "なぜ",
    "理由",
)
# 往復の確かめで答えさせるときの最大トークン数（温度 0）
RT_MAX_NEW_TOKENS = 64
# bridge の条件（機械的）。Y = A の本文に出てくる記事名（提出用ノートの hop2_titles と同じ最長一致で拾う）
BRIDGE_MIN_TITLE_CHARS = 3  # これより短い記事名（「日本」「東京」のような語）は Y にしない
BRIDGE_MAX_TITLE_CHARS = 40  # 提出用ノートの HOP2_MAX_TITLE_CHARS と同じ
# 調べた A のうち、これより多くに名前が出てくる記事（「アメリカ合衆国」「テレビドラマ」のような一般的なもの）は Y にしない
BRIDGE_MAX_TITLE_FREQ = 10
BRIDGE_MAX_Q_CHARS = 120  # 言い換えた問いは長くなるので、1 段の問いの MAX_Q_CHARS より緩める
# 年・日付・数だけの記事名（「1990年」「3月1日」）は Y にしない
NUMERIC_TITLE = re.compile(r"^[0-9０-９]+(年|月|日|世紀|年代|月[0-9０-９]+日)?$")

# %% [markdown]
# ## チャンクを選ぶ
#
# 提出用ノートの `[step1.1]`（設定）と `[step1.3]`（配布データの取得）だけを実行する。検索のインデックスは取らない
# （`SELECTED_INDEXES = []`）。質問を読み込む `[step2.1]` は実行せず、チャンクは `chunk_offsets.npy` から直接取り出す。

# %%
# [syn2.1 chunks]
import numpy as np

run_step("step1.1", apply_overrides(STEPS["step1.1"], {"RUN_ID": f"syn/{SYN_ID}/_run"}))
run_step("step1.2")
run_step("step1.3", apply_overrides(STEPS["step1.3"], {"SELECTED_INDEXES": []}))
OUT_DIR = os.path.join(WORK_DIR, "syn", SYN_ID)
os.makedirs(OUT_DIR, exist_ok=True)
print("保存先:", OUT_DIR)

CHUNK_FILES = sorted(
    f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl")
)
CHUNK_OFFSETS = np.load(os.path.join(INDEX_ROOT, "chunk_offsets.npy"))
N_CHUNKS = len(CHUNK_OFFSETS)
_handles = {}


def read_chunk(cid):
    # 提出用ノートの get_chunks と同じ取り出し方（1 件ずつ）
    file_no, offset, length = CHUNK_OFFSETS[int(cid)]
    name = CHUNK_FILES[int(file_no)]
    if name not in _handles:
        _handles[name] = open(os.path.join(CHUNKS_DIR, name), "rb")
    fh = _handles[name]
    fh.seek(int(offset))
    return json.loads(fh.read(int(length)))


if SYN_KIND not in ("single", "bridge"):
    raise ValueError(f"SYN_KIND が不明: {SYN_KIND!r}")
_rng = random.Random(SEED)
_order = _rng.sample(range(N_CHUNKS), min(N_CHUNKS, N_SAMPLE * 4))


def sample_chunks(order, limit):
    # 乱数の順に、本文が MIN_CHARS 字以上のチャンクを 1 記事 1 つずつ選ぶ
    picked, seen, short = [], set(), 0
    for cid in order:
        c = read_chunk(cid)
        if int(c["chunk_id"]) != int(cid):
            raise RuntimeError(
                f"chunk_offsets.npy の {cid} 番目のチャンクの chunk_id が {c['chunk_id']}（取り出し方が提出用ノートと違う）"
            )
        if len(c["text"]) < MIN_CHARS:
            short += 1
            continue
        if c["title"] in seen:
            continue
        seen.add(c["title"])
        # 記事の先頭のチャンクか（1 つ前の chunk_id が別の記事なら先頭）。本番の正解チャンクの位置の偏りは分からないので、記録だけする
        lead = cid == 0 or read_chunk(cid - 1)["title"] != c["title"]
        picked.append(
            {"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"], "is_lead": lead}
        )
        if len(picked) >= limit:
            break
    return picked, short


def build_title_lead():
    # 記事名 → その記事の先頭チャンク（同じ記事名で chunk_id が最小のもの）。提出用ノートの build_title_lead と同じ
    lead = {}
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                if c["title"] not in lead or c["chunk_id"] < lead[c["title"]]:
                    lead[c["title"]] = c["chunk_id"]
    return lead


def strip_paren(title):
    return re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", title).strip() or title


def linked_titles(text, own_title):
    # 本文から記事名を最長一致で拾う（提出用ノートの hop2_titles と同じ拾い方）。自分の記事・自分と名前が重なる記事は除く
    own = strip_paren(own_title)
    found, i = [], 0
    while i < len(text):
        for n in _LENS_BY_CHAR.get(text[i], ()):
            s = text[i : i + n]
            if len(s) == n and s in _BRIDGE_TITLES:
                break
        else:
            i += 1
            continue
        i += n
        if s == own_title or strip_paren(s) in own or own in s or s in found:
            continue
        found.append(s)
    return found


if SYN_KIND == "single":
    SAMPLED, _short = sample_chunks(_order, N_SAMPLE)
    print(f"チャンク {N_CHUNKS} 件から {len(SAMPLED)} 件を選んだ（短くて除いた {_short} 件）。")
else:
    t0 = time.time()
    TITLE_LEAD = build_title_lead()
    # Y にしてよい記事名（長さ・数だけの名前でない）と、先頭の文字ごとの長さ（最長一致を長い順に試す）
    _BRIDGE_TITLES = {
        t
        for t in TITLE_LEAD
        if BRIDGE_MIN_TITLE_CHARS <= len(t) <= BRIDGE_MAX_TITLE_CHARS and not NUMERIC_TITLE.match(t)
    }
    _LENS_BY_CHAR = {}
    for _t in _BRIDGE_TITLES:
        _LENS_BY_CHAR.setdefault(_t[0], set()).add(len(_t))
    _LENS_BY_CHAR = {k: sorted(v, reverse=True) for k, v in _LENS_BY_CHAR.items()}
    print(f"記事名 {len(TITLE_LEAD)} 件の先頭チャンクの表を作った（{time.time() - t0:.0f} s）")
    # 1 回目: A の候補（1 記事 1 チャンク）と、本文に出てくる記事名を集め、記事名ごとに何件の A に出るかを数える
    _pool, _short = sample_chunks(_order, N_SAMPLE * 2)
    _links = [linked_titles(a["text"], a["title"]) for a in _pool]
    _freq = Counter(t for ts in _links for t in ts)
    # 2 回目: 一般的な記事名（BRIDGE_MAX_TITLE_FREQ より多くの A に出る）を除き、A ごとに Y を 1 つ選ぶ（Y は重ねない）。
    # B = Y の先頭チャンク（本文が MIN_CHARS 字以上）
    SAMPLED, _used_y, _why = [], set(), Counter()
    _rng_y = random.Random(SEED + 2)
    for _a, _ts in zip(_pool, _links, strict=True):
        _cands = [t for t in _ts if _freq[t] <= BRIDGE_MAX_TITLE_FREQ and t not in _used_y]
        if not _ts:
            _why["A に記事名が出てこない"] += 1
            continue
        if not _cands:
            _why["一般的な記事名か使用済みだけ"] += 1
            continue
        _rng_y.shuffle(_cands)
        _b = None
        for _y in _cands:
            _c = read_chunk(TITLE_LEAD[_y])
            if _c["title"] == _y and len(_c["text"]) >= MIN_CHARS:
                _b = _c
                break
        if _b is None:
            _why["Y の先頭チャンクが短い"] += 1
            continue
        _used_y.add(_b["title"])
        _why["選んだ"] += 1
        SAMPLED.append(
            {
                "chunk_id": _b["chunk_id"],
                "title": _b["title"],
                "text": _b["text"],
                "is_lead": True,
                "bridge": {"chunk_id": _a["chunk_id"], "title": _a["title"], "text": _a["text"]},
            }
        )
        if len(SAMPLED) >= N_SAMPLE:
            break
    print(
        f"A の候補 {len(_pool)} 件（短くて除いた {_short} 件）: "
        + " / ".join(f"{k} {v}" for k, v in _why.most_common())
        + f"（{time.time() - t0:.0f} s）"
    )
    print(
        f"{BRIDGE_MAX_TITLE_FREQ} 件より多くの A に出てきて除いた記事名の例:",
        [t for t, n in _freq.most_common(15) if n > BRIDGE_MAX_TITLE_FREQ],
    )
    for _s in SAMPLED[:5]:
        print(
            f"- A {_s['bridge']['title']}（chunk {_s['bridge']['chunk_id']}）→ Y {_s['title']}（chunk {_s['chunk_id']}）"
        )
print(
    f"問いを作らせるチャンク {len(SAMPLED)} 件。記事の先頭のチャンク {sum(c['is_lead'] for c in SAMPLED)} 件。本文の長さ 中央値 "
    f"{sorted(len(c['text']) for c in SAMPLED)[len(SAMPLED) // 2]} 字"
)

# %% [markdown]
# ## 問いと答えを書かせる

# %%
# [syn3.1 generate]
QA_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["question", "answer"],
    "additionalProperties": False,
}


def qa_prompt(title, text):
    return (
        f"次の資料は Wikipedia の記事「{title}」の一部です。この資料だけを読めば答えが 1 つに決まるクイズの質問を 1 つ作ってください。\n"
        "条件:\n"
        "- 答えは、資料の中の短い語句（人名・地名・作品名・組織名・数・年月日など）を、資料の表記のまま書き写したもの\n"
        "- 「いつ」「誰」「どこ」「何という名前」「いくつ」のように、答えが 1 つに決まる聞き方にする。"
        "「どのような」「主な」「代表的な」のように答えがいくつもある聞き方はしない\n"
        f"- 質問には記事の主題（「{title}」）を入れ、資料を見ていない人にも何について聞いているかが分かるようにする\n"
        "- 質問の中に答えを書かない\n"
        "- 質問は「？」で終わる疑問文にする\n"
        'JSONだけを返してください。形式: {"question":"質問","answer":"答え"}\n\n'
        f"資料:\n{title}\n{text}"
    )


def parse_qa(text):
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    q, a = d.get("question"), d.get("answer")
    if not isinstance(q, str) or not isinstance(a, str):
        return None
    return q.strip(), a.strip()


import contextlib
import importlib

try:  # 提出用ノートの [step7.2] と同じ Colab 向けの回避策
    _m = importlib.import_module("vllm.utils.system_utils")
    if hasattr(_m, "suppress_stdout"):
        _m.suppress_stdout = contextlib.nullcontext
except ImportError:
    pass
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

t0 = time.time()
llm = LLM(
    model=GEN_MODEL["model"],
    revision=GEN_MODEL["revision"],
    dtype="float16",
    max_model_len=GEN_MODEL["max_model_len"],
    gpu_memory_utilization=GEN_MODEL["gpu_memory_utilization"],
    enforce_eager=True,  # 提出用ノートと同じ。Qwen3.5 は T4 で CUDA グラフを使うと初期化に失敗する
    seed=SEED,
    limit_mm_per_prompt={"image": 0, "video": 0},
)
params = SamplingParams(
    max_tokens=GEN_MODEL["max_new_tokens"],
    seed=SEED,
    structured_outputs=StructuredOutputsParams(json=QA_SCHEMA),
    **GEN_SAMPLING,
)
_convs = [[{"role": "user", "content": qa_prompt(c["title"], c["text"])}] for c in SAMPLED]
_outs = llm.chat(_convs, params, use_tqdm=True, chat_template_kwargs={"enable_thinking": False})
RAW = [dict(c, raw=o.outputs[0].text) for c, o in zip(SAMPLED, _outs, strict=True)]
print(f"{len(RAW)} 件を生成した（{time.time() - t0:.0f} s）")

# %% [markdown]
# ## 機械的にふるう

# %%
# [syn4.1 filter]
# 手元評価（eval_jemhopqa）の norm と同じ正規化: NFKC・小文字・空白と記号を除く
_PUNCT = re.compile(r"[\s「」『』（）()\[\]【】、。，．,.・:：;；!！?？\"'“”‘’〜~ー-]")


def norm(s):
    return _PUNCT.sub("", unicodedata.normalize("NFKC", s or "").lower())


def core_title(title):
    # 末尾の曖昧さ回避の括弧（「東京 (曲)」「山田太郎（政治家）」）を除いた主題
    return re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", title).strip() or title


def is_question(q):
    # 「？」で終わるか、「〜ですか。」「〜か」で終わる疑問文（s1 は「？」だけを認め、「〜どれですか。」も落としていた）
    return q.endswith(("？", "?")) or q.rstrip("。．.").endswith("か")


def reject_reason(rec):
    # ふるいに掛からなければ None、掛かれば理由（最初に当たったもの）を返す
    qa = parse_qa(rec["raw"])
    if qa is None:
        return "JSON が読めない"
    q, a = qa
    if not a:
        return "答えが空"
    if len(a) > MAX_A_CHARS:
        return "答えが長い"
    if not MIN_Q_CHARS <= len(q) <= MAX_Q_CHARS:
        return "問いの長さ"
    if not is_question(q):
        return "問いが疑問文でない"
    if any(p in q for p in OPEN_PHRASES):
        return "答えがいくつもある聞き方"
    na, nq = norm(a), norm(q)
    if not na:
        return "答えが記号だけ"
    if na not in norm(rec["text"]):
        return "答えがチャンクに無い"
    if na in nq:
        return "問いに答えが入っている"
    nt = norm(core_title(rec["title"]))
    if nt not in nq:
        return "問いに記事の主題が無い"
    if na == nt:
        return "答えが記事の主題そのもの"
    return None


_reasons, CANDIDATES, _seen_q, _rejected = Counter(), [], set(), {}
for _r in RAW:
    _why = reject_reason(_r)
    if _why is None and norm(parse_qa(_r["raw"])[0]) in _seen_q:
        _why = "同じ問いがある"
    _reasons[_why or "通った"] += 1
    if _why is None:
        _q, _a = parse_qa(_r["raw"])
        _seen_q.add(norm(_q))
        CANDIDATES.append(
            {
                "q_id": f"syn_{SYN_ID}_{_r['chunk_id']}",
                "question": _q,
                "answer": _a,
                "gold_chunk_id": _r["chunk_id"],
                "title": _r["title"],
                "is_lead": _r["is_lead"],
                "text": _r["text"],  # 往復の確かめで使う。保存しない
                **(
                    {"bridge": _r["bridge"]} if "bridge" in _r else {}
                ),  # bridge: A（言い換えで使う）
            }
        )
    elif len(_rejected.setdefault(_why, [])) < 2:
        _rejected[_why].append(_r)
print("ふるいの結果（最初に当たった理由ごと）:")
for _k, _v in _reasons.most_common():
    print(f"  {_k}: {_v}")
print(f"機械的なふるいを通った問い: {len(CANDIDATES)} / {len(RAW)}")
print("\n除いた例（多い理由から 3 つ、各 2 件。生成のまま）:")
for _k, _ in [kv for kv in _reasons.most_common() if kv[0] != "通った"][:3]:
    for _r in _rejected.get(_k, []):
        print(f"- [{_k}] {_r['title']}: {_r['raw'][:150]}")

# %% [markdown]
# ## 往復の確かめ
#
# 同じ Qwen3.5-0.8B に、正解のチャンクと問いだけを渡して答えさせる（温度 0）。書かせた答えと合う問いだけを残す
# （合成の問いの定番の確かめ方。Alberti et al. 2019 の roundtrip consistency）。問いと答えの取り違えや、答えがいくつもある問いを落とす。
# 0.8B が資料を読めば解ける問いに偏るので、読み取りの難しさより「資料を探して正しく選べるか」を測る物差しになる。

# %%
# [syn4.2 roundtrip]
RT_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def rt_prompt(title, text, question):
    return (
        f"次の資料は Wikipedia の記事「{title}」の一部です。資料だけを根拠に、質問の答えを資料の表記のまま短く書き写してください。\n"
        'JSONだけを返してください。形式: {"answer":"答え"}\n\n'
        f"資料:\n{title}\n{text}\n\n質問: {question}"
    )


def parse_rt(text):
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    a = d.get("answer") if isinstance(d, dict) else None
    return a.strip() if isinstance(a, str) else None


def rt_match(answer, rt_answer):
    # 正規化して一致するか、片方がもう片方を含んで違いが 2 字以内（「1254年」と「1254」は合う。
    # 「草彅剛」と「草彅剛・高島彩」、「1254年」と「1237年 - 1254年」は合わない）
    na, nr = norm(answer), norm(rt_answer or "")
    if not na or not nr:
        return False
    short, long_ = sorted((na, nr), key=len)
    return short in long_ and len(long_) - len(short) <= 2


t0 = time.time()
_rt_params = SamplingParams(
    max_tokens=RT_MAX_NEW_TOKENS,
    temperature=0.0,
    seed=SEED,
    structured_outputs=StructuredOutputsParams(json=RT_SCHEMA),
)
_convs = [
    [{"role": "user", "content": rt_prompt(r["title"], r["text"], r["question"])}]
    for r in CANDIDATES
]
_outs = llm.chat(_convs, _rt_params, use_tqdm=True, chat_template_kwargs={"enable_thinking": False})
KEPT, _rt_bad = [], []
for _r, _o in zip(CANDIDATES, _outs, strict=True):
    _rt = parse_rt(_o.outputs[0].text)
    if rt_match(_r["answer"], _rt):
        KEPT.append({k: v for k, v in _r.items() if k != "text"})
    elif len(_rt_bad) < 8:
        _rt_bad.append((_r, _rt))
_reasons["往復で答えが合わない"] = len(CANDIDATES) - len(KEPT)
print(f"往復の確かめ（{time.time() - t0:.0f} s）: {len(CANDIDATES)} 問 → 残った {len(KEPT)} 問")
print("\n往復で落とした例（問い → 書かせた答え / 読ませて出た答え）:")
for _r, _rt in _rt_bad:
    print(f"- {_r['question']} → {_r['answer']} / {_rt}（{_r['title']}）")


def article_chunk_ids(cid, title, limit=300):
    # 同じ記事のチャンク（chunk_id が前後に続き、記事名が同じもの）。記事の先頭の判定と同じく、記事のチャンクは連番と見る
    ids = [int(cid)]
    for step in (-1, 1):
        j = int(cid) + step
        while 0 <= j < N_CHUNKS and abs(j - int(cid)) <= limit and read_chunk(j)["title"] == title:
            ids.append(j)
            j += step
    return sorted(ids)


# 答えの文字列を含む、同じ記事のチャンク。正解のチャンク以外にもあれば、本番の chunk の採点が「正解のチャンク 1 つ」か
# 「答えを含むチャンクならどれでも」かで点が変わる。手元評価は両方を数える
for _r in KEPT:
    _ids = article_chunk_ids(_r["gold_chunk_id"], _r["title"])
    _na = norm(_r["answer"])
    _r["n_article_chunks"] = len(_ids)
    _r["answer_chunk_ids"] = [j for j in _ids if _na in norm(read_chunk(j)["text"])]
    if int(_r["gold_chunk_id"]) not in _r["answer_chunk_ids"]:
        raise RuntimeError(f"{_r['q_id']}: 正解のチャンクに答えが無い（ふるいと食い違う）")
_multi = sum(len(r["answer_chunk_ids"]) > 1 for r in KEPT)
print(
    f"\n同じ記事の別のチャンクにも答えの文字列がある問い: {_multi} / {len(KEPT)}"
    f"（記事のチャンク数 中央値 {sorted(r['n_article_chunks'] for r in KEPT)[len(KEPT) // 2] if KEPT else None}）"
)

# %% [markdown]
# ## 2 段の問いに言い換える（`SYN_KIND = "bridge"` のときだけ）
#
# ここまでで残った Y についての問い（答えは B にある）の「Y」を、A から分かる X との関係で言い換えさせる
# （例: 「夏目漱石の出生地は？」→「『吾輩は猫である』の作者の出生地は？」）。機械的にふるう: Y の名前が残っていない /
# X の名前がある / 答えが問いにも A にも無い（A だけで答えられない）など。最後に、A と B の両方を渡して同じ答えが出る問いだけ残す。
# B だけを渡しても答えられるか（Y を名指ししなくても B から決まるか）は記録だけする。

# %%
# [syn4.3 bridge]
COMPOSE_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
    "additionalProperties": False,
}


def compose_prompt(x_title, a_text, y_title, question):
    return (
        f"次の資料は Wikipedia の記事「{x_title}」の一部で、「{y_title}」が出てきます。\n"
        f"元の質問の中の「{y_title}」を、資料から分かる「{x_title}」との関係で言い換えて、"
        f"「{y_title}」の名前を出さない質問に書き直してください。\n"
        "条件:\n"
        f"- 書き直した質問には「{x_title}」を入れる\n"
        f"- 「{y_title}」の名前は書かない\n"
        "- 元の質問と同じものを聞く（答えを変えない）\n"
        "- 質問は「？」で終わる疑問文にする\n"
        "例: 元の質問「夏目漱石の出生地はどこですか？」→「『吾輩は猫である』の作者の出生地はどこですか？」\n"
        'JSONだけを返してください。形式: {"question":"書き直した質問"}\n\n'
        f"資料:\n{x_title}\n{a_text}\n\n元の質問: {question}"
    )


def parse_compose(text):
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    q = d.get("question") if isinstance(d, dict) else None
    return q.strip() if isinstance(q, str) else None


def compose_reject_reason(rec, q):
    # 言い換えた問いのふるい。掛からなければ None
    if q is None:
        return "JSON が読めない"
    if not MIN_Q_CHARS <= len(q) <= BRIDGE_MAX_Q_CHARS:
        return "問いの長さ"
    if not is_question(q):
        return "問いが疑問文でない"
    if any(p in q for p in OPEN_PHRASES):
        return "答えがいくつもある聞き方"
    nq, na = norm(q), norm(rec["answer"])
    if norm(rec["title"]) in nq or norm(core_title(rec["title"])) in nq:
        return "Y の名前が残っている"
    if norm(core_title(rec["bridge"]["title"])) not in nq:
        return "X の名前が無い"
    if na in nq:
        return "問いに答えが入っている"
    if na in norm(rec["bridge"]["text"]):
        return "答えが A にもある（A だけで答えられる）"
    if nq == norm(rec["question"]):
        return "言い換えていない"
    return None


def rt2_prompt(rec, question):
    a, y = rec["bridge"], rec["title"]
    return (
        "次の 2 つの資料は Wikipedia の記事の一部です。資料だけを根拠に、質問の答えを資料の表記のまま短く書き写してください。\n"
        'JSONだけを返してください。形式: {"answer":"答え"}\n\n'
        f"資料1:\n{a['title']}\n{a['text']}\n\n資料2:\n{y}\n{rec['b_text']}\n\n質問: {question}"
    )


BRIDGE_REASONS = Counter()
if SYN_KIND == "bridge":
    t0 = time.time()
    _b_text = {int(c["chunk_id"]): c["text"] for c in SAMPLED}
    for _r in KEPT:
        _r["b_text"] = _b_text[int(_r["gold_chunk_id"])]
    _convs = [
        [
            {
                "role": "user",
                "content": compose_prompt(
                    r["bridge"]["title"], r["bridge"]["text"], r["title"], r["question"]
                ),
            }
        ]
        for r in KEPT
    ]
    _cparams = SamplingParams(
        max_tokens=GEN_MODEL["max_new_tokens"],
        seed=SEED,
        structured_outputs=StructuredOutputsParams(json=COMPOSE_SCHEMA),
        **GEN_SAMPLING,
    )
    _outs = llm.chat(
        _convs, _cparams, use_tqdm=True, chat_template_kwargs={"enable_thinking": False}
    )
    _composed, _bad_ex, _seen_q = [], {}, set()
    for _r, _o in zip(KEPT, _outs, strict=True):
        _q = parse_compose(_o.outputs[0].text)
        _why = compose_reject_reason(_r, _q)
        if _why is None and norm(_q) in _seen_q:
            _why = "同じ問いがある"
        BRIDGE_REASONS[_why or "通った"] += 1
        if _why is None:
            _seen_q.add(norm(_q))
            _composed.append((_r, _q))
        elif len(_bad_ex.setdefault(_why, [])) < 2:
            _bad_ex[_why].append((_r, _q))
    print(
        f"言い換え（{time.time() - t0:.0f} s）: {len(KEPT)} 問 → ふるいを通った {len(_composed)} 問"
    )
    for _k, _v in BRIDGE_REASONS.most_common():
        print(f"  {_k}: {_v}")
    print("\n除いた例（多い理由から 3 つ、各 2 件）:")
    for _k, _ in [kv for kv in BRIDGE_REASONS.most_common() if kv[0] != "通った"][:3]:
        for _r, _q in _bad_ex.get(_k, []):
            print(
                f"- [{_k}] {_r['question']} → {_q}（X {_r['bridge']['title']} / Y {_r['title']}）"
            )

    # 往復の確かめ 2: A と B の両方を渡して答えさせ、元の答えと合う問いだけ残す。B だけでも答えられるかは記録する
    t0 = time.time()
    _outs2 = llm.chat(
        [[{"role": "user", "content": rt2_prompt(r, q)}] for r, q in _composed],
        _rt_params,
        use_tqdm=True,
        chat_template_kwargs={"enable_thinking": False},
    )
    _outs_b = llm.chat(
        [
            [{"role": "user", "content": rt_prompt(r["title"], r["b_text"], q)}]
            for r, q in _composed
        ],
        _rt_params,
        use_tqdm=True,
        chat_template_kwargs={"enable_thinking": False},
    )
    _bridged, _rt2_bad = [], []
    for (_r, _q), _o2, _ob in zip(_composed, _outs2, _outs_b, strict=True):
        _rt = parse_rt(_o2.outputs[0].text)
        if not rt_match(_r["answer"], _rt):
            if len(_rt2_bad) < 6:
                _rt2_bad.append((_r, _q, _rt))
            continue
        _bridged.append(
            {
                "q_id": _r["q_id"],
                "question": _q,
                "answer": _r["answer"],
                "gold_chunk_id": _r["gold_chunk_id"],
                "title": _r["title"],
                "is_lead": _r["is_lead"],
                "n_article_chunks": _r["n_article_chunks"],
                "answer_chunk_ids": _r["answer_chunk_ids"],
                "bridge_chunk_id": _r["bridge"]["chunk_id"],
                "bridge_title": _r["bridge"]["title"],
                "hop2_question": _r["question"],  # 言い換える前の Y についての問い
                "b_only_ok": rt_match(_r["answer"], parse_rt(_ob.outputs[0].text)),
            }
        )
    BRIDGE_REASONS["往復 2 で答えが合わない"] = len(_composed) - len(_bridged)
    print(
        f"\n往復の確かめ 2（{time.time() - t0:.0f} s）: {len(_composed)} 問 → 残った {len(_bridged)} 問。"
        f"B だけでも答えられる {sum(r['b_only_ok'] for r in _bridged)} 問"
    )
    print("往復 2 で落とした例（問い → 答え / A と B を読ませて出た答え）:")
    for _r, _q, _rt in _rt2_bad:
        print(f"- {_q} → {_r['answer']} / {_rt}（X {_r['bridge']['title']} / Y {_r['title']}）")
    KEPT = _bridged
else:
    print("SYN_KIND が single なので飛ばす")

# %% [markdown]
# ## dev と train に分けて保存する
#
# 記事名のハッシュで半分ずつに分ける（同じ記事が両方に入らない）。dev は `DEV_SIZE` 問を手元評価に使い、
# 残りの dev 側の問い（dev_rest）と train 側の問いは、検索や回答モデルの学習データの候補として控える。

# %%
# [syn5.1 save]


def split_of(title):
    h = int(hashlib.sha1(f"syn-split-v1:{title}".encode()).hexdigest(), 16)
    return "dev" if h % 2 == 0 else "train"


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


_dev = [r for r in KEPT if split_of(r["title"]) == "dev"]
_train = [r for r in KEPT if split_of(r["title"]) == "train"]
random.Random(SEED).shuffle(_dev)
DEV, DEV_REST = _dev[:DEV_SIZE], _dev[DEV_SIZE:]
if len(DEV) < DEV_SIZE:
    print(f"[警告] dev が {len(DEV)} 問しかない（{DEV_SIZE} 問に届かない）。N_SAMPLE を増やすこと")
write_jsonl(os.path.join(OUT_DIR, "dev.jsonl"), DEV)
write_jsonl(os.path.join(OUT_DIR, "dev_rest.jsonl"), DEV_REST)
write_jsonl(os.path.join(OUT_DIR, "train.jsonl"), _train)
write_json(
    os.path.join(OUT_DIR, "meta.json"),
    {
        "syn_id": SYN_ID,
        "kind": SYN_KIND,
        "seed": SEED,
        "n_sample": N_SAMPLE,
        "min_chars": MIN_CHARS,
        "gen_model": GEN_MODEL,
        "gen_sampling": GEN_SAMPLING,
        "prompt": qa_prompt("{title}", "{text}"),
        "filters": {
            "min_q_chars": MIN_Q_CHARS,
            "max_q_chars": MAX_Q_CHARS,
            "max_a_chars": MAX_A_CHARS,
            "open_phrases": list(OPEN_PHRASES),
        },
        "rt_prompt": rt_prompt("{title}", "{text}", "{question}"),
        "rt_match": "norm が一致、または片方がもう片方を含み違いが 2 字以内（温度 0）",
        "reject_reasons": dict(_reasons),
        "bridge": None
        if SYN_KIND != "bridge"
        else {
            "min_title_chars": BRIDGE_MIN_TITLE_CHARS,
            "max_title_chars": BRIDGE_MAX_TITLE_CHARS,
            "max_title_freq": BRIDGE_MAX_TITLE_FREQ,
            "max_q_chars": BRIDGE_MAX_Q_CHARS,
            "numeric_title": NUMERIC_TITLE.pattern,
            "compose_prompt": compose_prompt("{X}", "{A}", "{Y}", "{question}"),
            "rt2_prompt": "資料1 = A、資料2 = B、質問 = 言い換えた問い（rt_prompt と同じ頼み方）",
            "reject_reasons": dict(BRIDGE_REASONS),
            "b_only_ok": sum(r["b_only_ok"] for r in KEPT),
        },
        "counts": {
            "sampled": len(RAW),
            "candidates": len(CANDIDATES),
            "kept": len(KEPT),
            "dev": len(DEV),
            "dev_rest": len(DEV_REST),
            "train": len(_train),
        },
    },
)


def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


print(f"dev {len(DEV)} / dev_rest {len(DEV_REST)} / train {len(_train)}")
print(
    f"dev: 問いの長さ 中央値 {_median(len(r['question']) for r in DEV)} 字 / 答えの長さ 中央値 "
    f"{_median(len(r['answer']) for r in DEV)} 字 / 答えが数字を含む {sum(bool(re.search(r'[0-9０-９]', r['answer'])) for r in DEV)} 問 / "
    f"記事の先頭のチャンク {sum(r['is_lead'] for r in DEV)} 問"
)
print("\n例（dev から 15 問）:")
for _r in random.Random(SEED + 1).sample(DEV, min(15, len(DEV))):
    if SYN_KIND == "bridge":
        print(
            f"- {_r['question']} → {_r['answer']}（X {_r['bridge_title']} → Y {_r['title']}、"
            f"chunk {_r['bridge_chunk_id']} → {_r['gold_chunk_id']}。元の問い: {_r['hop2_question']}）"
        )
    else:
        print(f"- {_r['question']} → {_r['answer']}（{_r['title']}、chunk {_r['gold_chunk_id']}）")
print("\nSYN_DATA DONE", OUT_DIR)
