# ---
# jupyter:
#   colab:
#     runtime_attributes:
#       runtime_version: '2026.07'
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: colab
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
# # 配布チャンクから、複数の記事を参照する問いを機械的に作る（m1、手元評価用）
#
# syn s2 は 1 段の問いだけで、回答モデルの比較（sft-clean1 を見逃す）と 2 段の問い向けの検索の変更（run020 の HOP2Q tail）が測れなかった。
# b1 は Qwen3.5-0.8B に問いを言い換えさせたが、意味が壊れて使えなかった。ここでは **LLM を使わず**、Wikipedia の記事の
# 書き出しの決まった形から事実を取り出し、テンプレートで JEMHopQA と同じ 2 種類の問いを作る。
#
# 1. 記事ごとの先頭チャンク（同じ記事名で chunk_id が最小）を集める
# 2. 人物: 先頭チャンクの書き出し「名前（読み、1950年3月1日 - ）は、日本の俳優。」から生年月日と職業を取る
# 3. 比較: 同じ職業の 2 人で「A と B では、どちらが先に生まれましたか？」（答え = 名前）/「A と B は同じ年に生まれましたか？」（はい / いいえ）
# 4. 2 段: 作品の先頭チャンクの「『X』は、Y による日本の漫画」「監督は Y」などから作者・監督・歌手 Y（人物）を取り、
#    「『X』の作者は何年生まれですか？」（答え = Y の生年。問いに Y の名前は無い = X → Y とたどる）
# 5. 記事名のハッシュで dev / train に分けて Drive に保存する（使う記事がすべて同じ側の問いだけ。s2 と同じ規則）
#
# ## 使い方
#
# 1. ランタイムのタイプ: **CPU でよい**（GPU は使わない）、ランタイムのバージョン **2026.07**
# 2. **Ctrl+F9**。最後のセルに `SYN_MECH DONE` が出たら終わり。`[mech` で始まるセルの出力をすべて貼る
#
# ## ルール上の注意
#
# - 合成データは「配布チャンクからの機械的作成」（ルール）。LLM は使わない
# - コンペの質問ファイルは読み込まない（提出用ノートの `[step2.1]` は実行しない）
# - データの処理はすべてこの Colab 上で行う（ルール 6.2）。実行するのは本人

# %%
# [mech0.1 setup]
import glob
import hashlib
import json
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict

from google.colab import drive
from IPython.utils.capture import capture_output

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


LOG_PATH = "/content/syn_mech_steps.log"


def run_step(tag, src=None):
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
    print(f"  [{tag}] {time.time() - t0:.0f} s")


BASELINE_NOTEBOOK = find_baseline(BASELINE_NOTEBOOK)
STEPS = load_steps(BASELINE_NOTEBOOK)
print("提出用ノート:", BASELINE_NOTEBOOK)

# %% [markdown]
# ## 設定

# %%
# [mech1.1 config]
# 保存先 WORK_DIR/syn/<SYN_ID>/。作り直すときは変える
SYN_ID = "m1"
SEED = 20261112
# dev（手元評価）に残す問いの数（種類ごと）。残りの dev 側の問いは dev_rest に置く
DEV_SIZE = {"compositional": 400, "comparison": 400, "comparison_yn": 200}
HEAD_CHARS = 250  # 生年月日を探す書き出しの長さ（「は、」より前に限る）
# 生年月日（「1950年3月1日 -」「1950年（昭和25年）3月1日 - 」）。直後のダッシュ = 生まれ（没年月日の前）
BIRTH = re.compile(
    r"([0-9]{3,4})年(?:\s*[（(][^）)]{0,12}[）)])?\s*([0-9]{1,2})月\s*([0-9]{1,2})日\s*[-‐－–—―〜~]"
)
# 職業 = 「は、」の後の最初の句（「、」「。」まで）の最後の「の」より後の語（「日本の俳優」→ 俳優、「日本のプロ野球選手（投手）」→ プロ野球選手）
OCCUPATION_TAIL = re.compile(r"([一-龥ぁ-んァ-ヴー]{2,12})$")
# 人の役割を表す語の末尾。職業がこれで終わる記事だけを人物とみなす（「テレビドラマ」「大会」など期間を書く記事を除く）
PERSON_ROLE_SUFFIX = (
    "家",
    "者",
    "手",
    "優",
    "員",
    "士",
    "師",
    "人",
    "官",
    "長",
    "王",
    "帝",
    "皇",
    "将",
    "僧",
    "タレント",
    "アナウンサー",
    "モデル",
    "アイドル",
    "ダンサー",
    "ライター",
    "デザイナー",
    "プロデューサー",
    "ディレクター",
    "シンガー",
    "コメディアン",
    "レスラー",
    "ボクサー",
    "キャスター",
    "ミュージシャン",
    "ギタリスト",
    "ベーシスト",
    "ドラマー",
    "ピアニスト",
    "バイオリニスト",
    "ヴァイオリニスト",
    "アーティスト",
    "クリエイター",
    "コーチ",
    "監督",
    "大名",
    "武将",
    "天皇",
)
MIN_GROUP = 2  # 比較に使う職業の最少人数
# 2 段: 作品の先頭チャンクから人物 Y を取る形（関係、正規表現、問いのテンプレート）。Y は「人物」（生年月日が取れる記事）だけ
NAME = r"([^、。「」『』（）()\s]{2,25})"
# 作品の書き出しの最初の文が、映像作品 / 曲を説明しているか（「監督は」「作詞は」がほかの話の中に出てくる記事を除く）
FILM = re.compile(
    r"(映画|映画作品|ドラマ|テレビドラマ|アニメ|アニメーション|アニメ作品)(である|です)?$"
)
SONG = re.compile(r"(楽曲|曲|シングル|アルバム|歌)")
# (関係, 正規表現, 問いのテンプレート, 探す範囲 "first" = 最初の文 / "lead" = 最初の 3 文, 最初の文が満たす条件)
BRIDGE_PATTERNS = [
    (
        "作者",
        re.compile(r"は、" + NAME + r"による(?:日本の)?(?:漫画|小説|ライトノベル|絵本)"),
        "『{x}』の作者は何年生まれですか？",
        "first",
        None,
    ),
    (
        "監督",
        re.compile(NAME + r"監督(?:による|の)[^。]{0,15}映画"),
        "『{x}』の監督は何年生まれですか？",
        "first",
        FILM,
    ),
    (
        "監督",
        re.compile(r"監督は" + NAME + r"[。、がで]"),
        "『{x}』の監督は何年生まれですか？",
        "lead",
        FILM,
    ),
    (
        "脚本",
        re.compile(r"脚本は" + NAME + r"[。、がで]"),
        "『{x}』の脚本家は何年生まれですか？",
        "lead",
        FILM,
    ),
    (
        "歌手",
        re.compile(
            r"は、"
            + NAME
            + r"の(?:楽曲|曲|[0-9]+(?:作|枚)目の(?:シングル|アルバム)|シングル|アルバム)"
        ),
        "「{x}」を発表した歌手は何年生まれですか？",
        "first",
        None,
    ),
    (
        "作詞",
        re.compile(r"作詞は" + NAME + r"[。、がで]"),
        "「{x}」の作詞者は何年生まれですか？",
        "lead",
        SONG,
    ),
    (
        "作曲",
        re.compile(r"作曲は" + NAME + r"[。、がで]"),
        "「{x}」の作曲者は何年生まれですか？",
        "lead",
        SONG,
    ),
]
MAX_PER_Y = 3  # 同じ人物 Y を答えにする 2 段の問いの上限（多作な作者に偏らない）
# 名前が並んでいる印（「および」「及び」、ひらがな以外に挟まれた「と」）。「藤沢とおる」の「と」は名前の一部なので数えない
LIST_MARK = re.compile(r"および|及び|並びに|[^ぁ-ん]と[^ぁ-ん]")

# %% [markdown]
# ## 記事の先頭チャンクを集める
#
# 提出用ノートの `[step1.1]`（設定）と `[step1.3]`（配布データの取得）だけを実行する。検索のインデックス・質問は取らない。

# %%
# [mech2.1 leads]
run_step("step1.1", apply_overrides(STEPS["step1.1"], {"RUN_ID": f"syn/{SYN_ID}/_run"}))
run_step("step1.2")
run_step("step1.3", apply_overrides(STEPS["step1.3"], {"SELECTED_INDEXES": []}))
OUT_DIR = os.path.join(WORK_DIR, "syn", SYN_ID)
os.makedirs(OUT_DIR, exist_ok=True)
print("保存先:", OUT_DIR)

CHUNK_FILES = sorted(
    f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl")
)
t0 = time.time()
LEAD = {}  # 記事名 → (先頭チャンクの chunk_id, 本文)
for _name in CHUNK_FILES:
    with open(os.path.join(CHUNKS_DIR, _name), encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["title"] not in LEAD or c["chunk_id"] < LEAD[c["title"]][0]:
                LEAD[c["title"]] = (int(c["chunk_id"]), c["text"])
print(f"記事 {len(LEAD)} 件の先頭チャンクを集めた（{time.time() - t0:.0f} s）")

# %% [markdown]
# ## 人物（生年月日・職業）

# %%
# [mech2.2 persons]
_PUNCT = re.compile(r"[\s「」『』（）()\[\]【】、。，．,.・:：;；!！?？\"'“”‘’〜~ー-]")


def norm(s):
    # 評価ノートの norm と同じ
    return _PUNCT.sub("", unicodedata.normalize("NFKC", s or "").lower())


def core_title(title):
    # 末尾の曖昧さ回避の括弧（「山田太郎 (俳優)」）を除いた名前。syn_data と同じ
    return re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", title).strip() or title


def parse_person(text):
    # 書き出しの「（…生年月日 - …）は、説明。」から (年, 月, 日, 職業) を取る。人物でなければ None
    t = unicodedata.normalize("NFKC", text)
    i = t.find("は、")
    if i < 0 or i > HEAD_CHARS:
        return None
    m = BIRTH.search(t[:i])
    if not m:
        return None
    # 期間の書き方（「1964年10月10日 - 10月24日」= 大会など）は除く。人物は「- ）」か「- 没年月日）」
    after = t[m.end() : i]
    if not re.match(r"\s*(?:[）)]|[0-9]{3,4}年)", after):
        return None
    y, mo, d = (int(x) for x in m.groups())
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return None
    clause = re.split(r"[、。]", t[i + 2 :], maxsplit=1)[0]
    clause = re.sub(r"[（(][^）)]*[）)]", "", clause).strip()
    clause = re.sub(r"(である|です)$", "", clause).split("の")[-1]  # 「日本の俳優」→「俳優」
    occ = OCCUPATION_TAIL.search(clause)
    # 職業が人の役割で終わるものだけ（テレビ番組・組織など、期間を書く人物以外の記事を除く）
    if not occ or not occ.group(1).endswith(PERSON_ROLE_SUFFIX):
        return None
    return y, mo, d, occ.group(1)


_core_count = Counter(core_title(t) for t in LEAD)
PERSONS = {}  # 記事名 → {cid, birth, occupation, name}
_why = Counter()
for _t in sorted(LEAD):
    _p = parse_person(LEAD[_t][1])
    if _p is None:
        continue
    _name = core_title(_t)
    if _core_count[_name] > 1:
        _why["同じ名前の記事がほかにもある"] += 1
        continue
    if len(norm(_name)) < 2:
        _why["名前が短い"] += 1
        continue
    PERSONS[_t] = {
        "cid": LEAD[_t][0],
        "birth": _p[:3],
        "occupation": _p[3],
        "name": _name,
    }
    _why["人物"] += 1
PERSON_BY_NAME = {p["name"]: t for t, p in PERSONS.items()}
_occ = Counter(p["occupation"] for p in PERSONS.values() if p["occupation"])
print("人物の記事:", dict(_why))
print("職業の多い順:", _occ.most_common(20))
for _t in random.Random(SEED).sample(sorted(PERSONS), min(10, len(PERSONS))):
    _p = PERSONS[_t]
    print(f"- {_t}: {_p['birth']} / {_p['occupation']} / 書き出し {LEAD[_t][1][:70]!r}")

# %% [markdown]
# ## 比較の問い

# %%
# [mech3.1 comparison]


def split_of(title):
    # syn_data と同じ規則（記事名のハッシュで半分ずつ）
    h = int(hashlib.sha1(f"syn-split-v1:{title}".encode()).hexdigest(), 16)
    return "dev" if h % 2 == 0 else "train"


def cmp_record(kind, a, b, question, answer):
    pa, pb = PERSONS[a], PERSONS[b]
    return {
        "q_id": f"syn_{SYN_ID}_{kind}_{pa['cid']}_{pb['cid']}",
        "type": "comparison",
        "kind": kind,
        "question": question,
        "answer": answer,
        "gold_titles": [a, b],
        "gold_chunk_ids": [pa["cid"], pb["cid"]],
        "answer_chunk_ids": [pa["cid"], pb["cid"]],
        "split": split_of(a),
    }


_rng = random.Random(SEED)
_groups = defaultdict(list)  # (split, 職業) → 人物
for _t, _p in PERSONS.items():
    if _p["occupation"]:
        _groups[(split_of(_t), _p["occupation"])].append(_t)
COMPARISON, _used = [], set()
for _key in sorted(_groups):
    _ts = sorted(_groups[_key])
    if len(_ts) < MIN_GROUP:
        continue
    # はい: 同じ年に生まれた 2 人。いいえ / どちらが先: 違う年に生まれた 2 人
    _by_year = defaultdict(list)
    for _t in _ts:
        _by_year[PERSONS[_t]["birth"][0]].append(_t)
    for _y in sorted(_by_year):
        _same = [t for t in _by_year[_y] if t not in _used]
        _rng.shuffle(_same)
        for a, b in zip(_same[0::2], _same[1::2], strict=False):
            _used.update((a, b))
            n_a, n_b = PERSONS[a]["name"], PERSONS[b]["name"]
            COMPARISON.append(
                cmp_record("yn", a, b, f"{n_a}と{n_b}は同じ年に生まれましたか？", "はい")
            )
    _rest = [t for t in _ts if t not in _used]
    _rng.shuffle(_rest)
    for a, b in zip(_rest[0::2], _rest[1::2], strict=False):
        pa, pb = PERSONS[a], PERSONS[b]
        if pa["birth"][0] == pb["birth"][0]:
            continue
        _used.update((a, b))
        if _rng.random() < 0.5:  # 違う年: どちらが先（答え = 名前）か、同じ年か（いいえ）
            first = a if pa["birth"] < pb["birth"] else b
            COMPARISON.append(
                cmp_record(
                    "first",
                    a,
                    b,
                    f"{pa['name']}と{pb['name']}では、どちらが先に生まれましたか？",
                    PERSONS[first]["name"],
                )
            )
        else:
            COMPARISON.append(
                cmp_record(
                    "yn", a, b, f"{pa['name']}と{pb['name']}は同じ年に生まれましたか？", "いいえ"
                )
            )
_ck = Counter((r["kind"], r["answer"] if r["kind"] == "yn" else "名前") for r in COMPARISON)
print(f"比較の問い {len(COMPARISON)} 問:", dict(_ck))
for _r in _rng.sample(COMPARISON, min(10, len(COMPARISON))):
    a, b = _r["gold_titles"]
    print(
        f"- {_r['question']} → {_r['answer']}（{PERSONS[a]['birth']} / {PERSONS[b]['birth']}、{PERSONS[a]['occupation']}）"
    )

# %% [markdown]
# ## 2 段の問い

# %%
# [mech3.2 compositional]


def find_person(captured):
    # 取り出した文字列そのもの、または「ひらがなの直後から末尾まで」が人物の名前になる最長のもの
    # （「ボクシングを題材とした森川ジョージ」→ 森川ジョージ）。「倉木麻衣」の「麻衣」のような語の途中からの一致は取らない
    s = captured.strip()
    for k in range(len(s) - 1):
        if k and not re.match(r"[ぁ-ん]", s[k - 1]):
            continue
        t = PERSON_BY_NAME.get(s[k:])
        if t is not None:
            return t
    return None


COMPOSITIONAL, _why, _per_y, _examples = [], Counter(), Counter(), defaultdict(list)
for _x in sorted(LEAD):
    if _x in PERSONS:
        continue
    _cid, _text = LEAD[_x]
    _t = unicodedata.normalize("NFKC", _text)
    _sents = [x for x in _t.split("。") if x.strip()]
    _first = _sents[0] if _sents else ""
    for _rel, _pat, _tmpl, _scope, _need in BRIDGE_PATTERNS:
        if _need is not None and not _need.search(_first.strip()):
            continue
        _m = _pat.search(_first + "。" if _scope == "first" else "。".join(_sents[:3]) + "。")
        if not _m:
            continue
        if LIST_MARK.search(_m.group(1)):
            # 「作曲は氷室および布袋寅泰」「ミック・ジャガーとキース・リチャーズ」= 答えが 1 人に決まらない
            _why[f"{_rel}: 複数の人の名前"] += 1
            break
        _y = find_person(_m.group(1))
        if _y is None:
            _why[f"{_rel}: 人物の記事でない"] += 1
            continue  # ほかの形を試す
        _py = PERSONS[_y]
        _xname = core_title(_x)
        _q = _tmpl.format(x=_xname)
        _a = f"{_py['birth'][0]}年"
        if norm(_py["name"]) in norm(_q):
            _why[f"{_rel}: 問いに Y の名前がある"] += 1
        elif norm(_a) in norm(_text):
            _why[f"{_rel}: 答えが X の先頭チャンクにもある"] += 1
        elif _core_count[_xname] > 1:
            _why[f"{_rel}: 同じ名前の作品の記事がほかにもある"] += 1
        elif _per_y[_y] >= MAX_PER_Y:
            _why[f"{_rel}: 同じ Y の問いが上限"] += 1
        else:
            _per_y[_y] += 1
            _why[f"{_rel}: 作った"] += 1
            _r = {
                "q_id": f"syn_{SYN_ID}_comp_{_cid}_{_py['cid']}",
                "type": "compositional",
                "kind": _rel,
                "question": _q,
                "answer": _a,
                "gold_titles": [_x, _y],
                "gold_chunk_ids": [_py["cid"]],
                "answer_chunk_ids": [_py["cid"]],
                "bridge_chunk_id": _cid,
                "bridge_title": _x,
                "title": _y,
                # 2 段の問いは数が少ないので、すべて dev 側に置く（m1 は評価用で学習に使わない。記事の側は y_split・x_split に記録）
                "split": "dev",
                "y_split": split_of(_y),
                "x_split": split_of(_x),
            }
            COMPOSITIONAL.append(_r)
            if len(_examples[_rel]) < 200:
                _examples[_rel].append((_r, _m.group(0)))
        break  # 1 つの作品からは 1 問
print(f"2 段の問い {len(COMPOSITIONAL)} 問。内訳:")
for _k, _v in sorted(_why.items()):
    print(f"  {_k}: {_v}")
for _rel, _ex in _examples.items():
    print(f"\n例（{_rel}、{len(_ex)} 件から 6 件）。問い → 答え（X → Y、書き出しで当たった部分）:")
    for _r, _hit in random.Random(SEED + 1).sample(_ex, min(6, len(_ex))):
        print(
            f"- {_r['question']} → {_r['answer']}（{_r['bridge_title']} → {_r['title']}、{_hit!r}）"
        )

# %% [markdown]
# ## dev と train に分けて保存する

# %%
# [mech4.1 save]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


_all = COMPOSITIONAL + COMPARISON
if len({r["q_id"] for r in _all}) != len(_all):
    raise RuntimeError("q_id が重なっている")
DEV, DEV_REST, TRAIN = [], [], []
for _key, _n in DEV_SIZE.items():
    _sel = [
        r
        for r in _all
        if (r["type"] == "compositional" and _key == "compositional")
        or (
            r["type"] == "comparison"
            and _key == ("comparison_yn" if r["kind"] == "yn" else "comparison")
        )
    ]
    _dev = [r for r in _sel if r["split"] == "dev"]
    random.Random(SEED).shuffle(_dev)
    if _key == "comparison_yn":  # はい / いいえ を半分ずつ
        _yes = [r for r in _dev if r["answer"] == "はい"]
        _no = [r for r in _dev if r["answer"] == "いいえ"]
        _k = min(len(_yes), len(_no), _n // 2)
        _dev = _yes[:_k] + _no[:_k] + _yes[_k:] + _no[_k:]
        _n = 2 * _k
    DEV += _dev[:_n]
    DEV_REST += _dev[_n:]
    TRAIN += [r for r in _sel if r["split"] == "train"]
    if len(_dev) < _n:
        print(f"[警告] dev の {_key} が {len(_dev)} 問しかない（{_n} 問に届かない）")
write_jsonl(os.path.join(OUT_DIR, "dev.jsonl"), DEV)
write_jsonl(os.path.join(OUT_DIR, "dev_rest.jsonl"), DEV_REST)
write_jsonl(os.path.join(OUT_DIR, "train.jsonl"), TRAIN)
write_json(
    os.path.join(OUT_DIR, "meta.json"),
    {
        "syn_id": SYN_ID,
        "kind": "mechanical",
        "seed": SEED,
        "dev_size": DEV_SIZE,
        "head_chars": HEAD_CHARS,
        "birth": BIRTH.pattern,
        "occupation_tail": OCCUPATION_TAIL.pattern,
        "bridge_patterns": [
            (r, p.pattern, t, sc, n.pattern if n else None) for r, p, t, sc, n in BRIDGE_PATTERNS
        ],
        "max_per_y": MAX_PER_Y,
        "counts": {
            "persons": len(PERSONS),
            "comparison": len(COMPARISON),
            "compositional": len(COMPOSITIONAL),
            "dev": dict(Counter(f"{r['type']}/{r['kind']}" for r in DEV)),
            "dev_rest": len(DEV_REST),
            "train": len(TRAIN),
        },
    },
)
print(f"dev {len(DEV)} / dev_rest {len(DEV_REST)} / train {len(TRAIN)}")
print(
    "dev の内訳:",
    dict(
        Counter(f"{r['type']}/{r['kind']}/{r['answer'] if r['kind'] == 'yn' else ''}" for r in DEV)
    ),
)
print("\n例（dev から種類ごとに 5 問）:")
for _k in sorted({(r["type"], r["kind"]) for r in DEV}):
    _rs = [r for r in DEV if (r["type"], r["kind"]) == _k]
    for _r in random.Random(SEED + 2).sample(_rs, min(5, len(_rs))):
        print(
            f"- [{_k[0]}/{_k[1]}] {_r['question']} → {_r['answer']}（{' → '.join(_r['gold_titles'])}）"
        )
print("\nSYN_MECH DONE", OUT_DIR)
