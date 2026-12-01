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
# # 年月日を答える問いを配布チャンクから機械的に作る（d1、回答モデルの DPO と「年月日の物差し」用）
#
# 2026-11-22（ユーザーの決定、13:40 ごろ「進める」）: 配布コーパスの本文は、年月日を「1992年〈平成4年〉8月20日」
# 「1950年（昭和25年）3月1日」のように、年と月日の間に元号の括弧を挟んで書くことが多い。いまの回答モデルは本文の字をそのまま写すので、
# 年月日を聞かれると括弧ごと写すか、年だけを答える。人が書いた JEMHopQA の 2 段の問いでは正解は括弧なしの「1992年8月20日」の形で、
# 年月日の 14 問中 4 問を括弧のせいだけで落としている（an_form）。運営が配った提出用ノートの答えの例も「1803年9月28日」。
# これまでの合成の問い（syn_m2 など）は「本文にそのまま出てくる字」だけを正解にし、syn_m2 は生年月日の全体をわざと問わなかった。
# ここでは逆に、**括弧を除いた年月日の全体**を正解にした問いを、LLM を使わずに作る（手本は syn_m2・syn_mech・syn_cmp）。
#
# 作る問い（種類 = `kind`）:
# - `date1`（1 段）: 「{名前}の生年月日はいつですか？」「{名前}が亡くなったのは何年何月何日ですか？」など。
#   正解 = 括弧を除いた「YYYY年M月D日」（数字は本文のまま。全角の数字は半角にする。月日の 0 埋めはしない）。正解の資料 = その人の先頭チャンク
# - `date2`（2 段）: syn_m2 のたどり方（作品 → 人物、人物 → 家族・相方・師事した人）で人物 Y にたどり、Y の生年月日（全体）を問う。
#   行の形は syn_m2 の 2 段の行と同じ（正解の資料 = Y の先頭チャンク、`bridge_chunk_id` = X の先頭チャンク）
# - `year1`（1 段、守りの問い）: 「{名前}は何年に生まれましたか？」→「YYYY年」（年を聞かれたら年だけ、を崩さないため）
#
# それぞれ、本文が括弧入りの形のもの（`date_style` = bracket）を主に、括弧の無い形のもの（plain）を `PLAIN_SHARE` の割合で混ぜる。
# 行に `date_style`・括弧の形（`bracket`）・本文での元の字（`raw_date`）を残す（sft_data が答えのチャンクを探すときは `raw_date` を使う）。
#
# - dev / train は答えの記事（Y。1 段ならその記事）の記事名のハッシュで分ける（syn_q2 と同じハッシュ）。2 段は X が反対の側なら使わない
# - 手元評価に使う記事（JEMHopQA の手元評価 328 問の正解記事、syn s2・m1 の dev / dev_rest）を含む問いは作らない（syn_cmp と同じ）
# - 画面に出す例は train 側だけ。dev 側の問いは出さない（dev は年月日の物差しに残す）
#
# ## 使い方
#
# 1. ランタイムのタイプ: **T4 GPU**、ランタイムのバージョン **2026.07**。GPU の計算はしないが、配布チャンクの取得に借りる
#    提出用ノートの `[step1.2]` が run033 から GPU なしだと止まる（syn_m2 の使い方の「CPU でよい」は run033 より前の書き方）
# 2. **Ctrl+F9**。最後のセルに `SYN_DATE DONE d1` が出たら終わり。数の表と例 20 問（train 側）を読む
# 3. 保存先に train.jsonl・dev.jsonl・manifest.json がそろっていれば作り直さず、保存済みの数と例だけを出す（作り直すなら SYN_ID を変える）
#
# ## ルール上の注意
#
# - 合成データは「配布チャンクからの機械的作成」（ルール）。LLM は使わない
# - コンペの質問ファイルは読み込まない（提出用ノートの `[step2.1]` は実行しない）
# - データの処理はすべてこの Colab 上で行う（ルール 6.2）。実行するのは本人

# %%
# [dt0.1 setup]
import glob
import hashlib
import json
import os
import random
import re
import time
import unicodedata
import urllib.request
from collections import Counter

from google.colab import drive
from IPython import get_ipython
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


LOG_PATH = "/content/syn_date_steps.log"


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
# [dt1.1 config]
# 保存先 WORK_DIR/syn/<SYN_ID>/（train.jsonl・dev.jsonl・manifest.json）。3 つそろっていれば作り直さない。作り直すときは SYN_ID を変える
SYN_ID = "d1"
SAVED_FILES = ("train.jsonl", "dev.jsonl", "manifest.json")
SEED = 20261122
# 種類ごと・側ごとに作る問いの数（足りなければあるだけ）
N_PER_KIND = {"train": 400, "dev": 60}
# 本文が括弧の無い形（plain）の問いの割合。残りは括弧入りの形（bracket）。
# 括弧入りが目標に足りないときは、括弧なしも同じ割合になるまで減らす（割合を保つ）
PLAIN_SHARE = 0.2
# 選ぶ順。いちばん少ない date2 を先に選ぶ（同じ人物の上限 MAX_PER_Y を、たどる問いに先に使う）
KINDS = ["date2", "date1", "year1"]
MAX_PER_Y = 2  # 同じ答えの記事（人物）の問いの上限（種類・問う値を合わせて）
MAX_PER_X = 3  # date2 で、同じたどり始めの記事 X の問いの上限（syn_m2 と同じ）
# dev / train の分け方は syn_q2 の split_of と同じ（記事名のハッシュが DEV_MOD で割り切れると dev = 約 2 割）。
# 答えの記事 Y の側で決め、2 段の問いは X が反対の側なら使わない。
# syn_q2 と同じハッシュにする理由: (1) 書き手の 2 段の dev（syn/q2w の dev = Y の記事名がこのハッシュで dev）の答えの記事が、
# こちらの train に入らない（q2w の dev のファイルは読まない）。(2) syn_mech・syn_cmp のハッシュ（syn-split-v1、半分ずつ）の dev 側は、
# s2・m1 の dev / dev_rest としてほとんど下の HELD_FILES で除かれるので、同じハッシュで分けると dev がほとんど残らない
DEV_MOD = 5
# 問いの言い回し（種類・問う値ごとに 3 通り。どれを使うかは問いごとに q_id から決める）。
# name = 人物の名前（記事名の末尾の括弧を除いたもの）、np = たどる名詞句（syn_m2 と同じ「『X』の監督」「X の父」）
TEMPLATES = {
    "date1": {
        "生年月日": [
            "{name}の生年月日はいつですか？",
            "{name}が生まれたのは何年何月何日ですか？",
            "{name}は何年何月何日に生まれましたか？",
        ],
        "没年月日": [
            "{name}が亡くなったのは何年何月何日ですか？",
            "{name}の没年月日はいつですか？",
            "{name}は何年何月何日に亡くなりましたか？",
        ],
    },
    "date2": {
        "生年月日": [
            "{np}の生年月日はいつですか？",
            "{np}が生まれたのは何年何月何日ですか？",
            "{np}は何年何月何日に生まれましたか？",
        ],
    },
    "year1": {
        "生年": [
            "{name}は何年に生まれましたか？",
            "{name}が生まれたのは何年ですか？",
            "{name}は何年生まれですか？",
        ],
    },
}
ATTR_KEY = {
    "生年月日": "birthdate",
    "没年月日": "deathdate",
    "生年": "birthyear",
}  # q_id に入れる名前
N_EXAMPLES = 20  # 質の確かめに出す例の数（train 側だけから）
# 手元評価に使う記事（ここに出る記事を含む問いは作らない）。WORK_DIR からの相対パス。無いファイルがあれば止まる。
# syn_cmp と同じ 4 本（syn_m2 は m2b から m1 の 2 本を除いていない）。書き手の 2 段の dev（syn/q2w の dev）は読まない（上の DEV_MOD の説明）
HELD_FILES = [
    "syn/s2/dev.jsonl",
    "syn/s2/dev_rest.jsonl",
    "syn/m1/dev.jsonl",
    "syn/m1/dev_rest.jsonl",
]
JEMHOPQA_URL = (
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/fed5024f4f39f02727e699cb7ccb67935a779a5a"
    "/corpus_ver1.2/{split}_ver1.2.json"
)
JEM_EVAL_QUESTIONS = 328  # 手元評価の問いの数（eval_jemhopqa と同じ規則で数えて一致を確かめる）
if not 0 <= PLAIN_SHARE < 1:
    raise ValueError(f"PLAIN_SHARE は 0 以上 1 未満にする: {PLAIN_SHARE}")

# ここから下の規則は syn_m2 の [m2_1.1 config] から写した（値は同じ）。人物の判定と、たどり方（作品・家族・相方・師事）
HEAD_CHARS = 250  # 生年月日を探す書き出しの長さ（「は、」より前に限る）
# 生年月日（「1950年3月1日 -」「1950年（昭和25年）3月1日 - 」）。直後のダッシュ = 生まれ（没年月日の前）
BIRTH = re.compile(
    r"([0-9]{3,4})年(?:\s*[（(〈][^）)〉]{0,12}[）)〉])?\s*([0-9]{1,2})月\s*([0-9]{1,2})日\s*[-‐－–—―〜~]"
)
# 没年月日（生年月日の直後のダッシュに続く日付。「1930年7月3日 - 2003年1月12日」の後ろ）。m2c
DEATH = re.compile(
    r"[-‐－–—―〜~]\s*([0-9]{3,4})年(?:\s*[（(〈][^）)〉]{0,12}[）)〉])?\s*([0-9]{1,2})月\s*([0-9]{1,2})日"
)
OCCUPATION_TAIL = re.compile(r"([一-龥ぁ-んァ-ヴー]{2,12})$")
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
# 1. 作品 → 人物（m1 の形 + 主演・原作）。(関係, 正規表現, 名詞句, 探す範囲 "first" = 最初の文 / "lead" = 最初の 3 文, 最初の文の条件)
NAME = r"([^、。「」『』（）()\s]{2,25})"
FILM = re.compile(
    r"(映画|映画作品|ドラマ|テレビドラマ|アニメ|アニメーション|アニメ作品)(である|です)?$"
)
SONG = re.compile(r"(楽曲|曲|シングル|アルバム|歌)")
WORK_PATTERNS = [
    (
        "作者",
        re.compile(r"は、" + NAME + r"による(?:日本の)?(?:漫画|小説|ライトノベル|絵本)"),
        "『{x}』の作者",
        "first",
        None,
    ),
    (
        "監督",
        re.compile(NAME + r"監督(?:による|の)[^。]{0,15}映画"),
        "『{x}』の監督",
        "first",
        FILM,
    ),
    ("監督", re.compile(r"監督は" + NAME + r"[。、がで]"), "『{x}』の監督", "lead", FILM),
    ("脚本", re.compile(r"脚本は" + NAME + r"[。、がで]"), "『{x}』の脚本家", "lead", FILM),
    ("主演", re.compile(r"主演は" + NAME + r"[。、がで]"), "『{x}』の主演俳優", "lead", FILM),
    (
        "主演",
        re.compile(NAME + r"主演の[^。]{0,15}(?:映画|ドラマ|アニメ)"),
        "『{x}』の主演俳優",
        "first",
        FILM,
    ),
    ("原作", re.compile(r"原作は" + NAME + r"(?:の|による)"), "『{x}』の原作者", "lead", FILM),
    (
        "歌手",
        re.compile(
            r"は、"
            + NAME
            + r"の(?:楽曲|曲|[0-9]+(?:作|枚)目の(?:シングル|アルバム)|シングル|アルバム)"
        ),
        "「{x}」を発表した歌手",
        "first",
        None,
    ),
    ("作詞", re.compile(r"作詞は" + NAME + r"[。、がで]"), "「{x}」の作詞者", "lead", SONG),
    ("作曲", re.compile(r"作曲は" + NAME + r"[。、がで]"), "「{x}」の作曲者", "lead", SONG),
]
# 歌の形（「は、Y の 3 枚目のシングル」）は、名前の取り出しが「Y の 3 枚目」まで広がる（m2・m2b はこの形を落としていた）。
# 名前の後ろがこの語だけのとき、その前までを名前とみる（m2c。歌手・グループの両方）
ARTIST_TAIL = re.compile(
    r"^(?:[0-9]+(?:作|枚)目|メジャー|インディーズ|通算|配信限定|配信|デジタル|デビュー|ファースト|セカンド|サード|"
    r"ミニ|ベスト|ライブ|オリジナル|スタジオ|・)+$"
)
# 2. 人物 → 家族。「父は俳優の Y。」の Y（文の終わりか、次の「、母は」の手前まで）。前が「。」「、」か書き出しのものだけ（「義父は」は取らない）
FAMILY_REL = (
    "父",
    "母",
    "夫",
    "妻",
    "兄",
    "姉",
    "弟",
    "妹",
    "長男",
    "長女",
    "次男",
    "次女",
    "三男",
    "三女",
    "息子",
    "娘",
    "祖父",
    "祖母",
    "叔父",
    "叔母",
    "伯父",
    "伯母",
)
_FAM = "|".join(sorted(FAMILY_REL, key=len, reverse=True))
FAMILY = re.compile(rf"(?:^|(?<=[。、\s]))({_FAM})は([^。]{{1,80}}?)(?=。|、(?:{_FAM})は|$)")
# 家族の文の途中で別の関係の人の話に移るところ（「弟は A、甥に B がいる」）の手前で切る（syn_m2 の KIN_CUT。m2d から入っている）
_KIN = "|".join(
    sorted(
        FAMILY_REL
        + (
            "甥",
            "姪",
            "孫",
            "曾孫",
            "ひ孫",
            "いとこ",
            "従兄弟",
            "従姉妹",
            "従兄",
            "従弟",
            "従姉",
            "従妹",
        )
        + ("四男", "四女", "五男", "五女", "子", "子供", "子ども", "親", "両親", "夫人", "婿", "嫁")
        + ("親戚", "親族", "一族", "家族"),
        key=len,
        reverse=True,
    )
)
NEXT_KIN = re.compile(rf"、(?=[^、。]{{0,3}}?(?:{_KIN})(?:は|に|が|の|も|で|と|を|や))")
# 4. 人物 → 相方（m2c）。「相方は Y。」が先頭チャンクに 1 つだけのとき（「元相方は」は前の字が区切りでないので取らない）
PARTNER = re.compile(r"(?:^|(?<=[。、\s]))相方は、?([^。、]{1,40}?)(?=。|、|$)")
# 5. 人物 → 師事した人（m2c）。「Y に師事」は「師事」が先頭チャンクに 1 つだけのとき / 「師匠は Y。」も 1 つだけのとき
MENTOR = re.compile(NAME + r"に師事")
MASTER = re.compile(r"(?:^|(?<=[。、\s]))師匠は、?([^。、]{1,40}?)(?=。|、|$)")
# 「〇〇卒業後、Y に師事」の「、」の前がこの字で終わっていれば文の切れ目（名前の並びでない）とみる
# （「ピアノを A に、作曲を B に師事」の「に」、「と」「や」で終わるものは並びとみる。syn_m2c 2 回目の後で足した）
CLAUSE_END = re.compile(r"(?![にとや])[ぁ-ん後年月日時頃際中]$")
# 名前が並んでいる印（「および」「及び」、ひらがな以外に挟まれた「と」）。m1 と同じ
LIST_MARK = re.compile(r"および|及び|並びに|[^ぁ-ん]と[^ぁ-ん]")

# ここから下はこのノートで足した規則。本文（NFKC にする前）での年月日の書き方を読む。
# BIRTH・DEATH は NFKC にした本文で読むので、全角の（）が半角の () になり、括弧の形が分からない。
# そこで同じ形を、全角の数字・全角の括弧・全角のダッシュのまま読む（年 / 開き括弧 / 括弧の中 / 閉じ括弧 / 月 / 日 の 6 つの group）。
# 取った日付が BIRTH・DEATH（syn_m2 の取り出し）の日付と合うものだけ使う
_RAW_DIGIT = "[0-9０-９]"
_RAW_DASH = "[-‐‑－–—―〜~～]"
RAW_DATE = (
    rf"({_RAW_DIGIT}{{3,4}})年"
    r"(?:\s*([（(〈])([^）)〉]{0,12})([）)〉]))?"
    rf"\s*({_RAW_DIGIT}{{1,2}})月\s*({_RAW_DIGIT}{{1,2}})日"
)
RAW_BIRTH = re.compile(RAW_DATE + rf"\s*{_RAW_DASH}")
RAW_DEATH = re.compile(rf"{_RAW_DASH}\s*" + RAW_DATE)
# 括弧の形の呼び名（開きと閉じの字の組）。ほかの組み合わせは「その他」
BRACKET_NAMES = {"（）": "全角（）", "()": "半角()", "〈〉": "山括弧〈〉"}
# 正解の形（括弧が残っていないことの確かめ）
ANSWER_FORM = {
    "date1": re.compile(r"[0-9]{3,4}年[0-9]{1,2}月[0-9]{1,2}日"),
    "date2": re.compile(r"[0-9]{3,4}年[0-9]{1,2}月[0-9]{1,2}日"),
    "year1": re.compile(r"[0-9]{3,4}年"),
}

# %% [markdown]
# ## 記事の先頭チャンクを集める
#
# 提出用ノートの `[step1.1]`（設定）・`[step1.2]`（版と GPU の確かめ）・`[step1.3]`（配布データの取得）だけを実行する。
# 検索のインデックス・質問は取らない。保存済みなら `[step1.1]` だけ実行して、下の重いセルを飛ばす

# %%
# [dt2.1 leads]
run_step("step1.1", apply_overrides(STEPS["step1.1"], {"RUN_ID": f"syn/{SYN_ID}/_run"}))
WORK_DIR = globals()["WORK_DIR"]  # 提出用ノートの [step1.1] が決める作業フォルダ
OUT_DIR = os.path.join(WORK_DIR, "syn", SYN_ID)
SAVED = all(os.path.isfile(os.path.join(OUT_DIR, f)) for f in SAVED_FILES)
if SAVED:
    _t = time.gmtime(os.path.getmtime(os.path.join(OUT_DIR, "manifest.json")) + 9 * 3600)
    print(
        f"保存済み（{OUT_DIR}、保存した時刻 {time.strftime('%Y-%m-%d %H:%M', _t)} JST）。作り直さずに、保存済みの数と例を出す"
        "（作り直すなら SYN_ID を変える）"
    )
else:
    run_step("step1.2")
    run_step("step1.3", apply_overrides(STEPS["step1.3"], {"SELECTED_INDEXES": []}))
    CHUNKS_DIR = globals()["CHUNKS_DIR"]  # 提出用ノートの [step1.3] が決める配布チャンクの置き場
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
# ## 人物（生年月日・職業）。syn_m2（= m1）と同じ判定

# %%
# [dt2.2 persons]
_PUNCT = re.compile(r"[\s「」『』（）()\[\]【】、。，．,.・:：;；!！?？\"'“”‘’〜~ー-]")


def norm(s):
    # 評価ノートの norm と同じ
    return _PUNCT.sub("", unicodedata.normalize("NFKC", s or "").lower())


def core_title(title):
    # 末尾の曖昧さ回避の括弧（「山田太郎 (俳優)」）を除いた名前。syn_data と同じ
    return re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", title).strip() or title


def parse_person(text):
    # 書き出しの「（…生年月日 - …）は、説明。」から (年, 月, 日, 職業) を取る。人物でなければ None（m1 と同じ）
    t = unicodedata.normalize("NFKC", text)
    i = t.find("は、")
    if i < 0 or i > HEAD_CHARS:
        return None
    m = BIRTH.search(t[:i])
    if not m:
        return None
    after = t[m.end() : i]
    if not re.match(r"\s*(?:[）)]|[0-9]{3,4}年)", after):
        return None
    y, mo, d = (int(x) for x in m.groups())
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return None
    clause = re.split(r"[、。]", t[i + 2 :], maxsplit=1)[0]
    clause = re.sub(r"[（(][^）)]*[）)]", "", clause).strip()
    clause = re.sub(r"(である|です)$", "", clause).split("の")[-1]
    occ = OCCUPATION_TAIL.search(clause)
    if not occ or not occ.group(1).endswith(PERSON_ROLE_SUFFIX):
        return None
    return y, mo, d, occ.group(1)


if not SAVED:
    _core_count = Counter(core_title(t) for t in LEAD)
    PERSONS = {}  # 記事名 → {cid, birth, occupation, name}
    for _t in sorted(LEAD):
        _p = parse_person(LEAD[_t][1])
        if _p is None:
            continue
        _name = core_title(_t)
        if _core_count[_name] > 1 or len(norm(_name)) < 2:
            continue
        PERSONS[_t] = {"cid": LEAD[_t][0], "birth": _p[:3], "occupation": _p[3], "name": _name}
    PERSON_BY_NAME = {p["name"]: t for t, p in PERSONS.items()}
    print(f"人物の記事 {len(PERSONS)}")

# %% [markdown]
# ## 本文での年月日の書き方（括弧の形）

# %%
# [dt2.3 dates]


def death_of(t):
    # 人物 t の亡くなった年: (答え, 当たった部分) か None。生年月日の直後のダッシュに続く日付だけ（m2c）
    text = unicodedata.normalize("NFKC", LEAD[t][1])
    i = text.find("は、")
    m = BIRTH.search(text[:i])
    d = DEATH.match(text, m.end() - 1, i) if m else None
    if d is None:
        return None
    y, mo, day = (int(x) for x in d.groups())
    if not (1 <= mo <= 12 and 1 <= day <= 31) or y < PERSONS[t]["birth"][0]:
        return None
    return f"{y}年", f"{y}年{mo}月{day}日"


def date_parts(text, m):
    # RAW_BIRTH・RAW_DEATH の当たりから、正解（括弧を除いた年月日）・年・本文での元の字・括弧の形を取る。
    # 数字は本文のまま（全角は半角にする。月日の 0 埋めはしない・0 を除かない）
    y, op, era, cl, mo, d = (m.group(k) for k in range(1, 7))
    y, mo, d = (unicodedata.normalize("NFKC", s) for s in (y, mo, d))
    return {
        "answer": f"{y}年{mo}月{d}日",
        "year": f"{y}年",
        "ymd": (int(y), int(mo), int(d)),
        "raw": text[
            m.start(1) : m.end(6) + 1
        ],  # 年から「日」まで（group 6 は日の数字。その直後の字が「日」）
        "style": "bracket" if op else "plain",
        "bracket": op + cl if op else None,
        "era": era if op else None,
    }


def person_dates(t):
    # 人物 t の生年月日と没年月日を、本文（NFKC にする前）の書き方のまま取る。
    # 返り値: ({"birth": 日付, "death": 日付 か None}, 没年月日を使わない理由 か None) / (None, 生年月日を使わない理由)。
    # 日付は syn_m2 の取り出し（parse_person の生年月日・death_of の没年月日）と同じ日付のときだけ使う
    text = LEAD[t][1]
    i = text.find("は、")
    m = RAW_BIRTH.search(text, 0, i) if i >= 0 else None
    if m is None:
        return None, "生年月日: 本文の書き方が読めない"
    birth = date_parts(text, m)
    if birth["ymd"] != tuple(PERSONS[t]["birth"]):
        return None, "生年月日: 人物の判定（parse_person）と日付が合わない"
    death, why = None, None
    dm = RAW_DEATH.match(text, m.end() - 1, i)
    old = death_of(t)
    if dm is not None:
        death = date_parts(text, dm)
        if old is None or old[1] != "{}年{}月{}日".format(*death["ymd"]):
            death, why = None, "没年月日: syn_m2 の取り出し（death_of）と合わない"
    elif old is not None:
        why = "没年月日: 本文の書き方が読めない"
    return {"birth": birth, "death": death}, why


def bracket_name(info):
    if info["bracket"] is None:
        return "括弧なし"
    return BRACKET_NAMES.get(info["bracket"], "その他")


if not SAVED:
    DATES, _why = {}, Counter()  # 人物の記事名 → {"birth": 日付, "death": 日付 か None}
    for _t in sorted(PERSONS):
        _d, _w = person_dates(_t)
        if _w is not None:
            _why[_w] += 1
        if _d is not None:
            DATES[_t] = _d
    print(f"年月日を読めた人物 {len(DATES)} / {len(PERSONS)}。読めなかった理由:", dict(_why))
    print("数えた表: 人物の生年月日・没年月日の、本文での書き方（括弧の形）ごとの人数")
    print("| 書き方 | 生年月日 | 没年月日 |")
    print("|---|---|---|")
    _cb = Counter(bracket_name(d["birth"]) for d in DATES.values())
    _cd = Counter(bracket_name(d["death"]) for d in DATES.values() if d["death"])
    for _k in ["全角（）", "半角()", "山括弧〈〉", "その他", "括弧なし"]:
        print(f"| {_k} | {_cb[_k]} | {_cd[_k]} |")

# %% [markdown]
# ## たどる形（X → 人物 Y）を集める。syn_m2 と同じ探し方（Y が人物になる 4 つ: 作品・家族・相方・師事）

# %%
# [dt3.1 bridges]


def artist_name(captured):
    # 「Y の 3 枚目」「Y のメジャー 2 枚目」→「Y」（後ろが数え方の語だけのとき。m2c）
    while (i := captured.rfind("の")) > 0 and ARTIST_TAIL.match(captured[i + 1 :]):
        captured = captured[:i]
    return captured


def find_person(captured):
    # 取り出した文字列そのもの、または「ひらがなの直後から末尾まで」が人物の名前になる最長のもの（m1 と同じ）。
    # 返り値: (記事名, 名前の直前の文字) / 見つからなければ (None, None)
    s = captured.strip()
    for k in range(len(s) - 1):
        if k and not re.match(r"[ぁ-ん]", s[k - 1]):
            continue
        t = PERSON_BY_NAME.get(s[k:])
        if t is not None:
            return t, (s[k - 1] if k else "")
    return None, None


def person_doubt(y, before, x):
    # 取った人物を使わない理由（使えるなら None）。syn_m2 1 回目の例 40 問の誤り 2 つ（2026-11-15）への対策:
    # - 名前の直前が「と」= 名前が並んでいる（「主演は広瀬すずと櫻井翔。」。LIST_MARK はひらがなで終わる名前の後の「と」を見ない）
    # - 記事名に区別の括弧がある人物（「HIRO (お笑い芸人)」）は、括弧の語が X の先頭チャンクにあるときだけ使う
    #   （「夫は EXILE の HIRO」を別人の記事に結び付けない。「父は岡田茂（東映社長…）」→「岡田茂 (東映)」は使う）
    if before == "と":
        return "複数の人の名前"
    if y != core_title(y):
        word = re.search(r"[（(]([^（）()]*)[)）]\s*$", y)
        if word is None or norm(word.group(1)) not in norm(LEAD[x][1]):
            return "同じ名前の別の人かもしれない"
    return None


def work_bridges():
    # 1. 作品 → 人物（1 つの作品から 1 つ。m1 と同じ探し方）
    out, why = [], Counter()
    for x in sorted(LEAD):
        if x in PERSONS:
            continue
        t = unicodedata.normalize("NFKC", LEAD[x][1])
        sents = [s for s in t.split("。") if s.strip()]
        first = sents[0] if sents else ""
        for rel, pat, np_, scope, need in WORK_PATTERNS:
            if need is not None and not need.search(first.strip()):
                continue
            m = pat.search(first + "。" if scope == "first" else "。".join(sents[:3]) + "。")
            if not m:
                continue
            cap = artist_name(m.group(1)) if rel == "歌手" else m.group(1)  # m2c
            if LIST_MARK.search(cap):
                why[f"作品・{rel}: 複数の人の名前"] += 1
                break
            y, before = find_person(cap)
            if y is None:
                why[f"作品・{rel}: 人物の記事でない"] += 1
                continue
            doubt = person_doubt(y, before, x)
            if doubt is not None:
                why[f"作品・{rel}: {doubt}"] += 1
                break
            out.append(
                {
                    "kind": "作品",
                    "rel": rel,
                    "x": x,
                    "y": y,
                    "np": np_.format(x=core_title(x)),
                    "hit": m.group(0),
                }
            )
            why[f"作品・{rel}"] += 1
            break
    return out, why


def family_bridges():
    # 2. 人物 → 家族（「父は俳優の Y。」）。同じ人物の記事に複数の家族があれば、それぞれ。
    # syn_m2 の family_bridges から変えた所: 別の関係の人の手前で切る KIN_CUT をいつも入れる（syn_m2 は m2d から入れている）。
    # 切る前に取っていた人の記録（FAMILY_CHANGED。m2c の問いを洗い出す用）はしない
    out, why = [], Counter()
    for x in sorted(PERSONS):
        t = unicodedata.normalize("NFKC", LEAD[x][1])
        for m in FAMILY.finditer(t):
            rel, seg = m.group(1), m.group(2)
            seg = re.sub(r"[（(][^）)]*[）)]", "", seg)
            seg = re.sub(r"(である|です|がいる|がいた|にあたる)$", "", seg.strip())
            cut = NEXT_KIN.split(seg, maxsplit=1)[0]
            if cut != seg:
                seg = re.sub(r"(である|です|がいる|がいた|にあたる)$", "", cut.strip())
                why[f"家族・{rel}: 別の関係の人の手前で切った"] += 1
            if LIST_MARK.search(seg):
                why[f"家族・{rel}: 複数の人の名前"] += 1
                continue
            y, before = find_person(seg)
            if y is None or y == x:
                why[f"家族・{rel}: 人物の記事でない"] += 1
                continue
            doubt = person_doubt(y, before, x)
            if doubt is not None:
                why[f"家族・{rel}: {doubt}"] += 1
                continue
            out.append(
                {
                    "kind": "家族",
                    "rel": rel,
                    "x": x,
                    "y": y,
                    "np": f"{PERSONS[x]['name']}の{rel}",
                    "hit": m.group(0),
                }
            )
            why[f"家族・{rel}"] += 1
    return out, why


def _clean_name(seg):
    # 「Y（説明）である」→「Y」
    seg = re.sub(r"[（(][^）)]*[）)]", "", seg)
    return re.sub(r"(である|であり|です|で)$", "", seg.strip())


def partner_bridges():
    # 4. 人物 → 相方（m2c）。「相方は Y。」が 1 つだけのとき
    out, why = [], Counter()
    for x in sorted(PERSONS):
        ms = list(PARTNER.finditer(unicodedata.normalize("NFKC", LEAD[x][1])))
        if not ms:
            continue
        if len(ms) > 1:
            why["相方: 相方が複数"] += 1
            continue
        seg = _clean_name(ms[0].group(1))
        if LIST_MARK.search(seg):
            why["相方: 複数の人の名前"] += 1
            continue
        y, before = find_person(seg)
        if y is None or y == x:
            why["相方: 人物の記事でない"] += 1
            continue
        doubt = person_doubt(y, before, x)
        if doubt is not None:
            why[f"相方: {doubt}"] += 1
            continue
        out.append(
            {
                "kind": "相方",
                "rel": "相方",
                "x": x,
                "y": y,
                "np": f"{PERSONS[x]['name']}の相方",
                "hit": ms[0].group(0),
            }
        )
        why["相方"] += 1
    return out, why


def mentor_bridges():
    # 5. 人物 → 師事した人（m2c）。「Y に師事」（「師事」が 1 つだけ）を先に見て、無ければ「師匠は Y。」（1 つだけ）
    out, why = [], Counter()
    for x in sorted(PERSONS):
        t = unicodedata.normalize("NFKC", LEAD[x][1])
        m, rel, seg = None, None, None
        if "師事" in t:
            if t.count("師事") > 1:
                why["師事・師事: 師事が複数"] += 1
                continue
            m = MENTOR.search(t)
            if m is None:
                continue
            rel, seg = "師事", m.group(1)
            # 「A、B に師事」= 名前が並んでいる。「〇〇卒業後、B に師事」は文の切れ目なので使う
            if m.start(1) and t[m.start(1) - 1] == "、":
                prev = re.split(r"[、。]", t[: m.start(1) - 1])[-1]
                if find_person(prev)[0] is not None or not CLAUSE_END.search(prev):
                    why["師事・師事: 複数の人の名前"] += 1
                    continue
        else:
            ms = list(MASTER.finditer(t))
            if not ms:
                continue
            if len(ms) > 1:
                why["師事・師匠: 師匠が複数"] += 1
                continue
            m, rel, seg = ms[0], "師匠", _clean_name(ms[0].group(1))
        if LIST_MARK.search(seg):
            why[f"師事・{rel}: 複数の人の名前"] += 1
            continue
        y, before = find_person(seg)
        if y is None or y == x:
            why[f"師事・{rel}: 人物の記事でない"] += 1
            continue
        doubt = "複数の人の名前" if before == "や" else person_doubt(y, before, x)
        if doubt is not None:
            why[f"師事・{rel}: {doubt}"] += 1
            continue
        out.append(
            {
                "kind": "師事",
                "rel": rel,
                "x": x,
                "y": y,
                "np": f"{PERSONS[x]['name']}{'が師事した人物' if rel == '師事' else 'の師匠'}",
                "hit": m.group(0),
            }
        )
        why[f"師事・{rel}"] += 1
    return out, why


if not SAVED:
    BRIDGES, _why = [], Counter()
    for _f in (work_bridges, family_bridges, partner_bridges, mentor_bridges):
        _b, _w = _f()
        BRIDGES += _b
        _why.update(_w)
    print(f"たどる形（X → 人物 Y） {len(BRIDGES)}:", dict(Counter(b["kind"] for b in BRIDGES)))
    for _k, _v in sorted(_why.items()):
        print(f"  {_k}: {_v}")

# %% [markdown]
# ## 手元評価に使う記事（ここに出る記事を含む問いは作らない）

# %%
# [dt3.2 held]


def titles_of(r):
    # 手元評価のファイルの問いが使う記事（m1 = gold_titles、s2 = title と 2 段なら bridge_title）
    if r.get("gold_titles"):
        return list(r["gold_titles"])
    return [t for t in (r.get("bridge_title"), r.get("title")) if t]


if not SAVED:
    # ファイルからは記事名だけを取る（問いの文は使わない・出さない）
    HELD, HELD_BY_FILE = set(), {}
    for _rel in HELD_FILES:
        _ts = set()
        with open(os.path.join(WORK_DIR, _rel), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    _ts.update(titles_of(json.loads(line)))
        HELD_BY_FILE[_rel] = len(_ts)
        HELD |= _ts
    _n_jem, _jem = 0, set()
    for _split in ("train", "dev"):
        with urllib.request.urlopen(JEMHOPQA_URL.format(split=_split)) as r:
            for _x in json.load(r):
                _gold = list(dict.fromkeys(d[0] for d in _x["derivations"]))
                if all(t in LEAD for t in _gold):  # 手元評価の 328 問（eval_jemhopqa と同じ規則）
                    _jem.update(_gold)
                    _n_jem += 1
    if _n_jem != JEM_EVAL_QUESTIONS:
        raise RuntimeError(
            f"JEMHopQA の手元評価の問いが {_n_jem} 問（{JEM_EVAL_QUESTIONS} のはず）"
        )
    HELD_BY_FILE["JEMHopQA の手元評価 328 問"] = len(_jem)
    HELD |= _jem
    print(f"使わない記事 {len(HELD)}（ファイルごとの記事の数: {HELD_BY_FILE}）")
    print(f"使わない記事のうち人物 {sum(t in PERSONS for t in HELD)}")

# %% [markdown]
# ## 問いを作る
#
# 候補を種類・側（答えの記事のハッシュ）・書き方（bracket / plain）ごとに並べ、乱数で混ぜてから、上限を守って数だけ取る。

# %%
# [dt3.3 questions]


def split_of(title):
    h = int(hashlib.sha1(f"syn-q2-split-v1:{title}".encode()).hexdigest(), 16)
    return "dev" if h % DEV_MOD == 0 else "train"


def candidates():
    # 候補: {kind, attr, y, info, bridge}。返り値: (候補, 作らなかった理由の数)
    out, why = [], Counter()
    for t in sorted(DATES):
        if t in HELD:
            why["1 段: 手元評価の記事"] += 1
            continue
        d = DATES[t]
        out.append(
            {"kind": "date1", "attr": "生年月日", "y": t, "info": d["birth"], "bridge": None}
        )
        if d["death"] is not None:
            out.append(
                {"kind": "date1", "attr": "没年月日", "y": t, "info": d["death"], "bridge": None}
            )
        out.append({"kind": "year1", "attr": "生年", "y": t, "info": d["birth"], "bridge": None})
    for b in BRIDGES:
        x, y = b["x"], b["y"]
        key = f"date2・{b['kind']}"
        if y not in DATES:
            why[f"{key}: Y の年月日が読めない"] += 1
        elif x in HELD or y in HELD:
            why[f"{key}: 手元評価の記事"] += 1
        elif split_of(x) != split_of(y):
            why[f"{key}: X と Y の側が違う"] += 1
        elif _core_count[core_title(x)] > 1:
            why[f"{key}: 同じ名前の記事がほかにもある"] += 1
        elif any(
            norm(s) in norm(LEAD[x][1])
            for s in (DATES[y]["birth"]["answer"], DATES[y]["birth"]["raw"])
        ):
            why[f"{key}: 答えが X の先頭チャンクにもある"] += 1
        else:
            out.append(
                {
                    "kind": "date2",
                    "attr": "生年月日",
                    "y": y,
                    "info": DATES[y]["birth"],
                    "bridge": b,
                }
            )
    for c in out:
        c["split"] = split_of(c["y"])
    return out, why


def make_row(c):
    # 候補 1 つから問いの行を作る。2 段の行の項目は syn_m2 の 2 段の行と同じ名前・同じ型（足した項目は後ろ）。
    # 1 段の行は syn_m2 の m2r（逆向きの 1 段の問い）の行と同じ。ただし bridge_chunk_id は書かない
    # （評価ノートの load_syn は bridge_chunk_id があると int() にするので、None を書くと止まる）
    kind, attr, y, info, b = c["kind"], c["attr"], c["y"], c["info"], c["bridge"]
    ycid = LEAD[y][0]
    xcid = LEAD[b["x"]][0] if b else None
    q_id = f"syn_{SYN_ID}_{ATTR_KEY[attr]}_" + (f"{xcid}_{ycid}" if b else f"{ycid}")
    tmpls = TEMPLATES[kind][attr]
    ti = random.Random(f"{SEED}:{q_id}").randrange(len(tmpls))
    question = tmpls[ti].format(np=b["np"]) if b else tmpls[ti].format(name=PERSONS[y]["name"])
    row = {
        "q_id": q_id,
        "type": "compositional" if b else "single",
        "kind": kind,
        "bridge_kind": b["kind"] if b else "1 段",
        "attr": attr,
        "question": question,
        "answer": info["year"] if kind == "year1" else info["answer"],
        "gold_titles": [b["x"], y] if b else [y],
        "gold_chunk_ids": [ycid],
        "answer_chunk_ids": [ycid],
        **({"bridge_chunk_id": xcid} if b else {}),
        "bridge_title": b["x"] if b else None,
        "title": y,
        # 「同じ種類の別の値」を探す正規表現は付けない（年月日の書き方を学ぶ問い。m2d と同じく None）
        "value_re": None,
        "value_group": None,
        "value_fmt": None,
        "hits": {"bridge": b["hit"] if b else None, "value": info["raw"]},
        "split": c["split"],
        # ここから足した項目
        "rel": b["rel"] if b else None,
        "date_style": info["style"],
        "bracket": info["bracket"],
        "raw_date": info["raw"],
        "era": info["era"],
        "template": ti,
    }
    return row


def row_doubt(row):
    # 問いを使わない理由（使えるなら None）: 問いに答えの字（年月日・年の数字）がある / 2 段の問いに Y の名前がある
    q = unicodedata.normalize("NFKC", row["question"])
    if norm(row["answer"]) in norm(q) or row["answer"].split("年")[0] in q:
        return "問いに答えの字がある"
    if row["bridge_title"] and norm(PERSONS[row["title"]]["name"]) in norm(q):
        return "問いに Y の名前がある"
    return None


def pick(kind, split, cands, per_y, per_x, qseen, why):
    # kind・split の問いを N_PER_KIND[split] 問まで選ぶ（bracket を先に、plain は PLAIN_SHARE の割合）
    n = N_PER_KIND[split]
    want = {"plain": round(n * PLAIN_SHARE)}
    want["bracket"] = n - want["plain"]
    got = {"bracket": [], "plain": []}
    for style in ("bracket", "plain"):
        if style == "plain" and len(got["bracket"]) < want["bracket"]:
            # 括弧入りが足りないときは、括弧なしも同じ割合になるまで減らす
            want["plain"] = min(
                want["plain"], round(len(got["bracket"]) * PLAIN_SHARE / (1 - PLAIN_SHARE))
            )
        pool = [
            c
            for c in cands
            if c["kind"] == kind and c["split"] == split and c["info"]["style"] == style
        ]
        random.Random(f"{SEED}:{kind}:{split}:{style}").shuffle(pool)
        for c in pool:
            if len(got[style]) >= want[style]:
                break
            key = f"{kind}: "
            if per_y[c["y"]] >= MAX_PER_Y:
                why[key + "同じ人物の問いが上限"] += 1
                continue
            if c["bridge"] and per_x[c["bridge"]["x"]] >= MAX_PER_X:
                why[key + "同じたどり始めの記事の問いが上限"] += 1
                continue
            row = make_row(c)
            doubt = row_doubt(row)
            # 同じ問いの文・同じ q_id は 1 つだけ（同じ X と Y が 2 つのたどり方 =「兄は Y」「相方は Y」でつながると q_id が同じになる。
            # syn_m2 の (X, Y, 問う値) の重なりの確かめと同じ役目）
            if doubt is None and (row["question"] in qseen or row["q_id"] in qseen):
                doubt = "同じ問い"
            if doubt is not None:
                why[key + doubt] += 1
                continue
            per_y[c["y"]] += 1
            if c["bridge"]:
                per_x[c["bridge"]["x"]] += 1
            qseen.update((row["question"], row["q_id"]))
            got[style].append(row)
    return got["bracket"] + got["plain"]


if not SAVED:
    _cands, _why = candidates()
    ROWS = {"train": [], "dev": []}
    _per_y, _per_x, _qseen = Counter(), Counter(), set()
    for _kind in KINDS:
        for _split in ("train", "dev"):
            ROWS[_split] += pick(_kind, _split, _cands, _per_y, _per_x, _qseen, _why)
    print("候補の数（種類 × 側 × 書き方）:")
    for _k, _v in sorted(
        Counter((c["kind"], c["split"], c["info"]["style"]) for c in _cands).items()
    ):
        print(f"  {'・'.join(_k)}: {_v}")
    print("作らなかった理由の数:")
    for _k, _v in sorted(_why.items()):
        print(f"  {_k}: {_v}")
    # 確かめ（違えば止まる）
    _all = ROWS["train"] + ROWS["dev"]
    if len({r["q_id"] for r in _all}) != len(_all):
        raise RuntimeError("q_id が重なっている")
    _titles = {s: {t for r in ROWS[s] for t in r["gold_titles"]} for s in ROWS}
    if _titles["train"] & _titles["dev"]:
        raise RuntimeError("train と dev で記事が重なっている")
    for _s, _rows in ROWS.items():
        for _r in _rows:
            if _r["split"] != _s or any(split_of(t) != _s for t in _r["gold_titles"]):
                raise RuntimeError(f"側をまたぐ問いがある: {_r['q_id']}")
            if set(_r["gold_titles"]) & HELD:
                raise RuntimeError(f"手元評価の記事を使った問いがある: {_r['q_id']}")
            if not ANSWER_FORM[_r["kind"]].fullmatch(_r["answer"]):
                raise RuntimeError(f"正解の形が違う（括弧が残っている？）: {_r['q_id']}")
    if max(Counter(r["title"] for r in _all).values(), default=0) > MAX_PER_Y:
        raise RuntimeError("同じ人物の問いが上限を超えている")

# %% [markdown]
# ## 保存する

# %%
# [dt4.1 save]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json_file(path, value):
    # manifest.json を書く（途中で切れても壊れた写しを残さない）
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def count_table(rows):
    # {"種類・問う値": {"bracket": n, "plain": n}}
    out = {}
    for r in rows:
        k = f"{r['kind']}・{r['attr']}"
        out.setdefault(k, {"bracket": 0, "plain": 0})[r["date_style"]] += 1
    return out


if not SAVED:
    write_jsonl(os.path.join(OUT_DIR, "train.jsonl"), ROWS["train"])
    write_jsonl(os.path.join(OUT_DIR, "dev.jsonl"), ROWS["dev"])
    # manifest は最後に書く（3 つそろっていることが「作り終えた」の印）
    write_json_file(
        os.path.join(OUT_DIR, "manifest.json"),
        {
            "syn_id": SYN_ID,
            "kind": "mechanical-date",
            "seed": SEED,
            "created_jst": time.strftime("%Y-%m-%d %H:%M", time.gmtime(time.time() + 9 * 3600)),
            "settings": {
                "n_per_kind": N_PER_KIND,
                "plain_share": PLAIN_SHARE,
                "kinds": KINDS,
                "max_per_y": MAX_PER_Y,
                "max_per_x": MAX_PER_X,
                "dev_mod": DEV_MOD,
                "split": "syn-q2-split-v1（syn_q2 と同じ。答えの記事 Y の側。X が反対の側の 2 段は使わない）",
                "templates": TEMPLATES,
                "held_files": HELD_FILES,
            },
            "patterns": {
                "birth": BIRTH.pattern,
                "death": DEATH.pattern,
                "raw_birth": RAW_BIRTH.pattern,
                "raw_death": RAW_DEATH.pattern,
                "work_patterns": [
                    (r, p.pattern, n, sc, c.pattern if c else None)
                    for r, p, n, sc, c in WORK_PATTERNS
                ],
                "family": FAMILY.pattern,
                "kin_cut": NEXT_KIN.pattern,
                "partner": PARTNER.pattern,
                "mentor": [MENTOR.pattern, MASTER.pattern, CLAUSE_END.pattern],
                "artist_tail": ARTIST_TAIL.pattern,
            },
            "held_titles": len(HELD),
            "held_by_file": HELD_BY_FILE,
            "counts": {
                "articles": len(LEAD),
                "persons": len(PERSONS),
                "persons_with_dates": len(DATES),
                "persons_held": sum(t in PERSONS for t in HELD),
                "birth_bracket": dict(Counter(bracket_name(d["birth"]) for d in DATES.values())),
                "death_bracket": dict(
                    Counter(bracket_name(d["death"]) for d in DATES.values() if d["death"])
                ),
                "bridges": dict(Counter(b["kind"] for b in BRIDGES)),
                "questions": {s: len(ROWS[s]) for s in ROWS},
                "by_kind": {s: count_table(ROWS[s]) for s in ROWS},
                "by_bracket": {s: dict(Counter(bracket_name(r) for r in ROWS[s])) for s in ROWS},
                "answer_articles": {s: len({r["title"] for r in ROWS[s]}) for s in ROWS},
                "bridge_articles": {
                    s: len({r["bridge_title"] for r in ROWS[s] if r["bridge_title"]}) for s in ROWS
                },
            },
        },
    )
    print(f"保存: {OUT_DIR}（train {len(ROWS['train'])} 問 / dev {len(ROWS['dev'])} 問）")

# %% [markdown]
# ## 数の表と、質の確かめの例（train 側だけ）
#
# 保存したファイルを読み直して出す（保存済みのときも同じ表が出る）。dev 側は数だけで、問いは出さない

# %%
# [dt4.2 show]
with open(os.path.join(OUT_DIR, "manifest.json"), encoding="utf-8") as f:
    MANIFEST = json.load(f)
SAVED_ROWS = {}
for _s in ("train", "dev"):
    with open(os.path.join(OUT_DIR, f"{_s}.jsonl"), encoding="utf-8") as f:
        SAVED_ROWS[_s] = [json.loads(line) for line in f if line.strip()]
_mc = MANIFEST["counts"]
print(
    f"\n人物の記事 {_mc['persons']}（年月日を読めた {_mc['persons_with_dates']}、手元評価の記事で使わない {_mc['persons_held']}）"
    f" / たどる形 {_mc['bridges']}"
)
print(
    "\n数えた表: 作った問いの数（種類・問う値 × 側 × 本文の書き方。bracket = 年と月日の間に括弧がある）"
)
print("| 種類・問う値 | train bracket | train plain | dev bracket | dev plain |")
print("|---|---|---|---|---|")
_tab = {s: count_table(SAVED_ROWS[s]) for s in SAVED_ROWS}
for _k in sorted(
    set(_tab["train"]) | set(_tab["dev"]), key=lambda k: (KINDS.index(k.split("・")[0]), k)
):
    _tr, _dv = _tab["train"].get(_k, {}), _tab["dev"].get(_k, {})
    print(
        f"| {_k} | {_tr.get('bracket', 0)} | {_tr.get('plain', 0)} | {_dv.get('bracket', 0)} | {_dv.get('plain', 0)} |"
    )
print(f"| 合計 | {len(SAVED_ROWS['train'])} 問 | | {len(SAVED_ROWS['dev'])} 問 | |")
print("\n数えた表: 作った問いの、本文での括弧の形ごとの数")
print("| 括弧の形 | train | dev |")
print("|---|---|---|")
_bt = {s: Counter(bracket_name(r) for r in SAVED_ROWS[s]) for s in SAVED_ROWS}
for _k in ["全角（）", "半角()", "山括弧〈〉", "その他", "括弧なし"]:
    print(f"| {_k} | {_bt['train'][_k]} | {_bt['dev'][_k]} |")
print("\n数えた表: 問いに使った記事の数")
print("| 側 | 答えの記事（人物） | たどり始めの記事（date2） |")
print("|---|---|---|")
for _s in ("train", "dev"):
    _ys = {r["title"] for r in SAVED_ROWS[_s]}
    _xs = {r["bridge_title"] for r in SAVED_ROWS[_s] if r["bridge_title"]}
    print(f"| {_s} | {len(_ys)} | {len(_xs)} |")

# 質の確かめ: train 側だけから N_EXAMPLES 問（種類を順に回して混ぜる。書き方は種類の中で乱数 = だいたい作った割合）
_groups = {}
for _r in SAVED_ROWS["train"]:
    _groups.setdefault(_r["kind"], []).append(_r)
_rng = random.Random(f"{SEED}:examples")
for _k in sorted(_groups):
    _rng.shuffle(_groups[_k])
_ex = []
while len(_ex) < min(N_EXAMPLES, len(SAVED_ROWS["train"])):
    for _k in sorted(_groups):
        if _groups[_k] and len(_ex) < N_EXAMPLES:
            _ex.append(_groups[_k].pop())
print(f"\n例 {len(_ex)} 問（train 側だけ。問い → 正解（本文での元の字 / 記事））:")
for _r in _ex:
    _path = f"{_r['bridge_title']} → {_r['title']}" if _r["bridge_title"] else _r["title"]
    print(
        f"- [{_r['kind']}・{_r['attr']}・{_r['date_style']}] {_r['question']} → {_r['answer']}"
        f"（本文: {_r['raw_date']!r} / 記事: {_path}）"
    )
print("\nSYN_DATE DONE", SYN_ID)
