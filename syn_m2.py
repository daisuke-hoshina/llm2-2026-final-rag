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
# # 「誰の事実か」を追う 2 段の問いを配布チャンクから機械的に作る（m2、回答モデルの DPO 用）
#
# batch060 / an_jem_batch060（2026-11-15）: 回答モデル 866bf9eb は、要る資料が 1〜2 位にあっても 2 段の問いの約半分を外す。
# いちばん多い外し方は、3〜10 位にある別の人・会社の同じ種類の値（別の人の血液型・別の会社の創業者）を写すこと。
# ここでは、その外し方を学習で直すための 2 段の問いを、**LLM を使わず**に作る（m1 の syn_mech と同じ作り方を広げる。m1 は変えない）。
#
# たどる形（記事の先頭チャンクから取る）:
# 1. 作品 → 人物: 作者・監督・脚本・歌手・作詞・作曲（m1 と同じ形）と、主演・原作（足した形）
# 2. 人物 → 家族: 「父は俳優の Y。」「夫は映画監督の Y。」など（Y は人物の記事があるもの）
# 3. 人物 → 所属事務所: 「東宝芸能所属。」（事務所の記事があるもの）
# 4. 人物 → 相方: 「相方は Y。」（m2c で足した）
# 5. 人物 → 師事した人: 「Y に師事。」「師匠は Y。」（m2c で足した。師事した人が 1 人と読めるものだけ）
# 6. 会社 → 親会社: 「Y の完全子会社。」「親会社は Y。」（m2c で足した。会社の記事どうし）
# 7. 歌 → グループ: 「は、Y の 3 枚目のシングル。」/ 人物 → グループ: 「Y のボーカリスト。」「お笑いコンビ「Y」のボケ担当。」
#    （m2c で足した。Y = バンド・グループ・ユニット・コンビなどの記事。今のメンバーと読める形で、グループが 1 つだけのとき）
#
# 最後に問う値: 人物 = 生まれた年・出身地・所属事務所・血液型・身長・亡くなった年（後ろの 3 つは m2c で足した）/
# 事務所・会社 = 本社の所在地・設立年 / グループ = 結成された年・所属事務所（m2c で足した）。
# 問いの例: 「長澤まさみの父は何年生まれですか？」「『X』の監督の出身地はどこですか？」「長澤まさみが所属する事務所の本社はどこにありますか？」
# 「X の相方の血液型は何型ですか？」「X が師事した人物は何年に亡くなりましたか？」「X の親会社の本社はどこにありますか？」
# 「「X」を発表したバンドは何年に結成されましたか？」「X がメンバーのコンビは何年に結成されましたか？」
#
# m2c（2026-11-15 合意）: m2b（run028 で本番 +13 刻み）は組の 7 割が「家族の生年・出身地」だった → たどり方と問う値の種類を足す。
# 上限・SEED・使わない記事など、ほかの規則は m2b と同じ
#
# m2d（2026-11-16 合意）: **名前を答える 2 段の問いだけ**を作る（`SYN_ID = "m2d"`）。上のたどり方を 2 つつなぐ:
# 「『X』の監督の妻は誰ですか？」（作品 → 人物 → 家族）、「X の相方がメンバーのコンビは何ですか？」。答えは Z の名前、
# 答えの資料は Y（監督）の先頭チャンク。値を問う問い（m2c）は syn/m2c に残っているので、ここでは作らない
#
# m2r（2026-11-16 合意）: **逆向きの 1 段の問い**を作る（`SYN_ID = "m2r"`）。m2b・m2c の 2 段の問い（X → Y、問う値）ごとに、
# X と Y が人物なら「<その人の名前>は何年生まれですか？」のように、その人自身の同じ値を問う。答えの資料 = その人の先頭チャンク。
# 使い道は 2 つ: (1) 回答モデルの DPO で、2 段の組（2 位の答えが 1 位の値に勝つ）と対にする組（1 位の値が正しい）を作る
# (2) 2 段の問いの判定器を作り直すときの、1 段の例。たどり方は新しく探さない（親の問いを読むだけ）。
# 最後に、作る途中で数えるもの: sft_data の m2c の資料 10 件（BRIDGE を全問にかけた並び）で、答えのチャンクが入らなかった問いが
# どこで落ちているか（検索はやり直さない。保存済みのシャードを読むだけ）
#
# - 生年月日の全体は問わない（資料の書き方「1992年〈平成4年〉8月20日」を写すかどうかの学習になるため）
# - 手元評価に使う記事（JEMHopQA の手元評価 328 問の正解記事、syn s2 の dev / dev_rest）を含む問いは作らない。
#   m2 は m1 の dev / dev_rest も除いていた → m2b で外した（m1 の dev は m2 の判断に使わない。組が 100 で足りなかったため。2026-11-15 合意）
# - 資料 10 件を付けて「同じ種類の別の値が資料にある問いだけ残す」のは sft_data（`SFT_DATA_ID = "m2"`）。
#   そのために、値を探す正規表現（`value_re`）を問いごとに保存する
#
# ## 使い方
#
# 1. ランタイムのタイプ: **CPU でよい**（GPU は使わない）、ランタイムのバージョン **2026.07**
# 2. **Ctrl+F9**。最後のセルに `SYN_M2 DONE` が出たら終わり。ノートをダウンロードして渡す
#
# ## ルール上の注意
#
# - 合成データは「配布チャンクからの機械的作成」（ルール）。LLM は使わない
# - コンペの質問ファイルは読み込まない（提出用ノートの `[step2.1]` は実行しない）
# - データの処理はすべてこの Colab 上で行う（ルール 6.2）。実行するのは本人

# %%
# [m2_0.1 setup]
import glob
import json
import os
import random
import re
import time
import unicodedata
import urllib.request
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


LOG_PATH = "/content/syn_m2_steps.log"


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
# [m2_1.1 config]
# 保存先 WORK_DIR/syn/<SYN_ID>/train.jsonl。作り直すときは変える。
# m2 = 1 回目（組 100）。m2b = m1 の dev / dev_rest の記事を除くのをやめた版（ほかの規則・SEED は m2 と同じ）。
# m2c = m2b にたどり方（相方・師事・親会社）と問う値（血液型・身長・没年）を足した版（ほかの規則・SEED は m2b と同じ）
# m2d（2026-11-16 合意）= 名前を答える 2 段の問いだけ（m2c の問いは syn/m2c にそのまま残す。上限・SEED・使わない記事は同じ）。
# m2c までの問いは答えが年・場所・事務所・血液型・身長で、名前を答える問いが無い。確かめ済みのたどり方を 2 つつなぐ:
# X → Y（Y は人物。作品・家族・相方・師事）と Y → Z（家族・相方・師事した人 = 人物 / メンバーになっているグループ）。
# 問い「『X』の監督の妻は誰ですか？」、答え = Z の名前（Y の先頭チャンクに書いてある字）、答えの資料 = Y の先頭チャンク
# m2r（2026-11-16 合意）= 逆向きの 1 段の問い。m2b・m2c の 2 段の問いに出てくる人物（X・Y）について、親の問いと同じ値を
# その人自身に問う（「関根麻里の父は何年生まれですか？」に対して「関根麻里は何年生まれですか？」「関根勤は何年生まれですか？」）。
# m2b の組は答えの資料が 2 位のものが 85% で、1 段の問いで 2 位の資料から答える癖が少し出た（s2 で根拠に 1 位を選ぶ割合 0.955 → 0.926）。
# 同じ資料の並びで 1 位の値が正しい組を対にして、「並びではなく問いの言葉で決める」ように教える
SYN_ID = "m2r"
CHAIN = SYN_ID in {"m2d"}  # True: 名前を答える問いだけを作る（値を問う問いは作らない）
REVERSE = SYN_ID in {
    "m2r"
}  # True: 逆向きの 1 段の問いだけを作る（親の 2 段の問いを読む。たどり方は使わない）
# 親の 2 段の問い（WORK_DIR からの相対パス）。無いファイルがあれば止まる
REVERSE_PARENTS = ["syn/m2b/train.jsonl", "syn/m2c/train.jsonl"]
# 作る途中で数える: この sft_data の保存先（WORK_DIR/sft/<名前>/shard_*.jsonl）の 2 段の問いで、答えのチャンクが資料 10 件に
# 入らなかった問いの落ち方。BRIDGE が記事名を探すのは最終の並びの上位 3 件（置いた 1 件を除く）なので、上位 LOSS_TOP 件の本文を見る
LOSS_SFT_IDS = ["m2c"]
LOSS_TOP = 4
# 名前を答える問いのテンプレート（2 つ目のたどり方ごと。np = 1 つ目のたどり方の名詞句「『X』の監督」）
NAME_Q = {
    "家族": "{np}の{rel}は誰ですか？",
    "相方": "{np}の相方は誰ですか？",
    "師事": "{np}が師事した人物は誰ですか？",
    "師匠": "{np}の師匠は誰ですか？",
    "メンバー": "{np}がメンバーの{type}は何ですか？",
}
# 家族 → 家族とつなぐとき、たどり始めの X 自身も答えに当てはまりうる組み合わせ（「X の兄の弟」「X の父の息子」「X の妻の夫」）は作らない
_SIBLING = ("兄", "姉", "弟", "妹")
SELF_MATCH = {
    **{r: ("息子", "娘") for r in ("父", "母")},
    **{r: _SIBLING for r in _SIBLING},
    "夫": ("妻",),
    "妻": ("夫",),
}
SEED = 20261115
# 人物の判定（m1 の syn_mech と同じ）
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
# 家族の文の途中で別の関係の人の話に移るところ（「弟は A、甥に B がいる」「兄は A、姉に B がいる」「妻は A、元妻は B」）。
# FAMILY は「、父は」の形でしか文を切らないので、後ろの人（B）を取ってしまう（syn_m2d 1 回目の例 38 問の誤り 1 つ:
# 「弟は同じく元騎手の福永洋一、甥に福永祐一(洋一の息子)がいる」から福永祐一を弟として取った）。
# 「、」の直後（3 字まで空けて = 元・義・母方の）に家族を表す語 + 助詞が来たら、その手前までを見る（KIN_CUT）。
# m2・m2b・m2c は作ったときのまま（切らない）にして、同じ問いを作り直せるようにする
KIN_CUT = SYN_ID not in {"m2", "m2b", "m2c"}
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
# 3. 人物 → 所属事務所。事務所 = 最初の文にこの語がある記事（人物でないもの）
AGENCY = re.compile(r"(芸能事務所|芸能プロダクション|プロダクション|事務所|マネジメント会社)")
# 4. 人物 → 相方（m2c）。「相方は Y。」が先頭チャンクに 1 つだけのとき（「元相方は」は前の字が区切りでないので取らない）
PARTNER = re.compile(r"(?:^|(?<=[。、\s]))相方は、?([^。、]{1,40}?)(?=。|、|$)")
# 5. 人物 → 師事した人（m2c）。「Y に師事」は「師事」が先頭チャンクに 1 つだけのとき / 「師匠は Y。」も 1 つだけのとき
MENTOR = re.compile(NAME + r"に師事")
MASTER = re.compile(r"(?:^|(?<=[。、\s]))師匠は、?([^。、]{1,40}?)(?=。|、|$)")
# 「〇〇卒業後、Y に師事」の「、」の前がこの字で終わっていれば文の切れ目（名前の並びでない）とみる
# （「ピアノを A に、作曲を B に師事」の「に」、「と」「や」で終わるものは並びとみる。syn_m2c 2 回目の後で足した）
CLAUSE_END = re.compile(r"(?![にとや])[ぁ-ん後年月日時頃際中]$")
# 会社・グループの名前の前に付く語の終わり（助詞・動詞の終わり）。ひらがな全部では切らない:
# syn_m2c 2 回目で「さくらインターネットの完全子会社」を「さくら」+「インターネット」と切り、別の会社「インターネット (企業)」に結び付けた
NAME_BEFORE = re.compile(r"(?:[のはがでにをてたるもとや]|から)$")
# 事務所・会社・グループの値（本社の所在地・設立年・結成年）を使わない文の印
ORG_DOUBT = re.compile(r"前身|母体")
# 6. 会社 → 親会社（m2c）。たどり始めの会社 X = 最初の文が会社を表す語で終わる記事、親会社 Y = 最初の文に会社の語がある記事。
# 今の親会社と読める形だけ（「子会社であった」「子会社として設立」「子会社となった」は取らない）。
# 「A の子会社である B の完全子会社」（親会社は B）を避けるため、最初の 3 文に「子会社」（「親会社」）が 1 つだけのとき
COMPANY_TAIL = re.compile(r"(会社|企業|メーカー|銀行|事業者|出版社|新聞社|放送局)(である|です)?$")
COMPANY_WORD = re.compile(r"(株式会社|会社|企業|メーカー|銀行|グループ)")
_NOW = r"(?=。|、|である|であり|で、|$)"
PARENT_PATTERNS = [
    ("子会社", re.compile(NAME + r"の(?:完全|連結|100%)?子会社" + _NOW)),
    ("親会社", re.compile(r"親会社は" + NAME + _NOW)),
]
# 7. 歌・人物 → グループ（m2c。2026-11-15 合意「グループも足す」= 1 回目で相方 7・血液型 22・身長 19・親会社 20 問と少なかったため）。
# グループ = 人物でなく、最初の文がこの語で終わる記事（「企業グループ」「民族グループ」は取らない = 「グループ」は前の語を限る）
GROUP_TAIL = re.compile(
    r"((?:アイドル|音楽|ボーカル|ヴォーカル|コーラス|ダンス|ロック|ポップス?|ヒップホップ|フォーク|ガールズ|ボーイズ|お笑い|コント|"
    r"パフォーマンス|男性|女性|人組)グループ|バンド|ユニット|デュオ|コンビ|トリオ)(である|です)?$"
)
# 「お笑いコンビかまいたち」「ロックバンド・スピッツ」の前の語（ここで切った後ろをグループの名前とみる）
GROUP_TYPE = re.compile(r"(?:コンビ|バンド|グループ|ユニット|トリオ|デュオ)[・「『]?")
# 人物 → グループ。「Y のメンバー。」「Y のボーカル・ギター担当」など、今のメンバーと読める形だけ
# （「Y の元メンバー」「Y のメンバーだった」は取らない。家族・相方の文（「弟は Y のドラマーである Z」）は見ない）
_ROLE = (
    "メンバー|ボーカリスト|ボーカル|ヴォーカリスト|ヴォーカル|ギタリスト|ギター|ベーシスト|ベース|ドラマー|ドラムス|ドラム|"
    "キーボーディスト|キーボード|リーダー|ボケ|ツッコミ"
)
MEMBER = re.compile(NAME + r"[」』]?の(?:" + _ROLE + r")(?=。|、|・|である|であり|で、|担当|兼|$)")
# 最後に問う値。re = 値を探す正規表現（group 番目が値、fmt で答えの形にする）。sft_data が同じ正規表現で
# 「資料のほかのチャンクにある、同じ種類の別の値」を探す。q = 問いのテンプレート（np = たどる名詞句）
_VAL = r"[^\s、。の「」『』（）()〈〉【】]"
_PLACE = r"[都道府県市区町村郡州国]"
# 場所の前に付いた語を値に入れない（m2c。syn_m2c 1 回目の例 40 問に「は東京都港区」が 1 つあった = 「〇〇は東京都港区に本社を置く」）:
# 都道府県名が途中にあればそこから（「女優で東京都出身」→「東京都」）、無ければ助詞「は」「で」の直後から取る。
# 「東京都府中市」の中の「京都府」は都道府県名とみない
_PREF = (
    "北海道|青森県|岩手県|宮城県|秋田県|山形県|福島県|茨城県|栃木県|群馬県|埼玉県|千葉県|東京都|神奈川県|"
    "新潟県|富山県|石川県|福井県|山梨県|長野県|岐阜県|静岡県|愛知県|三重県|滋賀県|(?<!東)京都府|大阪府|兵庫県|"
    "奈良県|和歌山県|鳥取県|島根県|岡山県|広島県|山口県|徳島県|香川県|愛媛県|高知県|福岡県|佐賀県|長崎県|"
    "熊本県|大分県|宮崎県|鹿児島県|沖縄県"
)
_SKIP = rf"(?:{_VAL}{{0,20}}(?:(?={_PREF})|(?<=[はで])(?=[^ぁ-ん])))?"
ATTRS = {
    "生年": {
        "key": "birth",
        "of": "person",
        "re": BIRTH.pattern,
        "group": 1,
        "fmt": "{}年",
        "q": "{np}は何年生まれですか？",
    },
    "出身地": {
        "key": "origin",
        "of": "person",
        "re": rf"{_SKIP}({_VAL}{{1,20}}?{_PLACE})出身(?=[。、の])",
        "group": 1,
        "fmt": "{}",
        "q": "{np}の出身地はどこですか？",
    },
    "所属事務所": {
        "key": "agency",
        "of": "person",
        "re": rf"({_VAL}{{2,25}}?)所属(?=[。、])",
        "group": 1,
        "fmt": "{}",
        "q": "{np}が所属している事務所はどこですか？",
    },
    # m2c で足した値。身長は「cm」と書いてある資料だけ（「センチ」を cm に直した答えは資料の字と合わない）。
    # 血液型の「B型」は「AB型」の一部なので、dpo_sample の正誤は型を取り出して比べる
    "血液型": {
        "key": "blood",
        "of": "person",
        "re": r"血液型(?:は|:)?\s*(AB|[ABO])型",
        "group": 1,
        "fmt": "{}型",
        "q": "{np}の血液型は何型ですか？",
    },
    "身長": {
        "key": "height",
        "of": "person",
        "re": r"身長(?:は|:)?\s*([0-9]{3}(?:\.[0-9])?)\s*cm",
        "group": 1,
        "fmt": "{}cm",
        "q": "{np}の身長は何cmですか？",
    },
    "没年": {
        "key": "death",
        "of": "person",
        "re": DEATH.pattern,
        "group": 1,
        "fmt": "{}年",
        "q": "{np}は何年に亡くなりましたか？",
    },
    # グループの結成された年（m2c）。「結成」が 2 つ以上ある・「前身」「母体」の文にあるものは使わない（formed_of）
    "結成年": {
        "key": "formed",
        "of": "group",
        "re": r"([0-9]{4})年(?:[（(〈][^）)〉]{0,12}[）)〉])?(?:[0-9]{1,2}月(?:[0-9]{1,2}日)?)?に?結成",
        "group": 1,
        "fmt": "{}年",
        "q": "{np}は何年に結成されましたか？",
    },
    "本社所在地": {
        "key": "hq",
        "of": "agency",
        "re": rf"{_SKIP}({_VAL}{{1,20}}?{_PLACE})に本社を(?:置|構)",
        "group": 1,
        "fmt": "{}",
        "q": "{np}の本社はどこにありますか？",
    },
    "設立年": {
        "key": "founded",
        "of": "agency",
        "re": r"([0-9]{4})年(?:[（(〈][^）)〉]{0,12}[）)〉])?(?:[0-9]{1,2}月(?:[0-9]{1,2}日)?)?に?(?:設立|創業|創立)",
        "group": 1,
        "fmt": "{}年",
        "q": "{np}は何年に設立されましたか？",
    },
}
VALUE_SENTENCES = 5  # 値を探す範囲（先頭チャンクの最初の 5 文。家族の文は除く）
MAX_PER_Y = 3  # 同じ答えの記事 Y の問いの上限（多作な作者・大きな事務所に偏らない）
MAX_PER_X = 3  # 同じたどり始めの記事 X の問いの上限
# 名前が並んでいる印（「および」「及び」、ひらがな以外に挟まれた「と」）。m1 と同じ
LIST_MARK = re.compile(r"および|及び|並びに|[^ぁ-ん]と[^ぁ-ん]")
# 手元評価に使う記事（ここに出る記事を含む問いは作らない）。WORK_DIR からの相対パス
HELD_FILES = [
    "syn/s2/dev.jsonl",
    "syn/s2/dev_rest.jsonl",
]  # m2 は "syn/m1/dev.jsonl"・"syn/m1/dev_rest.jsonl" も除いていた（m2b で外した）
JEMHOPQA_URL = (
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/fed5024f4f39f02727e699cb7ccb67935a779a5a"
    "/corpus_ver1.2/{split}_ver1.2.json"
)
JEM_EVAL_QUESTIONS = 328  # 手元評価の問いの数（eval_jemhopqa と同じ規則で数えて一致を確かめる）
N_EXAMPLES = 40  # 質の確かめに出す例の数

# %% [markdown]
# ## 記事の先頭チャンクを集める
#
# 提出用ノートの `[step1.1]`（設定）と `[step1.3]`（配布データの取得）だけを実行する。検索のインデックス・質問は取らない。

# %%
# [m2_2.1 leads]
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
# ## 人物（生年月日・職業）。m1 と同じ判定

# %%
# [m2_2.2 persons]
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
# ## 事務所（本社の所在地・設立年）と、値の取り出し

# %%
# [m2_2.3 agencies]
ATTR_RE = {a: re.compile(s["re"]) for a, s in ATTRS.items()}
# m2c: 相方・師匠の文（「相方は Y で大阪府出身」）も、本人の値を探す文から除く
_FAMILY_SENT = re.compile(rf"(?:^|[。、\s])(?:{_FAM}|相方|師匠)は")


def value_sentences(text):
    # 値を探す文: 先頭チャンクの最初の VALUE_SENTENCES 文のうち、家族・相方・師匠の文（「父は…」）でないもの
    t = unicodedata.normalize("NFKC", text)
    sents = [s for s in t.split("。") if s.strip()][:VALUE_SENTENCES]
    return [s for s in sents if not _FAMILY_SENT.search(s)]


def find_value(attr, text):
    # 先頭チャンクから値を 1 つ取る: (答え, 当たった部分) か None
    for s in value_sentences(text):
        m = ATTR_RE[attr].search(s + "。")
        if m:
            return ATTRS[attr]["fmt"].format(m.group(ATTRS[attr]["group"])), m.group(0)
    return None


def find_org_value(attr, text):
    # 事務所・会社・グループの値（本社の所在地・設立年・結成年）: (答え, 当たった部分) か None（m2c）。
    # 先頭チャンクは「概要」「歴史」の節に入ることがあり、別の会社の話の値を取ってしまう（syn_m2c 2 回目の親会社の設立年 8 問のうち 6 問:
    # 「初代・KADOKAWA は、1954 年に設立された…」「1930 年設立の富山電気鉄道を母体に」「その前身は 1966 年 8 月設立の」「1916 年創業」）。
    # 最初に当たった文が「前身」「母体」を含む、または最初の文でなく値の前に「は」がある（別の主語）ときは使わない。
    # 設立年は「設立」と書いてあるものだけ（「創業」「創立」の年は「何年に設立」の答えにしない）
    t = unicodedata.normalize("NFKC", text)
    first = next((x for x in t.split("。") if x.strip()), "")
    g = ATTRS[attr]["group"]
    for sent in value_sentences(text):
        for m in ATTR_RE[attr].finditer(sent + "。"):
            if attr == "設立年" and not m.group(0).endswith("設立"):
                continue
            if ORG_DOUBT.search(sent) or (sent != first and "は" in sent[: m.start(g)]):
                return None
            return ATTRS[attr]["fmt"].format(m.group(g)), m.group(0)
    return None


def first_sentence(text):
    return unicodedata.normalize("NFKC", text).split("。", 1)[0]


TITLE_BY_CORE = {}  # 末尾の括弧を除いた名前 → 記事名（同じ名前の記事が 1 つだけのもの）
for _t in LEAD:
    if _core_count[core_title(_t)] == 1:
        TITLE_BY_CORE[core_title(_t)] = _t
AGENCIES = {}  # 記事名 → {cid, name, 本社所在地, 設立年}
for _t in sorted(LEAD):
    if _t in PERSONS or _core_count[core_title(_t)] > 1:
        continue
    if not AGENCY.search(first_sentence(LEAD[_t][1])):
        continue
    AGENCIES[_t] = {"cid": LEAD[_t][0], "name": core_title(_t)}
    for _a in ("本社所在地", "設立年"):
        AGENCIES[_t][_a] = find_org_value(_a, LEAD[_t][1])
print(
    f"事務所の記事 {len(AGENCIES)}（本社の所在地あり {sum(a['本社所在地'] is not None for a in AGENCIES.values())}"
    f" / 設立年あり {sum(a['設立年'] is not None for a in AGENCIES.values())}）"
)


# 会社（m2c。親会社をたどる先）: 人物でなく、同じ名前の記事がほかに無く、最初の文に会社の語がある記事
COMPANIES = {}  # 記事名 → {cid, name, 本社所在地, 設立年}
for _t in sorted(LEAD):
    if _t in PERSONS or _core_count[core_title(_t)] > 1:
        continue
    if not COMPANY_WORD.search(first_sentence(LEAD[_t][1])):
        continue
    COMPANIES[_t] = {"cid": LEAD[_t][0], "name": core_title(_t)}
    for _a in ("本社所在地", "設立年"):
        COMPANIES[_t][_a] = find_org_value(_a, LEAD[_t][1])
_KK = re.compile(r"^株式会社|株式会社$")
COMPANY_BY_NAME = {_KK.sub("", c["name"]): t for t, c in COMPANIES.items()}
print(
    f"会社の記事 {len(COMPANIES)}（本社の所在地あり {sum(c['本社所在地'] is not None for c in COMPANIES.values())}"
    f" / 設立年あり {sum(c['設立年'] is not None for c in COMPANIES.values())}）"
)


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


def agency_of(text):
    # 人物の先頭チャンクの「〇〇所属」が事務所の記事を指すとき: (事務所の記事名, 答え, 当たった部分)
    v = find_value("所属事務所", text)
    if v is None:
        return None
    t = TITLE_BY_CORE.get(v[0])
    return (t, *v) if t in AGENCIES else None


def person_values(t):
    # 人物 Y の値: {属性: (答え, 当たった部分)}
    p, text = PERSONS[t], LEAD[t][1]
    out = {"生年": (f"{p['birth'][0]}年", f"{p['birth'][0]}年{p['birth'][1]}月{p['birth'][2]}日")}
    v = find_value("出身地", text)
    if v is not None:
        out["出身地"] = v
    a = agency_of(text)
    if a is not None:
        out["所属事務所"] = a[1:]
    for attr in ("血液型", "身長"):  # m2c
        v = find_value(attr, text)
        if v is not None:
            out[attr] = v
    d = death_of(t)
    if d is not None:
        out["没年"] = d
    return out


_pv = Counter(k for t in PERSONS for k in person_values(t))
print("人物の値が取れた数:", dict(_pv))


def formed_of(text):
    # グループの結成された年: (答え, 当たった部分) か None。値を探す文に「結成」が 1 つだけで、その文に「前身」「母体」が無いとき
    # （「2001 年に結成された A を前身とする」「1990 年に解散、2005 年に再結成」を取らない）
    sents = value_sentences(text)
    if sum(x.count("結成") for x in sents) != 1:
        return None
    if re.search(r"前身|母体", next(x for x in sents if "結成" in x)):
        return None
    return find_org_value("結成年", text)


# グループ（m2c）: 人物でなく、同じ名前の記事がほかに無く、最初の文（末尾の括弧は除く）がグループを表す語で終わる記事
GROUPS = {}  # 記事名 → {cid, name, type, 結成年, 所属事務所}
for _t in sorted(LEAD):
    if _t in PERSONS or _core_count[core_title(_t)] > 1:
        continue
    _m = GROUP_TAIL.search(re.sub(r"[（(][^）)]*[）)]$", "", first_sentence(LEAD[_t][1]).strip()))
    if not _m:
        continue
    _a = agency_of(LEAD[_t][1])
    GROUPS[_t] = {
        "cid": LEAD[_t][0],
        "name": core_title(_t),
        "type": "グループ" if _m.group(1).endswith("グループ") else _m.group(1),
        "結成年": formed_of(LEAD[_t][1]),
        "所属事務所": _a[1:] if _a is not None else None,
    }
GROUP_BY_NAME = {g["name"]: t for t, g in GROUPS.items()}
print(
    f"グループの記事 {len(GROUPS)} {dict(Counter(g['type'] for g in GROUPS.values()))}"
    f"（結成された年あり {sum(g['結成年'] is not None for g in GROUPS.values())}"
    f" / 所属事務所あり {sum(g['所属事務所'] is not None for g in GROUPS.values())}）"
)

# %% [markdown]
# ## たどる形（X → Y）を集める

# %%
# [m2_3.1 bridges]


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
    # 2. 人物 → 家族（「父は俳優の Y。」）。同じ人物の記事に複数の家族があれば、それぞれ
    out, why = [], Counter()
    for x in sorted(PERSONS):
        t = unicodedata.normalize("NFKC", LEAD[x][1])
        for m in FAMILY.finditer(t):
            rel, seg = m.group(1), m.group(2)
            seg = re.sub(r"[（(][^）)]*[）)]", "", seg)
            seg = re.sub(r"(である|です|がいる|がいた|にあたる)$", "", seg.strip())
            cut = NEXT_KIN.split(seg, maxsplit=1)[0] if KIN_CUT else seg
            if cut != seg:
                # 別の関係の人の手前で切る。切る前に取っていた人が変わる・消えるたどり方は FAMILY_CHANGED に残す
                # （m2c までの問いのうち、正解が別の人の値になっているものを洗い出すため）
                old_y = None if LIST_MARK.search(seg) else find_person(seg)[0]
                seg = re.sub(r"(である|です|がいる|がいた|にあたる)$", "", cut.strip())
                new_y = None if LIST_MARK.search(seg) else find_person(seg)[0]
                if old_y is not None and old_y != x and old_y != new_y:
                    FAMILY_CHANGED.append(
                        {"x": x, "rel": rel, "old_y": old_y, "new_y": new_y, "hit": m.group(0)}
                    )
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


def agency_bridges():
    # 3. 人物 → 所属事務所（事務所の記事があるもの）
    out, why = [], Counter()
    for x in sorted(PERSONS):
        a = agency_of(LEAD[x][1])
        if a is None:
            continue
        out.append(
            {
                "kind": "事務所",
                "rel": "所属事務所",
                "x": x,
                "y": a[0],
                "np": f"{PERSONS[x]['name']}が所属する事務所",
                "hit": a[2],
            }
        )
        why["事務所"] += 1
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


def find_company(captured):
    # 取り出した文字列そのもの、または「助詞・動詞の終わり（NAME_BEFORE）の直後から末尾まで」が会社の名前になる最長のもの
    # （前後の「株式会社」は除いて比べる）。
    # 返り値: (記事名, 名前の直前の文字) / 見つからなければ (None, None)
    s = _clean_name(captured)
    for k in range(len(s) - 1):
        if k and not NAME_BEFORE.search(s[:k]):
            continue
        t = COMPANY_BY_NAME.get(_KK.sub("", s[k:]))
        if t is not None:
            return t, (s[k - 1] if k else "")
    return None, None


def parent_bridges():
    # 6. 会社 → 親会社（m2c）。X = 最初の文が会社を表す語で終わる記事。最初の 3 文から 1 つ
    out, why = [], Counter()
    for x in sorted(LEAD):
        if x in PERSONS:
            continue
        t = unicodedata.normalize("NFKC", LEAD[x][1])
        sents = [s for s in t.split("。") if s.strip()]
        if not sents or not COMPANY_TAIL.search(sents[0].strip()):
            continue
        lead = "。".join(sents[:3]) + "。"
        for rel, pat in PARENT_PATTERNS:
            if rel not in lead:
                continue
            if lead.count(rel) > 1:
                why[f"親会社・{rel}: {rel}が複数"] += 1
                continue
            m = pat.search(lead)
            if not m:
                continue
            if LIST_MARK.search(m.group(1)):
                why[f"親会社・{rel}: 複数の会社の名前"] += 1
                break
            y, before = find_company(m.group(1))
            if y is None or y == x:
                why[f"親会社・{rel}: 会社の記事でない"] += 1
                continue
            if before in ("と", "や"):
                why[f"親会社・{rel}: 複数の会社の名前"] += 1
                break
            out.append(
                {
                    "kind": "親会社",
                    "rel": rel,
                    "x": x,
                    "y": y,
                    "np": f"{core_title(x)}の親会社",
                    "hit": m.group(0),
                }
            )
            why[f"親会社・{rel}"] += 1
            break
    return out, why


def find_group(captured):
    # 取り出した文字列そのもの、または「助詞・動詞の終わり（NAME_BEFORE）・中黒の直後から末尾まで」「グループの種類の語の後ろ」が
    # グループの名前になる最長のもの。
    # 返り値: (記事名, 名前の直前の文字) / 見つからなければ (None, None)
    s = captured.strip().rstrip("」』")
    cands = [(0, s)] + [
        (k, s[k:]) for k in range(1, len(s)) if s[k - 1] == "・" or NAME_BEFORE.search(s[:k])
    ]
    ends = [m.end() for m in GROUP_TYPE.finditer(s) if m.end() < len(s)]
    if ends:
        cands.append((ends[-1], s[ends[-1] :]))
    for k, name in sorted(cands):
        t = GROUP_BY_NAME.get(name)
        if t is not None:
            return t, (s[k - 1] if k else "")
    return None, None


_SINGER = next(pat for rel, pat, _np, _scope, _need in WORK_PATTERNS if rel == "歌手")


def song_group_bridges():
    # 7a. 歌 → グループ（m2c）。作品 → 人物の「歌手」と同じ形（「は、Y の 3 枚目のシングル」）で、Y がグループの記事のとき
    out, why = [], Counter()
    for x in sorted(LEAD):
        if x in PERSONS or x in GROUPS:
            continue
        m = _SINGER.search(first_sentence(LEAD[x][1]) + "。")
        if not m:
            continue
        cap = artist_name(m.group(1))
        if LIST_MARK.search(cap):
            why["グループ・歌: 複数の名前"] += 1
            continue
        y, before = find_group(cap)
        if y is None:
            why["グループ・歌: グループの記事でない"] += 1
            continue
        if before in ("と", "や"):
            why["グループ・歌: 複数の名前"] += 1
            continue
        out.append(
            {
                "kind": "グループ",
                "rel": "歌",
                "x": x,
                "y": y,
                "np": f"「{core_title(x)}」を発表した{GROUPS[y]['type']}",
                "hit": m.group(0),
            }
        )
        why["グループ・歌"] += 1
    return out, why


def member_bridges():
    # 7b. 人物 → グループ（m2c）。最初の 3 文（家族・相方・師匠の文は除く）で、今のメンバーと読める形が指すグループが 1 つだけのとき
    out, why = [], Counter()
    for x in sorted(PERSONS):
        t = unicodedata.normalize("NFKC", LEAD[x][1])
        sents = [x_ for x_ in t.split("。") if x_.strip()][:3]
        found = {}  # グループの記事名 → 当たった部分
        listed = False
        for sent in sents:
            if _FAMILY_SENT.search(sent):
                continue
            for m in MEMBER.finditer(sent + "。"):
                if LIST_MARK.search(m.group(1)):
                    listed = True
                    continue
                y, before = find_group(m.group(1))
                if y is None:
                    continue
                if before in ("と", "や"):
                    listed = True
                    continue
                found.setdefault(y, m.group(0))
        if listed or len(found) > 1:
            why["グループ・メンバー: グループが複数"] += 1
            continue
        if not found:
            continue
        y, hit = next(iter(found.items()))
        out.append(
            {
                "kind": "グループ",
                "rel": "メンバー",
                "x": x,
                "y": y,
                "np": f"{PERSONS[x]['name']}がメンバーの{GROUPS[y]['type']}",
                "hit": hit,
            }
        )
        why["グループ・メンバー"] += 1
    return out, why


FAMILY_CHANGED = []  # KIN_CUT で取る人が変わった・消えた家族のたどり方
BRIDGES, _why = [], Counter()
for _f in (
    work_bridges,
    family_bridges,
    agency_bridges,
    partner_bridges,
    mentor_bridges,
    parent_bridges,
    song_group_bridges,
    member_bridges,
):
    _b, _w = _f()
    BRIDGES += _b
    _why.update(_w)
print(f"たどる形 {len(BRIDGES)}:", dict(Counter(b["kind"] for b in BRIDGES)))
for _k, _v in sorted(_why.items()):
    print(f"  {_k}: {_v}")

# %% [markdown]
# ## 問いを作る（手元評価の記事を除く）

# %%
# [m2_3.2 questions]


def titles_of(r):
    # 手元評価のファイルの問いが使う記事（m1 = gold_titles、s2 = title と 2 段なら bridge_title）
    if r.get("gold_titles"):
        return list(r["gold_titles"])
    return [t for t in (r.get("bridge_title"), r.get("title")) if t]


HELD = set()
for _rel in HELD_FILES:
    with open(os.path.join(WORK_DIR, _rel), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                HELD.update(titles_of(json.loads(line)))
_n_syn = len(HELD)
_n_jem = 0
for _split in ("train", "dev"):
    with urllib.request.urlopen(JEMHOPQA_URL.format(split=_split)) as r:
        for _x in json.load(r):
            _gold = list(dict.fromkeys(d[0] for d in _x["derivations"]))
            if all(t in LEAD for t in _gold):  # 手元評価の 328 問（eval_jemhopqa と同じ規則）
                HELD.update(_gold)
                _n_jem += 1
if _n_jem != JEM_EVAL_QUESTIONS:
    raise RuntimeError(f"JEMHopQA の手元評価の問いが {_n_jem} 問（{JEM_EVAL_QUESTIONS} のはず）")
print(
    f"使わない記事: syn の dev / dev_rest {_n_syn}、JEMHopQA の手元評価 {_n_jem} 問と合わせて {len(HELD)}"
)


def y_values(b):
    # たどった先 Y の値: {属性: (答え, 当たった部分)}
    if b["y"] in PERSONS:
        return person_values(b["y"])
    if b["kind"] == "グループ":  # m2c
        g = GROUPS[b["y"]]
        return {k: g[k] for k in ("結成年", "所属事務所") if g[k] is not None}
    a = AGENCIES.get(b["y"]) or COMPANIES.get(b["y"])  # 事務所・会社（m2c）
    return {k: a[k] for k in ("本社所在地", "設立年") if a and a[k] is not None}


_cands, _why = [], Counter()
for _b in (
    [] if CHAIN or REVERSE else BRIDGES
):  # m2d・m2r は値を問う 2 段の問いを作らない（下の name_candidates・reverse_questions）
    for _attr, _v in sorted(y_values(_b).items()):
        _q = ATTRS[_attr]["q"].format(np=_b["np"])
        _a = _v[0]
        _yname = PERSONS[_b["y"]]["name"] if _b["y"] in PERSONS else core_title(_b["y"])
        _key = f"{_b['kind']}・{_attr}"
        if _b["x"] in HELD or _b["y"] in HELD:
            _why[f"{_key}: 手元評価の記事"] += 1
        elif norm(_yname) in norm(_q):
            _why[f"{_key}: 問いに Y の名前がある"] += 1
        elif norm(_a) in norm(LEAD[_b["x"]][1]):
            _why[f"{_key}: 答えが X の先頭チャンクにもある"] += 1
        elif _core_count[core_title(_b["x"])] > 1:
            _why[f"{_key}: 同じ名前の記事がほかにもある"] += 1
        else:
            _cands.append((_b, _attr, _q, _a, _v[1]))
random.Random(SEED).shuffle(_cands)  # 上限で切るときに、同じ Y の属性が偏らないように
QUESTIONS, _per_x, _per_y, _seen, _qseen = [], Counter(), Counter(), set(), set()
for _b, _attr, _q, _a, _vhit in _cands:
    _key = f"{_b['kind']}・{_attr}"
    if (_b["x"], _b["y"], _attr) in _seen or _q in _qseen:
        _why[f"{_key}: 同じ問い"] += 1
        continue
    if _per_y[_b["y"]] >= MAX_PER_Y or _per_x[_b["x"]] >= MAX_PER_X:
        _why[f"{_key}: 同じ記事の問いが上限"] += 1
        continue
    _seen.add((_b["x"], _b["y"], _attr))
    _qseen.add(_q)
    _per_x[_b["x"]] += 1
    _per_y[_b["y"]] += 1
    _why[f"{_key}: 作った"] += 1
    _xcid, _ycid = LEAD[_b["x"]][0], LEAD[_b["y"]][0]
    QUESTIONS.append(
        {
            "q_id": f"syn_{SYN_ID}_{ATTRS[_attr]['key']}_{_xcid}_{_ycid}",
            "type": "compositional",
            "kind": f"{_b['kind']}・{_b['rel']}・{_attr}",
            "bridge_kind": _b["kind"],
            "attr": _attr,
            "question": _q,
            "answer": _a,
            "gold_titles": [_b["x"], _b["y"]],
            "gold_chunk_ids": [_ycid],
            "answer_chunk_ids": [_ycid],
            "bridge_chunk_id": _xcid,
            "bridge_title": _b["x"],
            "title": _b["y"],
            # sft_data が「資料のほかのチャンクにある同じ種類の別の値」を探すのに使う
            "value_re": ATTRS[_attr]["re"],
            "value_group": ATTRS[_attr]["group"],
            "value_fmt": ATTRS[_attr]["fmt"],
            "hits": {"bridge": _b["hit"], "value": _vhit},
            "split": "train",
        }
    )


def name_candidates():
    # m2d: 名前を答える問いの候補 [(X → Y, Y → Z, 問い, 答え)] と、作らなかった理由の数
    out, why = [], Counter()
    second = defaultdict(
        list
    )  # 人物 Y → Y から出るたどり方（家族・相方・師事・メンバーになっているグループ）
    for b in BRIDGES:
        if b["kind"] in ("家族", "相方", "師事") or (b["kind"], b["rel"]) == (
            "グループ",
            "メンバー",
        ):
            second[b["x"]].append(b)
    fam = {}  # 人物 → 先頭チャンクに出る家族の関係の数（「妻は」が 2 つあれば、どちらの妻か決まらない）

    def fam_count(t):
        if t not in fam:
            fam[t] = Counter(
                m.group(1) for m in FAMILY.finditer(unicodedata.normalize("NFKC", LEAD[t][1]))
            )
        return fam[t]

    for b1 in BRIDGES:
        if b1["y"] not in PERSONS:  # 事務所・会社・グループへたどる形は 1 つ目に使わない
            continue
        for b2 in second.get(b1["y"], []):
            x, y, z = b1["x"], b1["y"], b2["y"]
            key = f"{b1['kind']}・名前（{b2['kind']}）"
            name = PERSONS[z]["name"] if z in PERSONS else GROUPS[z]["name"]
            q = NAME_Q["家族" if b2["kind"] == "家族" else b2["rel"]].format(
                np=b1["np"], rel=b2["rel"], type=GROUPS[z]["type"] if z in GROUPS else ""
            )
            if {x, y, z} & HELD:
                why[f"{key}: 手元評価の記事"] += 1
            elif z == x:
                why[f"{key}: 答えがたどり始めの記事"] += 1
            elif (
                b1["kind"] == "家族"
                and b2["kind"] == "家族"
                and b2["rel"] in SELF_MATCH.get(b1["rel"], ())
            ):
                why[f"{key}: たどり始めの人も当てはまりうる"] += 1
            elif b2["kind"] == "家族" and fam_count(y)[b2["rel"]] > 1:
                why[f"{key}: 同じ関係の人が複数"] += 1
            elif norm(PERSONS[y]["name"]) in norm(q) or norm(name) in norm(q):
                why[f"{key}: 問いに Y か答えの名前がある"] += 1
            elif norm(name) in norm(LEAD[x][1]):
                why[f"{key}: 答えが X の先頭チャンクにもある"] += 1
            elif norm(name) not in norm(LEAD[y][1]):
                why[f"{key}: 答えが Y の先頭チャンクに無い"] += 1
            elif _core_count[core_title(x)] > 1:
                why[f"{key}: 同じ名前の記事がほかにもある"] += 1
            else:
                out.append((b1, b2, q, name))
    return out, why


if CHAIN:
    _ncands, _why = name_candidates()
    random.Random(SEED).shuffle(_ncands)
    for _b1, _b2, _q, _a in _ncands:
        _key = f"{_b1['kind']}・名前（{_b2['kind']}）"
        if _q in _qseen:
            _why[f"{_key}: 同じ問い"] += 1
            continue
        if _per_y[_b1["y"]] >= MAX_PER_Y or _per_x[_b1["x"]] >= MAX_PER_X:
            _why[f"{_key}: 同じ記事の問いが上限"] += 1
            continue
        _qseen.add(_q)
        _per_x[_b1["x"]] += 1
        _per_y[_b1["y"]] += 1
        _why[f"{_key}: 作った"] += 1
        _xcid, _ycid, _zcid = LEAD[_b1["x"]][0], LEAD[_b1["y"]][0], LEAD[_b2["y"]][0]
        QUESTIONS.append(
            {
                "q_id": f"syn_{SYN_ID}_name_{_xcid}_{_ycid}_{_zcid}",
                "type": "compositional",
                "kind": f"{_b1['kind']}・{_b1['rel']}・名前（{_b2['kind']}・{_b2['rel']}）",
                "bridge_kind": _b1["kind"],
                "attr": f"名前・{_b2['kind']}",
                "question": _q,
                "answer": _a,
                "gold_titles": [_b1["x"], _b1["y"]],
                "gold_chunk_ids": [_ycid],
                "answer_chunk_ids": [_ycid],
                "bridge_chunk_id": _xcid,
                "bridge_title": _b1["x"],
                "title": _b1["y"],
                "answer_title": _b2["y"],  # 答えの名前の記事（資料に入っていても根拠にしない）
                # 名前には「同じ種類の別の値」を探す正規表現が無い（sft_data は X の資料と答えの資料があれば使う）
                "value_re": None,
                "value_group": None,
                "value_fmt": None,
                "hits": {"bridge": _b1["hit"], "value": _b2["hit"]},
                "split": "train",
            }
        )


def reverse_questions():
    # m2r: 親の 2 段の問い（X → Y、問う値）ごとに、X・Y が人物でその値が先頭チャンクにあれば、その人自身に同じ値を問う 1 段の問いを作る。
    # 同じ人・同じ値の問いは 1 つ（親が複数あれば parents に並べる）。答え・当たった部分は 2 段の問いと同じ person_values() から取る
    out, why, by_key = [], Counter(), {}
    for rel in REVERSE_PARENTS:
        pid = rel.split("/")[1]
        with open(os.path.join(WORK_DIR, rel), encoding="utf-8") as f:
            parents = [json.loads(line) for line in f if line.strip()]
        for p in parents:
            attr = p["attr"]
            if attr not in ATTRS:  # 名前を答える問い（m2d の形）は親にしない
                why[f"{attr}: 値を問う問いでない"] += 1
                continue
            for role, t in (("x", p["bridge_title"]), ("y", p["title"])):
                key = f"{'たどり始め X' if role == 'x' else '答えの記事 Y'}・{attr}"
                par = {"syn_id": pid, "q_id": p["q_id"], "role": role, "question": p["question"]}
                if (t, attr) in by_key:
                    by_key[(t, attr)]["parents"].append(par)
                    why[f"{key}: 同じ人・同じ値（親を足した）"] += 1
                    continue
                if t not in PERSONS:
                    why[f"{key}: 人物でない"] += 1
                    continue
                v = person_values(t).get(attr)
                if v is None:
                    why[f"{key}: その値が先頭チャンクに無い"] += 1
                    continue
                if t in HELD:
                    why[f"{key}: 手元評価の記事"] += 1
                    continue
                why[f"{key}: 作った"] += 1
                row = {
                    "q_id": f"syn_{SYN_ID}_{ATTRS[attr]['key']}_{LEAD[t][0]}",
                    "type": "single",
                    "kind": f"逆向き・{attr}",
                    "bridge_kind": "逆向き",
                    "attr": attr,
                    "question": ATTRS[attr]["q"].format(np=PERSONS[t]["name"]),
                    "answer": v[0],
                    "gold_titles": [t],
                    "gold_chunk_ids": [LEAD[t][0]],
                    "answer_chunk_ids": [LEAD[t][0]],
                    "bridge_chunk_id": None,
                    "bridge_title": None,
                    "title": t,
                    "value_re": ATTRS[attr]["re"],
                    "value_group": ATTRS[attr]["group"],
                    "value_fmt": ATTRS[attr]["fmt"],
                    "hits": {"bridge": None, "value": v[1]},
                    "parents": [par],
                    "split": "train",
                }
                by_key[(t, attr)] = row
                out.append(row)
    for row in out:
        row["roles"] = sorted({x["role"] for x in row["parents"]})
        row["parent_ids"] = sorted({x["syn_id"] for x in row["parents"]})
    return out, why


if REVERSE:
    QUESTIONS, _why = reverse_questions()
print(f"問い {len(QUESTIONS)}。内訳:")
for _k, _v in sorted(_why.items()):
    print(f"  {_k}: {_v}")

# %% [markdown]
# ## 作る途中で数える: 答えのチャンクが資料に入らなかった 2 段の問いの落ち方（m2r のときだけ）
#
# sft_data（m2c）は、機械的な 2 段の問いを BRIDGE を全問にかけた検索に通し、資料 10 件を全部の問いについて保存している。
# 答えのチャンクが 10 件に入らなかった問い（約 30%）が、どこで落ちているかを区分する。検索はやり直さない。
#
# BRIDGE は、最終の並びの上位 3 件の本文から記事名をそのままの字で拾い、5 記事に絞り、1 件を選んで 2 位に置く。
# 保存されているのは置いた後の並びなので、上位 `LOSS_TOP` 件の本文を見る（おおよその区分）。

# %%
# [m2_3.3 loss]


def loss_kind(r):
    # sft_data の 1 行（2 段の問い・資料 10 件）→ 落ち方の区分
    chk, ctx = r["m2_check"], r["contexts"]
    if chk["rank"] is not None:
        return "0 答えのチャンクがある"
    x, y = r["bridge_title"], r["src_title"]
    ys = [i for i, c in enumerate(ctx) if c["title"] == y]
    if ys:
        return (
            "1 答えの記事は来たが答えのチャンクでない（"
            + ("2 位にある" if 1 in ys else "2 位以外")
            + "）"
        )
    top = [c["text"] for c in ctx[:LOSS_TOP]]
    if any(y in t for t in top):
        return "2 記事名が上位の本文にそのままあるのに、別の記事を選んだ"
    if core_title(y) != y and any(core_title(y) in t for t in top):
        return "3 上位の本文にあるのは括弧なしの名前だけ（記事名に括弧が付く）"
    lead = LEAD[x][0] if x in LEAD else None
    pos = next((i for i, c in enumerate(ctx) if int(c["chunk_id"]) == lead), None)
    if pos is None:
        return "4 名前が上位の本文に無い（X の先頭チャンクが 10 件に無い）"
    if pos >= LOSS_TOP:
        return f"5 名前が上位の本文に無い（X の先頭チャンクが {LOSS_TOP + 1} 位以下）"
    return "6 名前が上位の本文に無い（X の先頭チャンクは上位にある = 本文の書き方が記事名と違う）"


if REVERSE:
    for _sid in LOSS_SFT_IDS:
        _paths = sorted(
            os.path.join(WORK_DIR, "sft", _sid, f)
            for f in (
                os.listdir(os.path.join(WORK_DIR, "sft", _sid))
                if os.path.isdir(os.path.join(WORK_DIR, "sft", _sid))
                else []
            )
            if f.startswith("shard_") and f.endswith(".jsonl")
        )
        _rows = []
        for _p in _paths:
            with open(_p, encoding="utf-8") as f:
                _rows += [json.loads(line) for line in f if line.strip()]
        _rows = [r for r in _rows if r.get("m2") and r.get("bridge_title") and r.get("m2_check")]
        if not _rows:
            print(f"[loss] sft/{_sid} に 2 段の問いの記録が無い → 数えない")
            continue
        _kinds = defaultdict(list)
        for _r in _rows:
            _kinds[loss_kind(_r)].append(_r)
        _lost = sum(len(v) for k, v in _kinds.items() if not k.startswith("0"))
        print(
            f"\n[loss] sft/{_sid}: 2 段の問い {len(_rows)} 問、答えのチャンクが資料に入らない {_lost} 問"
        )
        print("| 区分 | 問数 | 全体に占める割合 | 入らない問いに占める割合 |")
        print("|---|---|---|---|")
        for _k in sorted(_kinds):
            _n = len(_kinds[_k])
            _share = "-" if _k.startswith("0") else f"{_n / max(_lost, 1):.3f}"
            print(f"| {_k} | {_n} | {_n / len(_rows):.3f} | {_share} |")
        print("たどる形ごと（入らない問い / 問い）:")
        for _bk in sorted({r["m2"]["bridge_kind"] for r in _rows}):
            _a = [r for r in _rows if r["m2"]["bridge_kind"] == _bk]
            _l = [r for r in _a if r["m2_check"]["rank"] is None]
            print(
                f"  {_bk}: {len(_l)} / {len(_a)} "
                + str(dict(sorted(Counter(loss_kind(r)[0] for r in _l).items())))
            )
        _rng = random.Random(SEED + 2)
        for _k in sorted(_kinds):
            if _k.startswith("0"):
                continue
            print(f"例（{_k}）:")
            for _r in _rng.sample(_kinds[_k], min(4, len(_kinds[_k]))):
                print(
                    f"  - {_r['question']}（{_r['bridge_title']} → {_r['src_title']}）"
                    f" 上位: {' / '.join(c['title'] for c in _r['contexts'][:LOSS_TOP])}"
                )

# %% [markdown]
# ## 保存と、質の確かめの例

# %%
# [m2_4.1 save]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


if len({r["q_id"] for r in QUESTIONS}) != len(QUESTIONS):
    raise RuntimeError("q_id が重なっている")
if any(set(r["gold_titles"]) & HELD for r in QUESTIONS):
    raise RuntimeError("手元評価の記事を含む問いが残っている")
write_jsonl(os.path.join(OUT_DIR, "train.jsonl"), QUESTIONS)
write_json(
    os.path.join(OUT_DIR, "meta.json"),
    {
        "syn_id": SYN_ID,
        "kind": "mechanical",
        "seed": SEED,
        "work_patterns": [
            (r, p.pattern, n, sc, c.pattern if c else None) for r, p, n, sc, c in WORK_PATTERNS
        ],
        "family": FAMILY.pattern,
        "kin_cut": NEXT_KIN.pattern if KIN_CUT else None,
        "agency": AGENCY.pattern,
        "partner": PARTNER.pattern,
        "mentor": [MENTOR.pattern, MASTER.pattern, CLAUSE_END.pattern],
        "company": [COMPANY_TAIL.pattern, COMPANY_WORD.pattern],
        "parent_patterns": [(r, p.pattern) for r, p in PARENT_PATTERNS],
        "group": [GROUP_TAIL.pattern, GROUP_TYPE.pattern, MEMBER.pattern],
        "name_before": NAME_BEFORE.pattern,
        "org_doubt": ORG_DOUBT.pattern,
        "artist_tail": ARTIST_TAIL.pattern,
        "attrs": ATTRS,
        "chain": CHAIN,
        "reverse": REVERSE,
        "reverse_parents": REVERSE_PARENTS if REVERSE else None,
        "name_q": NAME_Q,
        "self_match": SELF_MATCH,
        "max_per_y": MAX_PER_Y,
        "max_per_x": MAX_PER_X,
        "held_files": HELD_FILES,
        "held_titles": len(HELD),
        "counts": {
            "persons": len(PERSONS),
            "agencies": len(AGENCIES),
            "companies": len(COMPANIES),
            "groups": len(GROUPS),
            "bridges": dict(Counter(b["kind"] for b in BRIDGES)),
            "questions": dict(Counter(r["kind"] for r in QUESTIONS)),
        },
    },
)
print(f"保存: {OUT_DIR}/train.jsonl {len(QUESTIONS)} 問")
if KIN_CUT and not REVERSE:
    # 切る前の家族のたどり方（別の関係の人を取っていた）で作った m2c の問い = 正解が別の人の値。dpo_train が組から除く
    _bad = {(c["x"], c["old_y"]) for c in FAMILY_CHANGED}
    _doubt = []
    _m2c = os.path.join(WORK_DIR, "syn", "m2c", "train.jsonl")
    if os.path.isfile(_m2c):
        with open(_m2c, encoding="utf-8") as f:
            for _line in f:
                if _line.strip():
                    _r = json.loads(_line)
                    if _r["bridge_kind"] == "家族" and (_r["bridge_title"], _r["title"]) in _bad:
                        _doubt.append(
                            {
                                k: _r[k]
                                for k in ("q_id", "question", "answer", "bridge_title", "title")
                            }
                        )
    write_json(os.path.join(OUT_DIR, "m2c_doubt.json"), _doubt)
    print(
        f"別の関係の人を取っていた家族のたどり方 {len(FAMILY_CHANGED)}、それで作っていた m2c の問い {len(_doubt)}"
        f"（{OUT_DIR}/m2c_doubt.json）:"
    )
    for _c in FAMILY_CHANGED:
        print(f"  - {_c['x']} の{_c['rel']}: {_c['old_y']} → {_c['new_y']}（{_c['hit'][:90]}）")
    for _d in _doubt:
        print(f"  ・{_d['question']} → {_d['answer']}")
print(
    "たどる形 × 問う値:",
    dict(sorted(Counter((r["bridge_kind"], r["attr"]) for r in QUESTIONS).items())),
)
# 質の確かめ: たどる形 × 問う値ごとに均等に近く N_EXAMPLES 問
_groups = defaultdict(list)
for _r in QUESTIONS:
    _groups[(_r["bridge_kind"], _r["attr"])].append(_r)
_rng = random.Random(SEED + 1)
_ex = []
for _k in sorted(_groups):
    _rng.shuffle(_groups[_k])
while len(_ex) < min(N_EXAMPLES, len(QUESTIONS)):
    for _k in sorted(_groups):
        if _groups[_k] and len(_ex) < N_EXAMPLES:
            _ex.append(_groups[_k].pop())


def value_sentence(r):
    # 値の部分を含む文（確かめ用。生年・没年は日付を組み立てているので出ない）
    for sent in value_sentences(LEAD[r["title"]][1]):
        if r["hits"]["value"] in sent + "。":
            return " / 値の文: " + sent.strip()[:80]
    return ""


def bridge_sentence(r):
    # たどった部分を含む文（確かめ用）
    hit = r["hits"]["bridge"].rstrip("。")
    for sent in unicodedata.normalize("NFKC", LEAD[r["bridge_title"]][1]).split("。"):
        if hit in sent:
            return " / たどった文: " + sent.strip()[:110]
    return ""


def name_sentence(r):
    # m2d: 答えの名前が書いてある文（Y の先頭チャンク。確かめ用）
    hit = r["hits"]["value"].rstrip("。")
    for sent in unicodedata.normalize("NFKC", LEAD[r["title"]][1]).split("。"):
        if hit in sent:
            return f" / 答えの文: {sent.strip()[:110]} / 答えの記事: {r['answer_title']}"
    return ""


def show(r):
    if REVERSE:  # m2r: 問い → 答え（記事、値の部分、X か Y か、親の問い 1 つ）
        print(
            f"- [{r['kind']}] {r['question']} → {r['answer']}"
            f"（{r['title']}、{r['hits']['value']!r}{value_sentence(r)} / {'・'.join(r['roles'])} / 親 {len(r['parents'])}: {r['parents'][0]['question']}）"
        )
        return
    print(
        f"- [{r['kind']}] {r['question']} → {r['answer']}"
        f"（{r['bridge_title']} → {r['title']}、{r['hits']['bridge']!r} / {r['hits']['value']!r}"
        f"{name_sentence(r) if r.get('answer_title') else value_sentence(r)}{bridge_sentence(r)}）"
    )


print(f"\n例 {len(_ex)} 問（問い → 答え。X → Y、たどった部分 / 値の部分 / 値の文）:")
for _r in _ex:
    show(_r)
# m2c で足した種類（相方・師事・親会社・グループと、血液型・身長）は、例に出なかった問いも全部出す（没年は数が多いので例だけ）
# m2d（名前を答える問い）は全部出す
_shown = {_r["q_id"] for _r in _ex}
_new = [
    _r
    for _r in QUESTIONS
    if _r["q_id"] not in _shown
    and not REVERSE
    and (
        CHAIN
        or _r["bridge_kind"] in ("相方", "師事", "親会社", "グループ")
        or _r["attr"] in ("血液型", "身長")
    )
]
print(f"\n{'名前を答える問い' if CHAIN else 'm2c で足した種類'}の残り {len(_new)} 問:")
for _r in sorted(_new, key=lambda r: (r["bridge_kind"], r["attr"], r["q_id"])):
    show(_r)
if REVERSE:
    print(
        "逆向きの問いの数（X か Y か × 親の出どころ）:",
        dict(
            sorted(
                Counter(
                    ("・".join(r["roles"]), "・".join(r["parent_ids"])) for r in QUESTIONS
                ).items()
            )
        ),
    )
print("\nSYN_M2 DONE", len(QUESTIONS))
