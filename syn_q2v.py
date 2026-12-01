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
# # 書き手で作った 2 段の問い（syn_q2）を、きびしい確かめでふるい直す
#
# 2026-11-18（ユーザーと合意）: `syn_q2` は 2 段の問いを 8,346 問作ったが、20 問読んで正しい 2 段の問いは 7 問だった
# （線は 15 問。ゆるく数えて 12 問）。誤りの型は、たどる側の問いが本文の関係と合っていない・記事名の取り違え
# （「蟹江一太郎」→ 記事「一太郎」）・たどる側の答えが 2 つある・問う側の問いが本文と合っていない。
# 素の Qwen にチャンクを 1 つだけ見せる往復の確かめは、これらを通してしまう。
# ここでは書き手を動かし直さず、できている 8,346 問をふるい直す。
#
# 1. 記事名の境界: 記事名の一致が、もっと長い語の一部（前に同じ種類の文字が続く。カタカナ・英数字は後ろも。
#    カタカナは「・」でつながる場合も）なら落とす。見る場所は、A の本文の Y・問う側の問いの Y・B の本文の答え（記事名のとき）
# 2. 答えの取り方: 「1990年代」の「1990年」、並びの一部（「7月29日・9月16日」）、「第26回」の「26回」を答えにしたものを落とす
# 3. 名詞句と本文の近さ: たどる側の名詞句の最後の名詞（「主演」「夫」「監督」）が、A の本文で Y の前後 `NEAR_CHARS` 字の中
#    （Y の記事名そのものを含む）にあるものだけを残す
# 4. 相互に名前が出る: Y の記事（全部のチャンク）に X の名前が出てくる組だけを残す
# 5. 読み手を替えた確かめ: 学習済みの回答モデル（run040 の回答モデル）に、提出用ノートと同じ頼み方で、チャンクと
#    同じ記事のほかのチャンクを一緒に見せ、温度 1.0 で `N_SAMPLES` 通り答えさせる。全部が指定の答えのときだけ残す（たどる側・問う側の両方）
#
# q2v（規則 1〜4 + 5）の結果（2026-11-18）: 1,305 問。20 問読んで正しい 2 段の問いは 12 問（syn_q2 は 7 問）。残った誤りは、
# つないだ所の壊れ（「ボツワナの東にある国共和国」）・答えが問いに出ている・たどる側が並びの 1 つ・問う側の問いが本文と合っていない。
# q2w（ユーザーと合意）は、次の 3 つを足す。読み手の答えは q2v のときの控えを使い、答えさせ直さない。
#
# 6. つないだ所: 問う側の問いで、Y の前後に語が続くもの（「ジンバブエ共和国」「株式会社アダストリア」「『Y』ソング・コレクション」「Y 役」）を落とす。
#    名詞句の終わりの「の名前」「の名」は取ってつなぎ直す（「長野久義の妻の名前がサブ司会を…」→「長野久義の妻がサブ司会を…」）
# 7. 答えが問いに出ている: 年月日・数の答えの数字（3 桁以上）や、記事名の答えの大半が、つないだ問いに出ているものを落とす
# 8. 並びの 1 つ: A の本文で Y がほかの記事名と「、」「と」「・」などで並んでいる・B の本文で記事名の答えが並んでいる・
#    たどる側の名詞句の最後が「関連項目」のような見出しの語、を落とす
#
# ## 線
#
# - 質（2026-11-18 にユーザーと合意して替えた。q2v の結果を見た後）: 残った問いを 20 問読み、たどる側が正しいもの 15 問以上・
#   問う側が正しいもの 15 問以上（片側ずつ見る）。使い道が 2 つあり、選ぶ役の学習には たどる側（Y が合っている）、
#   回答モデルの学習には 問う側（答えが本文と合っている）が要るため。元の線は「2 段の問いとして正しいものが 15 問以上」
# - 数: q2w は 600 問以上（結果を見る前に決めた。syn_q2 と同じ）。q3w・q3x は 1,800 問以上（2026-11-20 に決めた）。届かなければ相談する
#
# ## q3w（2026-11-20、ユーザーと合意）
#
# 回答モデルの 2 周目の学習のために、`syn_q2` で 2 段の問いを 3 倍に増やした（`SYN_ID` q3）。その問いを、q2w と同じ規則（1〜8）と
# 同じ読み手（m2b）でふるう。規則も読み手も線の決め方も変えない。読み手の答えは新しく取る（L4 で 2〜3 時間の見込み。
# q2 のときは、規則 1〜4 を通った 2,448 問の たどる側 1,415 件・問う側 2,436 件を 8 通りずつで約 50 分だった）
#
# ## q3x（2026-11-20、ユーザーの決定「規則を足してふるい直す」）
#
# q3w は 2,403 問残ったが、20 問読むと たどる側が正しいもの 13・問う側が正しいもの 15 で、たどる側が質の線（15）に届かなかった
# （q2w は 16・16）。誤りの型は、たどる側 =「〜した人物は誰？」なのに Y が会社・土地 / 年表の前後の記事（「1994年の映画」の前 →
# 「1993年の映画」。A を読まなくても分かる）/ かぎかっこの名前が 2 つ並ぶうちの片方、問う側 =「2020年現在」の年を出来事の年として問う /
# 「1億3072万人」の一部「3072万人」を答えにする。q3x = q3w + 規則 9〜13（この型を落とす機械的な規則）。元の問い（q3）・規則 1〜8・
# 読み手・線は q3w のまま。q3w の版はコミット ccaf09e。規則を足すだけなので答えさせる問いは q3w の一部 = 読み手の答えは q3w の控え（q3v）に
# 全部あり、回答モデルは起動しない（GPU の無いランタイムでよい）。
#
# 9. 長い数の一部（問う側）: 年月日・数の答えが、B の本文で前後に数字が続く形（数は前が「億」「万」「千」「兆」「.」「,」「．」「，」も）でしか
#    出てこないものを落とす（「1億3072万人」の「3072万人」）
# 10. 時点の取り違え（問う側）: 年月日の答えが、B の本文で全部「現在」「時点」の直前（間に「度末」「当時の」「末」「度」「の」の 1 つを挟んでもよい）
#    にあるものを落とす（「2020年現在」）
# 11. 年表の前後の記事（たどる側）: X と Y の記事名がどちらも数字を含み、数字を除くと同じものを落とす（「1994年の映画」→「1993年の映画」）
# 12. 並んだ名前の片方（たどる側）: A の本文の Y が「」『』で囲まれ、その前か後ろに、区切り（、・，, と や および 空白。3 字まで）だけを挟んで
#    別の「」『』の語があるものを落とす。Y の一致が A に複数あるときは、全部がそうなら落とす（規則 8 と同じ数え方。規則 8 は相手が記事名のときだけ）
# 13. 誰と聞くのに人でない（たどる側）: たどる側の問いに「誰」か「人物」があるのに、Y の先頭チャンクの書き出し `PERSON_HEAD_CHARS` 字に
#    人物の印が無いものを落とす。印 = かっこの中で 3〜4 桁の年とダッシュが隣り合う（「（1924年8月12日 - 1988年8月17日）」「（? - 1582年）」）、
#    または「1950年…生まれ」「生年」
#
# ## q4x（2026-11-21、ユーザーの決定「答えの種類を増やす」）
#
# syn_q2 の q4（いまの 3 種類 + 新しい答えの種類 名前（作品）・名前（人名）・名前（地名）・名前（固有名詞））を、q3x と同じ規則 1〜13 と
# 同じ読み手でふるう。読み手の控えは新しい置き場（q4v）。新しい種類のために変えた所:
# - 規則 2: 名前の答えも、記事名と同じく「長い語の一部」を落とす / 規則 7: 名前の答えが、つないだ問いにそのまま出ていれば落とす
#   （記事名の答えは 4 字以上の重なりで見るが、名前は 2〜3 字のことが多いため）
# - 規則 5（読み手）: 名前の答えは、正規化して完全に一致した答えだけを数える（dpo_sample の judge と同じ。ほかの種類は q3x のまま）
# 14. 名前が並びの 1 つ: 名前の答えが B の本文で、ほかの名前と並んでいる（「や」「および」を挟む / 「、」「・」で 3 つ以上 /
#     2 つで「ら」「など」で閉じる。作品は規則 12 と同じ、かぎ括弧の並び）
# 15. 疑問詞と答えの種類: 問う側の問いが、名前でないものを聞いている（どの名前でも「いつ」「何年」「何人」など、人名に「どこ」、地名に「誰」）
# 規則 14・15 は、元の問いに名前の答えがあるときだけ数える（q3 の問いでは何も変わらない）。質の確かめの例は、名前の種類といまの種類を
# 交互に並べる（どの種類も最初の 20 問に出て、半分が名前の種類）。種類ごとの数の表も出す。
# 数の線は 1,000 問（2026-11-21、結果を見る前に決めた）: syn_q2 の q4 の見積もり約 1.3 万問に、q3 → q3x の残る割合（13.5%）を掛けた
# 約 1,500 問（名前 約 750・いまの種類 約 750）の 3 分の 2
#
# ## 使い方
#
# 1. ランタイムのタイプ: **L4（なければ T4）**、ランタイムのバージョン **2026.07**。読み手の答えが全部 Drive の控えにある回（q3x）は **CPU** でよい
#    （GPU が無いときは提出用ノートの `[step1.2]`（GPU が無いと止まる環境の確かめ）を飛ばす。答えさせる分が残っていれば読み手のセルで止まる）
# 2. Colab のシークレットに `HF_TOKEN`（回答モデルの非公開リポジトリを読む）
# 3. **Ctrl+F9**。初回はインストール後に自動で再起動する（「セッションがクラッシュしました」は予定どおり）→ **もう一度 Ctrl+F9**
# 4. 最後のセルに `SYN_Q2V DONE` が出たら終わり。途中で切れたら、もう一度 Ctrl+F9（答えさせた分は Drive に残っていて、続きから進む）。
#    （q2w は答えさせる分が残っていなかったので数分で終わった。q3w は全部答えさせた（L4 で約 2 時間）。q3x は答えさせる分が無い。
#    q4x は全部答えさせる。規則を通る問いは q3w の 6〜7 割の見込みなので、L4 で約 1.5 時間）。終わると自分でランタイムを解放する。
#    規則ごとの数は最後の保存のセルにも出す（q3w の写しでは、途中でタブを開き直したため前のセルの出力が残らなかった）
#
# ## ルール上の注意
#
# - ここでするのは、機械的な規則と、Qwen3.5-0.8B の派生モデル（自分で学習した回答モデル）の出力による機械的なふるいだけ。
#   人が中身を見て 1 問ずつ採否を決めることはしない（最後に出す例は、作り方が線を通ったかを見るためのもの）
# - コンペの質問ファイルは読み込まない（提出用ノートの `[step2.1]` は実行しない）
# - データの処理はすべてこの Colab 上で行う（ルール 6.2）。実行するのは本人

# %%
# [q2v_0.1 setup]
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

from google.colab import drive, userdata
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
# True: 最後のセルまで終わったとき・途中のセルがエラーで止まったときに、ランタイムを解放する（GPU の課金を止める）。
# 保存先は Drive なので、解放しても結果は残る。False: 解放しない（続けて同じランタイムを使うとき）。syn_q2・sft_data と同じ作り
AUTO_RELEASE = True
RELEASE_WAIT_S = 120  # 解放の前に待つ秒数（ノートの出力が Drive に保存されるのを待つ）


def release_runtime(why):
    # ランタイムを解放する（Colab の runtime.unassign。ブラウザを閉じていても効く）
    from google.colab import runtime

    print(
        f"{why}。{RELEASE_WAIT_S} 秒後にランタイムを解放する"
        "（GPU の課金を止める。止めたいときは AUTO_RELEASE = False）"
    )
    time.sleep(RELEASE_WAIT_S)
    runtime.unassign()


def _release_on_error(result):
    # セルがエラーで止まったとき。手で止めたとき（KeyboardInterrupt）と、run_step の中の実行（履歴に残さない実行）では動かない
    err = result.error_before_exec or result.error_in_exec
    if err is None or isinstance(err, KeyboardInterrupt) or not result.info.store_history:
        return
    if globals().get("AUTO_RELEASE"):
        release_runtime("エラーで止まった")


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
    # 読み手の答えが全部 Drive の控えにある回（q3x）は GPU が要らない。答えさせる分が残っていれば読み手のセルで止まる
    print(
        "GPU: なし / torch",
        torch.__version__,
        "（読み手の答えが全部控えにあるときだけ最後まで進む）",
    )
elif not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError(
        f"torch が CUDA {torch.version.cuda} 向けになっている。ランタイムのバージョンを 2026.07 にすること"
    )
else:
    print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

if (installed("vllm") or "").startswith("0.26.0") and installed("sudachidict-core"):
    print("インストール済み。続行する")
    # ここから先のセルがエラーで止まったら解放する（インストール直後の再起動の回には掛けない）
    for _cb in list(get_ipython().events.callbacks["post_run_cell"]):
        if getattr(_cb, "__name__", "") == "_release_on_error":
            get_ipython().events.unregister("post_run_cell", _cb)
    get_ipython().events.register("post_run_cell", _release_on_error)
else:
    run_step("step0.1", cached_wheel_step(STEPS["step0.1"]))  # 提出用ノートと同じ版を入れる
    print("インストール完了。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

# %% [markdown]
# ## 設定

# %%
# [q2v_1.1 config]
# 保存先 WORK_DIR/syn/<SYN_ID>/。q2v = 規則 1〜4 + 読み手（1,305 問）/ q2w = 規則 6〜8 を足した版（1,205 問）/
# q3w = q3 の問いに q2w と同じふるい（規則 1〜8 と読み手。規則も読み手も変えない。2,403 問）/
# q3x = q3w に規則 9〜13 を足した版（q3w の質の読みで たどる側 13 / 20 が線 15 に届かなかったため。2,186 問）/
# q4x = q4（答えの種類を足した問い）に q3x の規則 + 規則 14・15
SYN_ID = "q4x"
# ID ごとに違う設定（SYN_ID を "q3x" に戻せば q3x の作りになる）:
# src = ふるい直す元（syn_q2 が作った問い。WORK_DIR/syn/<src>/{dev,train}.jsonl）/
# cache = 読み手の答えの控えを置く所（WORK_DIR/syn/<cache>/reader_*.jsonl。同じ設定で答えさせた分は、ここから読んで答えさせ直さない。
#   元の問いが違えば q_id も違うので、新しい置き場にする）/
# min = 数の線（結果を見る前に決めた。q2w は 600、q3w・q3x は 1,800 = 2026-11-20、q4x は 1,000 = 2026-11-21）: ふるいの後に残る 2 段の問いの数
_BY_ID = {
    "q3x": {"src": "q3", "cache": "q3v", "min": 1800},
    "q4x": {"src": "q4", "cache": "q4v", "min": 1000},
}
SRC_ID = _BY_ID[SYN_ID]["src"]
READER_CACHE_ID = _BY_ID[SYN_ID]["cache"]
SEED = 20261118
MIN_QUESTIONS = _BY_ID[SYN_ID]["min"]
N_EXAMPLES = 40  # 質の確かめに出す例の数（20 問読む線。余分に出す）
NEAR_CHARS = 30  # 規則 3: 名詞句の最後の名詞を、A の本文で Y の前後この字数の中に探す
MAX_ARTICLE_CHUNKS = 300  # 記事のチャンクを読む上限（syn_q2 と同じ）
# 規則 13: Y の先頭チャンクで人物の印（生没年・「生まれ」）を探す書き出しの字数
PERSON_HEAD_CHARS = 200
# 規則 5 の読み手 = q2w のときと同じ回答モデル m2b（192c538b）。q3w でも替えない = ふるいの厳しさを q2w とそろえる
# （いまの最高 q2wr は q2w の問いで学習しているので、読み手にすると同じ作りの問いに甘くなる恐れがある）
READER = {
    "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
    "revision": "192c538bfde7423e9637b82e34de5399c425395d",
}
N_SAMPLES = 8  # 温度 1.0 で答えさせる数。全部が指定の答えと合うときだけ残す
SAMPLE_TEMPERATURE = 1.0
SAMPLE_TOP_P = 1.0
SAMPLE_MAX_TOKENS = 128  # 答えは短い（dpo_sample と同じ）
N_NEIGHBORS = 4  # 一緒に見せる、同じ記事のほかのチャンクの数（chunk_id が近い順）
MAX_CTX_CHARS = 4000  # 見せるチャンクの本文の合計の上限（超えるほかのチャンクは足さない）
SHARD_SIZE = 2000  # この数ごとに答えを Drive に保存する（途中で切れても続きから）

# %% [markdown]
# ## 規則（文字列の処理だけ。モデルは使わない）

# %%
# [q2v_1.2 rules]
_PUNCT = re.compile(r"[\s「」『』（）()\[\]【】、。，．,.・:：;；!！?？\"'“”‘’〜~ー-]")


def norm(s):
    # 手元評価（eval_jemhopqa）・syn_q2 と同じ正規化: NFKC・小文字・空白と記号を除く
    return _PUNCT.sub("", unicodedata.normalize("NFKC", s or "").lower())


def core_title(title):
    # 末尾の曖昧さ回避の括弧を除いた主題（syn_q2 と同じ）
    return re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", title).strip() or title


def rt_match(answer, rt_answer):
    # 正規化して一致するか、片方がもう片方を含んで違いが 2 字以内（syn_q2 の往復の確かめと同じ）
    na, nr = norm(answer), norm(rt_answer or "")
    if not na or not nr:
        return False
    short, long_ = sorted((na, nr), key=len)
    return short in long_ and len(long_) - len(short) <= 2


def answer_match(kind, answer, rt_answer):
    # 規則 5 の問う側の合い方。名前の答え（q4）は正規化して完全に一致するものだけ
    # （dpo_sample の judge が名前の答えを完全一致で見るのと同じ。rt_match では姓だけ「山田」が「山田太郎」に合ってしまう）
    if kind.startswith("名前（"):
        return bool(norm(answer)) and norm(answer) == norm(rt_answer or "")
    return rt_match(answer, rt_answer)


# ---- 規則 1: 記事名の境界
_JOINERS = "・＝="  # カタカナの名前をつなぐ記号（「ジョン・レノン」「セスナ・エアクラフト」）


def char_class(ch):
    # 漢字・カタカナ・英数字のどれか。ひらがな・記号・空白は None
    c = unicodedata.normalize("NFKC", ch or "")
    if len(c) != 1:
        return None
    if "一" <= c <= "鿿" or c in "々〆ヶ":
        return "漢字"
    if "ァ" <= c <= "ヺ" or c == "ー":
        return "カタカナ"
    if c.isascii() and c.isalnum():
        return "英数字"
    return None


def embedded(text, start, end):
    # text[start:end] の一致が、もっと長い語の一部に見えるか。
    # 前: 同じ種類の文字が続く（「蟹江一太郎」の「一太郎」、「サモンナイト」の「ナイト」）。
    # 後ろ: カタカナ・英数字だけ見る（「インテリジェンス」の「インテリ」）。漢字の後ろに漢字が続くのは
    #   「東京競馬場第2競走」「米倉涼子主演」のように語が切れていることが多いので落とさない。
    # カタカナは「・」「＝」でつながる場合も一部とみる（「セスナ・エアクラフト社」の「セスナ」）
    prev = text[start - 1] if start > 0 else ""
    nxt = text[end] if end < len(text) else ""
    first, last = char_class(text[start]), char_class(text[end - 1])
    if first and char_class(prev) == first:
        return True
    if last in ("カタカナ", "英数字") and char_class(nxt) == last:
        return True
    if first == "カタカナ" and prev and prev in _JOINERS:
        return True
    return bool(last == "カタカナ" and nxt and nxt in _JOINERS)


def occurrences(text, s):
    out, i = [], text.find(s)
    while i >= 0:
        out.append((i, i + len(s)))
        i = text.find(s, i + 1)
    return out


def clean_occurrences(text, s):
    # s が text に、長い語の一部でない形で出てくる位置
    return [(i, j) for i, j in occurrences(text, s) if not embedded(text, i, j)]


# ---- 規則 2: 答えの取り方（年月日・数）
# 並び（「7月29日・9月16日」「1992年、1993年」）。期間（「1892年 - 1966年」）は生年と没年のように別々の事実なので、ここでは落とさない
_LIST_AFTER = re.compile(r"\s*[・、,，]\s*[0-9０-９]")
_LIST_BEFORE = re.compile(r"[0-9０-９年月日]\s*[・、,，]\s*$")


def answer_reject(kind, text, answer):
    # B の本文での答えの出方を見る。掛からなければ None
    spots = occurrences(text, answer)
    if len(spots) != 1:
        return "答えが B にちょうど 1 回でない"
    i, j = spots[0]
    if kind == "記事名":
        return "答えの記事名が長い語の一部" if embedded(text, i, j) else None
    if kind.startswith("名前（"):  # q4: 名前の答えも記事名と同じ境界の確かめ
        return "答えの名前が長い語の一部" if embedded(text, i, j) else None
    before, after = text[max(0, i - 6) : i], text[j : j + 6]
    if kind == "年月日" and after.startswith("代"):
        return "年代の一部（1990年代）"
    if kind == "数" and before.endswith("第"):
        return "「第〜」の一部（第26回）"
    if _LIST_AFTER.match(after) or _LIST_BEFORE.search(before):
        return "並びの一部（7月29日・9月16日）"
    return None


# ---- 規則 3: 名詞句の最後の名詞が、A の本文で Y の近くにあるか
_TAIL = re.compile(r"の(?:名前|名称|タイトル|題名|名|[1１一]人|[1１一]つ)$")
_RUN = "一-鿿々〆ヶァ-ヺーA-Za-z0-9Ａ-Ｚａ-ｚ０-９"
_RUN_END = re.compile(f"[{_RUN}]+$")
_RUN_BEFORE_KANA = re.compile(f"([{_RUN}]+)[ぁ-ゖ]*$")
_GENERIC = {
    "人物",
    "場所",
    "もの",
    "人",
    "者",
    "物",
    "所",
    "方",
    "こと",
}  # これだけでは関係が分からない名詞


def head_keys(phrase):
    # 名詞句の最後の名詞（A の本文で探す文字列。強い順）。取れなければ []
    # 「X の主演」→ 主演 /「X の夫の名前」→ 夫 /「X を担当した人」→ 担当（最後が人・人物・場所などのときは、その前の語）
    p = phrase or ""
    while _TAIL.search(p):
        p = _TAIL.sub("", p)
    m = _RUN_END.search(p)
    if not m:
        return []
    head = m.group()
    if head in _GENERIC:
        m = _RUN_BEFORE_KANA.search(p[: m.start()])
        if not m:
            return []
        head = m.group(1)
    keys = [head]
    k = len(head) - 1
    while k > 0 and char_class(head[k - 1]) == char_class(head[-1]):
        k -= 1
    if 0 < k and len(head) - k >= 2:  # 「相手チーム」→「チーム」
        keys.append(head[k:])
    return keys


def near_reject(a_text, y_title, phrase):
    keys = head_keys(phrase)
    if not keys:
        return "名詞句から名詞を取れない"
    # 境界の規則で落ちる一致しか無いときは、全部の一致で見る（規則どうしを独立に数えるため）
    for i, j in clean_occurrences(a_text, y_title) or occurrences(a_text, y_title):
        window = a_text[max(0, i - NEAR_CHARS) : j + NEAR_CHARS]
        if any(k in window for k in keys):
            return None
    return "名詞句の最後の名詞が Y の近くに無い"


# ---- 規則 6: つないだ所（問う側の問いの Y を名詞句に置き換えても文が壊れないか）
_OPEN = "「『（(【〈《"
_AFTER_OK = re.compile(
    r"^[」』）)】〉》]*(?:は|が|の|を|に|で|と|も|へ|や|から|まで|より|って|、|，|,|？|\?|$)"
)
_NAME_TAIL = re.compile(r"の(?:名前|名)$")


def join_reject(q2, y_core):
    # Y の前は 文の頭・開きかっこ・読点・ひらがな、後ろは（閉じかっこの後の）助詞・読点・文の終わり のときだけ通す
    spots = occurrences(q2, y_core)
    if len(spots) != 1:
        return "Y が問う側の問いにちょうど 1 回でない"
    i, j = spots[0]
    prev = q2[i - 1] if i > 0 else ""
    if prev and not (prev in _OPEN or prev in "、，," or "ぁ" <= prev <= "ゖ"):
        return "Y の前に語が続く（株式会社アダストリア）"
    if not _AFTER_OK.match(q2[j:]):
        return "Y の後ろに語が続く（ジンバブエ共和国）"
    return None


def trim_phrase(phrase):
    # 「長野久義の妻の名前」→「長野久義の妻」（つないだ問いが「妻の名前がサブ司会を…」にならないように）
    return _NAME_TAIL.sub("", phrase)


# ---- 規則 7: 答えが問いに出ている
def lcs_len(a, b):
    # 最長の共通部分文字列の長さ
    best, prev = 0, [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for k, cb in enumerate(b, 1):
            if ca == cb:
                cur[k] = prev[k - 1] + 1
                best = max(best, cur[k])
        prev = cur
    return best


def leak_reject(kind, answer, question):
    na, nq = norm(answer), norm(question)
    if kind in ("年月日", "数"):
        m = re.match(r"[0-9]+", na)
        if m and len(m.group()) >= 3 and re.search(rf"(?<![0-9]){m.group()}(?![0-9])", nq):
            return "答えの数字が問いに出ている"
        return None
    if (
        kind.startswith("名前（") and na and na in nq
    ):  # q4: 名前の答え（2〜3 字が多い）は、そのまま出ていれば落とす
        return "答えの名前が問いに出ている"
    n = lcs_len(na, nq)
    if n >= 4 and n >= 0.6 * len(na):
        return "答えの語句が問いに出ている"
    return None


# ---- 規則 8: 並びの 1 つ（ほかの記事名と「、」「と」などで並んでいる）
_CONN_AFTER = re.compile(r"^(?:\s*[、,，・/／]\s*|と|や|および|及び|ならびに|並びに)")
_CONN_BEFORE = re.compile(r"(?:\s*[、,，・/／]\s*|と|や|および|及び|ならびに|並びに)$")
_WEAK_HEADS = {"関連項目", "関連人物", "関連作品"}  # 見出しの下に並ぶ項目（関係を表さない）
_NUMERIC_TITLE = re.compile(
    r"^[0-9０-９]+(年|月|日|世紀|年代|月[0-9０-９]+日)?$"
)  # 年・日付の記事は並びの相手にしない（syn_q2 と同じ式）


def title_index(titles):
    # 記事名の集まりと、最初の字・最後の字ごとの長さ（長い順）。本文のある位置から始まる / で終わる記事名を探すのに使う
    ts = {t for t in titles if 2 <= len(t) <= 40 and not _NUMERIC_TITLE.match(t)}
    first, last = {}, {}
    for t in ts:
        first.setdefault(t[0], set()).add(len(t))
        last.setdefault(t[-1], set()).add(len(t))
    return (
        ts,
        {k: sorted(v, reverse=True) for k, v in first.items()},
        {k: sorted(v, reverse=True) for k, v in last.items()},
    )


def listed(text, i, j, idx, skip=()):
    # text[i:j] が、ほかの記事名と並んでいるか（「A、B」「A と B」「A・B」）。skip = 相手として数えない記事名（X 自身など）
    ts, by_first, by_last = idx
    m = _CONN_AFTER.match(text[j : j + 6])
    if m:
        p = j + m.end()
        for n in by_first.get(text[p : p + 1], ()):
            s = text[p : p + n]
            if len(s) == n and s in ts and s not in skip:
                return True
    m = _CONN_BEFORE.search(text[max(0, i - 6) : i])
    if m:
        p = i - len(m.group())
        for n in by_last.get(text[max(0, p - 1) : p], ()):
            s = text[max(0, p - n) : p]
            if len(s) == n and s in ts and s not in skip:
                return True
    return False


# ---- 規則 9: 長い数の一部（問う側。年月日・数の答えが、B の本文でもっと長い数の一部としてしか出てこない）
_DIGIT_CHARS = "0123456789０１２３４５６７８９"
# 数の答えの前にこれが続くと長い数の一部（「1億3072万人」の「3072万人」）
_NUM_PREFIX = "億万千兆.,．，"


def number_part_reject(kind, text, answer):
    # 前が数字でなく（数は「億」「万」「千」「兆」「.」「,」「．」「，」でもなく）、後ろも数字でない一致が B に 1 つも無ければ落とす
    if kind not in ("年月日", "数"):
        return None
    for i, j in occurrences(text, answer):
        prev, nxt = text[i - 1 : i], text[j : j + 1]
        if prev and (prev in _DIGIT_CHARS or (kind == "数" and prev in _NUM_PREFIX)):
            continue
        if nxt and nxt in _DIGIT_CHARS:
            continue
        return None
    return "答えが B でもっと長い数の一部（1億3072万人の3072万人）"


# ---- 規則 10: 時点の取り違え（問う側。年月日の答えが、B の本文で「2020年現在」「2024年時点」の形でしか出てこない）
_TIME_POINT = re.compile(r"(?:度末|当時の|末|度|の)?(?:現在|時点)")


def time_point_reject(kind, text, answer):
    if kind != "年月日":
        return None
    spots = occurrences(text, answer)
    if spots and all(_TIME_POINT.match(text, j) for _, j in spots):
        return "答えの年月日が B で「現在」「時点」の前にしか無い（2020年現在）"
    return None


# ---- 規則 11: 年表の前後の記事（たどる側。X と Y の記事名が数字だけ違う = A を読まなくても Y が分かる）
_DIGIT = re.compile(r"[0-9０-９]")


def chrono_reject(x_title, y_title):
    if (
        _DIGIT.search(x_title)
        and _DIGIT.search(y_title)
        and _DIGIT.sub("", x_title) == _DIGIT.sub("", y_title)
    ):
        return "X と Y の記事名が数字だけ違う（1994年の映画 → 1993年の映画）"
    return None


# ---- 規則 12: 並んだ名前の片方（たどる側。A の本文で、かぎかっこの Y の隣に、かぎかっこの別の語が並ぶ。規則 8 は相手が記事名のときだけ）
_CLOSE = {"「": "」", "『": "』"}
_SEP = r"(?:[、・，,\s]|と|や|および)*"  # 区切り（\s は全角の空白も含む）
_Q_AFTER = re.compile(rf"({_SEP})(?:「[^「」\n]+」|『[^『』\n]+』)")
_Q_BEFORE = re.compile(rf"(?:「[^「」\n]+」|『[^『』\n]+』)({_SEP})$")
QUOTE_GAP = 3  # 閉じかっこと隣の開きかっこの間（区切り）の字数の上限


def quoted_listed(text, i, j):
    # text[i:j] が「」『』で囲まれ、前か後ろに区切り（QUOTE_GAP 字まで）だけを挟んで別の「」『』の語がある
    if i < 1 or _CLOSE.get(text[i - 1]) != text[j : j + 1]:
        return False
    m = _Q_AFTER.match(text, j + 1)
    if m and len(m.group(1)) <= QUOTE_GAP:
        return True
    m = _Q_BEFORE.search(text, max(0, i - 1 - 200), i - 1)
    return bool(m and len(m.group(1)) <= QUOTE_GAP)


def quoted_reject(text, spots):
    # 規則 8 と同じ数え方: Y の一致（spots）が全部そう並んでいるときだけ落とす
    if spots and all(quoted_listed(text, i, j) for i, j in spots):
        return "Y が A の本文で、かぎかっこの別の語と並んでいる"
    return None


# ---- 規則 13: 誰と聞くのに人でない（たどる側の問いに「誰」「人物」があるのに、Y の先頭チャンクに人物の印が無い）
_WHO = re.compile(r"誰|人物")
_DASH = r"[-‐‑–—―−〜~]"  # NFKC の後のダッシュ・波ダッシュ（「－」は「-」、「～」は「~」になる）
# 3〜4 桁の年とダッシュが隣り合う（間はかっこを含まない 12 字まで。年の直後の元号のかっこ「1943年（昭和18年）」は 1 つ挟んでよい）
_LIFE = re.compile(
    rf"[0-9]{{3,4}}年(?:\([^()]{{0,12}}\))?[^()]{{0,12}}?{_DASH}|{_DASH}[^()]{{0,12}}?[0-9]{{3,4}}年"
)
_BORN = re.compile(r"[0-9]{3,4}年[^。]{0,20}?生まれ|生年")


def looks_like_person(lead_text):
    # 書き出し PERSON_HEAD_CHARS 字に、かっこの中の生没年（「（1924年8月12日 - 1988年8月17日）」「（? - 1582年）」）か、
    # 「1950年…生まれ」「生年」がある
    t = unicodedata.normalize("NFKC", lead_text or "")[:PERSON_HEAD_CHARS]
    for m in _LIFE.finditer(t):
        if t.count("(", 0, m.start()) > t.count(")", 0, m.start()):  # かっこの中
            return True
    return bool(_BORN.search(t))


def who_reject(hop1_question, lead_text):
    if _WHO.search(hop1_question or "") and not looks_like_person(lead_text):
        return "「誰」「人物」と聞くのに、Y の先頭チャンクに人物の印が無い"
    return None


# ---- 規則 14（q4）: 名前が並びの 1 つ（名前の答えが B の本文で、ほかの名前と並んでいる = どれを聞いているか決まらない）
# 作品（かぎ括弧の中）は規則 12 と同じかぎ括弧の並び。人名・地名・固有名詞は次のどれか（語 = 漢字・カタカナ・英数字の 2 字以上）:
# - 答えの前か後ろに「や」「および」「及び」「並びに」を挟んで語がある
# - 「、」「・」「，」で 3 つ以上並ぶ（答え、語、… / …、語、答え）か、2 つ並んで「ら」「など」「等」「と」で閉じる
# 「、」1 つだけで続く語は見ない（「監督は山田太郎、脚本は…」「…と結婚、翌年…」のように文が続くことが多い）
_NAME_W = r"[一-鿿々〆ヶァ-ヺーA-Za-zＡ-Ｚａ-ｚ0-9０-９]{2,}"
_NAME_SEP = r"[、，,・]"
_NAME_STRONG = r"(?:や|および|及び|並びに)"
_NAME_AFTER = re.compile(
    rf"{_NAME_STRONG}{_NAME_W}|{_NAME_SEP}{_NAME_W}(?:{_NAME_SEP}|ら|など|等|と)"
)
_NAME_BEFORE = re.compile(rf"(?:{_NAME_W}{_NAME_STRONG}|{_NAME_SEP}{_NAME_W}{_NAME_SEP})$")
_NAME_BEFORE_ONE = re.compile(rf"{_NAME_W}{_NAME_SEP}$")
_NAME_CLOSE = re.compile(rf"ら|など|等|{_NAME_SEP}")


def name_listed_at(kind, text, i, j):
    if kind == "名前（作品）":
        return quoted_listed(text, i, j)
    if _NAME_AFTER.match(text, j):
        return True
    head = text[max(0, i - 40) : i]
    if _NAME_BEFORE.search(head):
        return True
    return bool(_NAME_BEFORE_ONE.search(head) and _NAME_CLOSE.match(text, j))


def name_listed_reject(kind, text, answer):
    if not kind.startswith("名前（"):
        return None
    spots = occurrences(text, answer)
    if spots and all(name_listed_at(kind, text, i, j) for i, j in spots):
        return "答えの名前が B の本文でほかの名前と並んでいる"
    return None


# ---- 規則 15（q4）: 疑問詞と答えの種類（問う側の問いが、答えの種類と合わないものを聞いている）
# どの名前でも、時・数を聞く語は合わない。人名に「どこ」、地名に「誰」も合わない。
# 作品・固有名詞の「誰」「どこ」は見ない（役名・愛称・バンド名・会社名では自然なことがある）
_WH_TIME_NUM = (
    "いつ", "何年", "何月", "何日", "何歳", "何人", "何回", "何位", "何枚", "何本", "何作", "何個", "何件",
    "何度", "いくつ", "いくら", "どれくらい", "どのくらい",
)  # fmt: skip
_KIND_BAD_WH = {
    "名前（人名）": (*_WH_TIME_NUM, "どこ"),
    "名前（地名）": (*_WH_TIME_NUM, "誰"),
    "名前（作品）": _WH_TIME_NUM,
    "名前（固有名詞）": _WH_TIME_NUM,
}


def kind_wh_reject(kind, question):
    bad = [w for w in _KIND_BAD_WH.get(kind, ()) if w in (question or "")]
    return f"問う側の問いの「{bad[0]}」が答えの種類（{kind}）と合わない" if bad else None


# %% [markdown]
# ## 問いを読み、機械的な規則（1〜4 と 6〜15）を当てる
#
# 提出用ノートの `[step1.1]`・`[step1.2]`・`[step1.3]`（配布チャンクの取得。インデックスは取らない）だけを実行する。

# %%
# [q2v_2.1 mech]
# 終わった実行をやり直さない（syn_q2 と同じ考え方。2026-11-21）: 保存先に meta.json・dev.jsonl・train.jsonl・flags.jsonl がそろっていれば、
# 重いセル（機械的な規則・読み手・保存）を飛ばし、保存済みの数・種類・例を出して、最後のセルで解放する（止めずに飛ばす）。作り直すなら SYN_ID を変える。
# 読み手に答えさせた分の続きからの再開（控え）は、保存がそろう前の回なので今のまま
SAVED_DIR = os.path.join(WORK_DIR, "syn", SYN_ID)
SAVED = all(
    os.path.isfile(os.path.join(SAVED_DIR, f))
    for f in ("meta.json", "dev.jsonl", "train.jsonl", "flags.jsonl")
)
SAVED_META = None
if SAVED:
    with open(os.path.join(SAVED_DIR, "meta.json"), encoding="utf-8") as f:
        SAVED_META = json.load(f)
    _t = time.gmtime(os.path.getmtime(os.path.join(SAVED_DIR, "meta.json")) + 9 * 3600)
    print(
        f"保存済み（{SAVED_DIR}。問い {SAVED_META['counts']['questions']} 問、保存した時刻 {time.strftime('%Y-%m-%d %H:%M', _t)} JST）。"
        "作り直すなら SYN_ID を変える。重いセル（機械的な規則・読み手・保存）は飛ばし、保存済みの結果を出して解放する"
    )
    # 保存済みの meta と、いまの設定を比べる（違っても止めない。出すのは保存済みの方）
    _now = {
        "src_id": SRC_ID,
        "reader_cache_id": READER_CACHE_ID,
        "seed": SEED,
        "reader": READER,
        "settings.near_chars": NEAR_CHARS,
        "settings.person_head_chars": PERSON_HEAD_CHARS,
        "settings.quote_gap": QUOTE_GAP,
        "settings.n_samples": N_SAMPLES,
        "settings.temperature": SAMPLE_TEMPERATURE,
        "settings.top_p": SAMPLE_TOP_P,
        "settings.max_tokens": SAMPLE_MAX_TOKENS,
        "settings.n_neighbors": N_NEIGHBORS,
        "settings.max_ctx_chars": MAX_CTX_CHARS,
    }
    _old = {
        k: SAVED_META.get("settings", {}).get(k[9:], "<無い>")
        if k.startswith("settings.")
        else SAVED_META.get(k, "<無い>")
        for k in _now
    }
    _diff = [k for k in _now if json.loads(json.dumps(_now[k])) != _old[k]]
    if _diff:
        print("  注意: 保存済みの meta と、いまの設定が違う（出すのは保存済みの方）:")
        for _k in _diff:
            print(f"    {_k}: 保存 {_old[_k]} / いま {_now[_k]}")
if not SAVED:
    import numpy as np

    run_step("step1.1", apply_overrides(STEPS["step1.1"], {"RUN_ID": f"syn/{SYN_ID}/_run"}))
    # 環境の確かめ（GPU が無いと止まる作り）。GPU の無い回（読み手の答えが全部控えにある）は飛ばす
    if torch.cuda.is_available():
        run_step("step1.2")
    run_step("step1.3", apply_overrides(STEPS["step1.3"], {"SELECTED_INDEXES": []}))
    SRC_DIR = os.path.join(WORK_DIR, "syn", SRC_ID)
    OUT_DIR = os.path.join(WORK_DIR, "syn", SYN_ID)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("元:", SRC_DIR, "/ 保存先:", OUT_DIR)

    CHUNK_FILES = sorted(
        f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl")
    )
    CHUNK_OFFSETS = np.load(os.path.join(INDEX_ROOT, "chunk_offsets.npy"))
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

    # 記事名 → 先頭チャンクの chunk_id とチャンクの数（syn_q2 と同じ。記事のチャンクは chunk_id が続いていると見て、使うときに記事名を確かめる）
    t0 = time.time()
    TITLE_FIRST, TITLE_COUNT = {}, Counter()
    for _name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, _name), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                TITLE_COUNT[c["title"]] += 1
                if c["title"] not in TITLE_FIRST or c["chunk_id"] < TITLE_FIRST[c["title"]]:
                    TITLE_FIRST[c["title"]] = c["chunk_id"]
    TITLE_IDX = title_index(TITLE_FIRST)
    print(f"記事 {len(TITLE_FIRST)} 件の表を作った（{time.time() - t0:.0f} s）")

    def article_chunks(title, limit=MAX_ARTICLE_CHUNKS):
        out = []
        for cid in range(TITLE_FIRST[title], TITLE_FIRST[title] + min(TITLE_COUNT[title], limit)):
            c = read_chunk(cid)
            if c["title"] != title:
                break
            out.append(c)
        return out

    _ART = {}

    def article_text(title):
        if title not in _ART:
            _ART[title] = "\n".join(c["text"] for c in article_chunks(title))
        return _ART[title]

    _LEAD = {}

    def lead_text(title):
        # 記事の先頭チャンク（chunk_id がいちばん小さいチャンク）の本文（規則 13）
        if title not in _LEAD:
            c = read_chunk(TITLE_FIRST[title])
            if c["title"] != title:
                raise RuntimeError(f"先頭チャンクの記事名が違う: {title}")
            _LEAD[title] = c["text"]
        return _LEAD[title]

    RECS = []
    for _split in ("dev", "train"):
        with open(os.path.join(SRC_DIR, f"{_split}.jsonl"), encoding="utf-8") as f:
            RECS += [dict(json.loads(line), split=_split) for line in f if line.strip()]
    if len({r["q_id"] for r in RECS}) != len(RECS):
        raise RuntimeError("元の問いに同じ q_id がある")
    print(f"元の問い {len(RECS)} 問 {dict(Counter(r['split'] for r in RECS))}")

    RULES = [
        "記事名の境界",
        "答えの取り方",
        "名詞句と本文の近さ",
        "相互に名前が出る",
        "つないだ所",
        "答えが問いに出ている",
        "並びの 1 つ",
        "長い数の一部",
        "時点の取り違え",
        "年表の前後の記事",
        "並んだ名前の片方",
        "誰と聞くのに人でない",
    ]
    # 規則 14・15（q4）は、元の問いに名前の答え（名前（作品）など）があるときだけ数える（q3 の問いでは表示も保存も前と同じ）
    HAS_NAMES = any(r["answer_kind"].startswith("名前（") for r in RECS)
    if HAS_NAMES:
        RULES += ["名前が並びの 1 つ", "疑問詞と答えの種類"]
    RULE_NO = dict(
        zip(RULES, (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)[: len(RULES)], strict=True)
    )  # 5 は読み手
    N_TRIMMED = 0
    t0 = time.time()
    for r in RECS:
        a, b = read_chunk(r["bridge_chunk_id"]), read_chunk(r["gold_chunk_id"])
        if a["title"] != r["bridge_title"] or b["title"] != r["title"]:
            raise RuntimeError(f"チャンクの記事名が問いの記録と違う: {r['q_id']}")
        y, q2 = r["title"], r["hop2_question"]
        why = {}
        # 名詞句の終わりの「の名前」を取って、つなぎ直す（syn_q2 のつなぎ方 = 問う側の問いの Y を名詞句に置き換える）
        _rejoin = r["question"] == q2.replace(core_title(y), r["hop1_phrase"], 1)
        _p = trim_phrase(r["hop1_phrase"])
        if _rejoin and _p != r["hop1_phrase"]:
            r["hop1_phrase"], r["question"] = _p, q2.replace(core_title(y), _p, 1)
            N_TRIMMED += 1
        # 規則 1
        spots = occurrences(q2, core_title(y))
        if not clean_occurrences(a["text"], y):
            why["記事名の境界"] = "Y が A の本文で長い語の一部"
        elif len(spots) != 1 or embedded(q2, *spots[0]):
            why["記事名の境界"] = "Y が問う側の問いで長い語の一部"
        # 規則 2（記事名の答えの境界もここで見る）
        _w = answer_reject(r["answer_kind"], b["text"], r["answer"])
        if _w:
            why["答えの取り方"] = _w
        # 規則 3
        _w = near_reject(a["text"], y, r["hop1_phrase"])
        if _w:
            why["名詞句と本文の近さ"] = _w
        # 規則 4
        if core_title(r["bridge_title"]) not in article_text(y):
            why["相互に名前が出る"] = "Y の記事に X の名前が無い"
        # 規則 6
        _w = join_reject(q2, core_title(y)) if _rejoin else "つないだ問いを作り直せない"
        if _w:
            why["つないだ所"] = _w
        # 規則 7（つないだ問いで見る）
        _w = leak_reject(r["answer_kind"], r["answer"], r["question"])
        if _w:
            why["答えが問いに出ている"] = _w
        # 規則 8
        _ya = clean_occurrences(a["text"], y) or occurrences(a["text"], y)
        _ab = occurrences(b["text"], r["answer"])
        if head_keys(r["hop1_phrase"])[:1] and head_keys(r["hop1_phrase"])[0] in _WEAK_HEADS:
            why["並びの 1 つ"] = "たどる側の名詞句が見出しの語（関連項目）"
        elif all(
            listed(a["text"], i, j, TITLE_IDX, {r["bridge_title"], core_title(r["bridge_title"])})
            for i, j in _ya
        ):
            why["並びの 1 つ"] = "Y が A の本文でほかの記事名と並んでいる"
        elif (
            r["answer_kind"] == "記事名"
            and len(_ab) == 1
            and listed(b["text"], *_ab[0], TITLE_IDX, {y, core_title(y)})
        ):
            why["並びの 1 つ"] = "答えの記事名が B の本文でほかの記事名と並んでいる"
        # 規則 9・10（問う側。B の本文での答えの出方）
        _w = number_part_reject(r["answer_kind"], b["text"], r["answer"])
        if _w:
            why["長い数の一部"] = _w
        _w = time_point_reject(r["answer_kind"], b["text"], r["answer"])
        if _w:
            why["時点の取り違え"] = _w
        # 規則 11・12・13（たどる側）。規則 12 は規則 8 と同じ Y の一致（_ya）で見る
        _w = chrono_reject(r["bridge_title"], y)
        if _w:
            why["年表の前後の記事"] = _w
        _w = quoted_reject(a["text"], _ya)
        if _w:
            why["並んだ名前の片方"] = _w
        _w = who_reject(r["hop1_question"], lead_text(y))
        if _w:
            why["誰と聞くのに人でない"] = _w
        # 規則 14・15（q4。名前の答えだけ）
        _w = name_listed_reject(r["answer_kind"], b["text"], r["answer"])
        if _w:
            why["名前が並びの 1 つ"] = _w
        _w = kind_wh_reject(r["answer_kind"], q2)
        if _w:
            why["疑問詞と答えの種類"] = _w
        r["why"] = why
    print(
        f"機械的な規則を当てた（{time.time() - t0:.0f} s）。名詞句の「の名前」を取ってつなぎ直した問い {N_TRIMMED}"
    )
    print("規則ごとに、その規則だけで落ちる数 / 順に当てたときに残る数:")
    _left = list(RECS)
    for _rule in RULES:
        _alone = sum(_rule in r["why"] for r in RECS)
        _left = [r for r in _left if _rule not in r["why"]]
        print(f"  {_rule}: 落ちる {_alone} / 残る {len(_left)}")
        for _k, _v in Counter(r["why"][_rule] for r in RECS if _rule in r["why"]).most_common():
            print(f"    {_k}: {_v}")
    MECH_OK = [r for r in RECS if not r["why"]]
    print(f"機械的な規則を全部通った問い: {len(MECH_OK)} / {len(RECS)}")
    print("落とした例（規則ごとに 4 件まで。その規則だけで落ちたもの）:")
    for _rule in RULES:
        _only = [r for r in RECS if list(r["why"]) == [_rule]]
        for r in _only[:4]:
            print(
                f"- [{r['why'][_rule]}] {r['hop1_question']} → {r['title']} ／ {r['hop2_question']} → {r['answer']}"
            )

# %% [markdown]
# ## 読み手（学習済みの回答モデル）に答えさせる
#
# 提出用ノートの `[step7.1]`・`[step7.2]` の頼み方・JSON 形式・vLLM の起動を使う（dpo_sample と同じ読み込み方）。
# たどる側は A と記事 X のほかのチャンク、問う側は B と記事 Y のほかのチャンクを見せる（並びは乱数）。
# 同じ設定で答えさせた分は Drive の控えから読む。答えさせる分が残っていなければ、回答モデルは起動しない。


# %%
# [q2v_3.1 reader]
if not SAVED:
    CACHE_DIR = os.path.join(WORK_DIR, "syn", READER_CACHE_ID)
    os.makedirs(CACHE_DIR, exist_ok=True)
    _READER = {}

    def reader():
        # 回答モデルを起動する（答えさせる分が残っているときだけ呼ぶ。1 回だけ）
        if not _READER:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "答えさせる分が控えに無いのに GPU が無い。L4 のランタイムで実行し直すこと"
                )
            os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")  # 回答モデルの非公開リポジトリを読む
            ns = {"__name__": "__main__"}
            exec(STEPS["step7.1"], ns)  # GENERATOR・answer_prompt・SEED など
            ns["GENERATOR"] = dict(ns["GENERATOR"], **READER, gpu_memory_utilization=0.85)
            # [step7.2] の前提（提出用ノートでは前のステップで定義される）
            ns.update(
                os=os,
                json=json,
                re=re,
                time=time,
                torch=torch,
                RUN_DIR=OUT_DIR,
                reranker=None,
                bm25=None,
                free_gpu=lambda: torch.cuda.empty_cache(),
                write_json=lambda path, v: open(path, "w", encoding="utf-8").write(
                    json.dumps(v, ensure_ascii=False)
                ),
            )
            exec(
                STEPS["step7.2"], ns
            )  # answer_schema・parse_answer・VLLMGenerator を定義し、vLLM を起動する
            from vllm import SamplingParams
            from vllm.sampling_params import StructuredOutputsParams

            _READER.update(
                ns=ns,
                SamplingParams=SamplingParams,
                StructuredOutputsParams=StructuredOutputsParams,
            )
        return _READER

    def contexts_for(title, cid):
        # チャンク cid と、同じ記事のほかのチャンク（chunk_id が近い順に N_NEIGHBORS 件まで、本文の合計 MAX_CTX_CHARS まで）。並びは乱数
        target = read_chunk(cid)
        out, total = [target], len(target["text"])
        first = TITLE_FIRST[title]
        ids = [
            i for i in range(first, first + min(TITLE_COUNT[title], MAX_ARTICLE_CHUNKS)) if i != cid
        ]
        for i in sorted(ids, key=lambda i: (abs(i - cid), i)):
            if len(out) > N_NEIGHBORS:
                break
            c = read_chunk(i)
            if c["title"] != title or total + len(c["text"]) > MAX_CTX_CHARS:
                continue
            out.append(c)
            total += len(c["text"])
        random.Random(f"{SEED}:{cid}").shuffle(out)
        return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in out]

    _CFG = hashlib.sha1(
        json.dumps(
            [READER, N_SAMPLES, SAMPLE_TEMPERATURE, SAMPLE_TOP_P, SAMPLE_MAX_TOKENS]
            + [N_NEIGHBORS, MAX_CTX_CHARS, SHARD_SIZE, SEED],
            sort_keys=True,
        ).encode()
    ).hexdigest()[:8]

    def read_all(jobs, tag):
        # jobs: [(key, 記事名, chunk_id, 問い)] → {key: [[答え, 根拠の chunk_id], ...]}（N_SAMPLES 通り）。
        # 同じ設定（_CFG）で答えさせた分は CACHE_DIR の控えから読む。残りだけ答えさせて、SHARD_SIZE ごとに控えに足す
        done = {}
        paths = sorted(
            glob.glob(os.path.join(glob.escape(CACHE_DIR), f"reader_{tag}_{_CFG}_*.jsonl"))
        )
        for path in paths:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        x = json.loads(line)
                        done[tuple(x["key"])] = x["answers"]
        todo = [j for j in jobs if j[0] not in done]
        print(
            f"{tag}: {len(jobs)} 件のうち、控えにある {len(jobs) - len(todo)} 件 / これから答えさせる {len(todo)} 件"
        )
        n_file = len(paths)
        for si in range(0, len(todo), SHARD_SIZE):
            shard = todo[si : si + SHARD_SIZE]
            g = reader()
            ns = g["ns"]
            t0 = time.time()
            ctxs = [contexts_for(title, cid) for _, title, cid, _ in shard]
            prompts = [ns["answer_prompt"](j[3], c) for j, c in zip(shard, ctxs, strict=True)]
            params = [
                g["SamplingParams"](
                    n=N_SAMPLES,
                    temperature=SAMPLE_TEMPERATURE,
                    top_p=SAMPLE_TOP_P,
                    max_tokens=SAMPLE_MAX_TOKENS,
                    seed=SEED + si + i,
                    structured_outputs=g["StructuredOutputsParams"](json=ns["answer_schema"](c)),
                )
                for i, c in enumerate(ctxs)
            ]
            outs = ns["generator"].llm.chat(
                [[{"role": "user", "content": p}] for p in prompts],
                params,
                use_tqdm=True,
                chat_template_kwargs={"enable_thinking": False},
            )
            rows = [
                {
                    "key": list(j[0]),
                    "answers": [list(ns["parse_answer"](x.text)) for x in o.outputs],
                }
                for j, o in zip(shard, outs, strict=True)
            ]
            path = os.path.join(CACHE_DIR, f"reader_{tag}_{_CFG}_{n_file:03d}.jsonl")
            while os.path.exists(path):
                n_file += 1
                path = os.path.join(CACHE_DIR, f"reader_{tag}_{_CFG}_{n_file:03d}.jsonl")
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                for x in rows:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
            os.replace(tmp, path)
            n_file += 1
            done.update({tuple(x["key"]): x["answers"] for x in rows})
            print(
                f"{tag}: {len(shard)} 件を答えさせた（{time.time() - t0:.0f} s。"
                f"見せたチャンクの数の平均 {sum(map(len, ctxs)) / len(ctxs):.1f}）"
            )
        return {j[0]: done[j[0]] for j in jobs}

    def key1(r):
        return (int(r["bridge_chunk_id"]), r["hop1_question"])

    def key2(r):
        return (int(r["gold_chunk_id"]), r["hop2_question"])

    _j1 = {
        key1(r): (key1(r), r["bridge_title"], int(r["bridge_chunk_id"]), r["hop1_question"])
        for r in MECH_OK
    }
    _j2 = {
        key2(r): (key2(r), r["title"], int(r["gold_chunk_id"]), r["hop2_question"]) for r in MECH_OK
    }
    JOBS1, JOBS2 = [_j1[k] for k in sorted(_j1)], [_j2[k] for k in sorted(_j2)]
    print(
        f"答えさせる数: たどる側 {len(JOBS1)} 件 / 問う側 {len(JOBS2)} 件（1 件につき {N_SAMPLES} 通り）"
    )
    ANS1, ANS2 = read_all(JOBS1, "hop1"), read_all(JOBS2, "hop2")
    for r in MECH_OK:
        y = r["title"]
        r["n1"] = sum(rt_match(y, a) or rt_match(core_title(y), a) for a, _ in ANS1[key1(r)])
        r["n2"] = sum(answer_match(r["answer_kind"], r["answer"], a) for a, _ in ANS2[key2(r)])
        r["ev2"] = sum(c == r["gold_chunk_id"] for _, c in ANS2[key2(r)])
    _h1 = Counter({key1(r): r["n1"] for r in MECH_OK}.values())
    _h2 = Counter(r["n2"] for r in MECH_OK)
    print(f"指定の答えと合った数（{N_SAMPLES} 通りのうち）ごとの件数:")
    print("  たどる側（組ごと）:", {k: _h1[k] for k in range(N_SAMPLES + 1)})
    print("  問う側（問いごと）:", {k: _h2[k] for k in range(N_SAMPLES + 1)})
    print("たどる側で落とした例（問い → 指定した答え / 出た答え）:")
    _seen = set()
    for r in MECH_OK:
        if r["n1"] < N_SAMPLES and key1(r) not in _seen and len(_seen) < 8:
            _seen.add(key1(r))
            print(
                f"- {r['hop1_question']} → {r['title']} / {dict(Counter(a for a, _ in ANS1[key1(r)]))}"
            )
    print("問う側で落とした例:")
    for r in [r for r in MECH_OK if r["n2"] < N_SAMPLES][:8]:
        print(
            f"- {r['hop2_question']} → {r['answer']} / {dict(Counter(a for a, _ in ANS2[key2(r)]))}"
        )

# %% [markdown]
# ## 保存する
#
# 機械的な規則を通り、たどる側・問う側とも `N_SAMPLES` 通り全部が指定の答えだった問いだけを残す。dev / train の分け方は元（syn_q2）のまま。


# %%
# [q2v_4.1 save]
def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


_DROP = ("split", "why", "n1", "n2", "ev2")
if not SAVED:
    FINAL = [r for r in MECH_OK if r["n1"] == N_SAMPLES and r["n2"] == N_SAMPLES]
    DEV = [{k: v for k, v in r.items() if k not in _DROP} for r in FINAL if r["split"] == "dev"]
    TRAIN = [{k: v for k, v in r.items() if k not in _DROP} for r in FINAL if r["split"] == "train"]
    write_jsonl(os.path.join(OUT_DIR, "dev.jsonl"), DEV)
    write_jsonl(os.path.join(OUT_DIR, "train.jsonl"), TRAIN)
    _kept = {r["q_id"] for r in FINAL}
    write_jsonl(
        os.path.join(OUT_DIR, "flags.jsonl"),
        [
            {
                "q_id": r["q_id"],
                "split": r["split"],
                "why": r["why"],
                "n1": r.get("n1"),
                "n2": r.get("n2"),
                "ev2": r.get("ev2"),
                "kept": r["q_id"] in _kept,
            }
            for r in RECS
        ],
    )
    _seq, _left = {}, list(RECS)
    for _rule in RULES:
        _left = [r for r in _left if _rule not in r["why"]]
        _seq[_rule] = len(_left)
    META = {
        "syn_id": SYN_ID,
        "kind": "writer_bridge_verified",
        "src_id": SRC_ID,
        "reader_cache_id": READER_CACHE_ID,
        "seed": SEED,
        "reader": READER,
        "settings": {
            "near_chars": NEAR_CHARS,
            "person_head_chars": PERSON_HEAD_CHARS,
            "quote_gap": QUOTE_GAP,
            "n_samples": N_SAMPLES,
            "temperature": SAMPLE_TEMPERATURE,
            "top_p": SAMPLE_TOP_P,
            "max_tokens": SAMPLE_MAX_TOKENS,
            "n_neighbors": N_NEIGHBORS,
            "max_ctx_chars": MAX_CTX_CHARS,
        },
        "counts": {
            "source": len(RECS),
            "phrase_trimmed": N_TRIMMED,
            "rule_alone": {k: sum(k in r["why"] for r in RECS) for k in RULES},
            "rule_sequential_left": _seq,
            "mech_ok": len(MECH_OK),
            "hop1_all": sum(r["n1"] == N_SAMPLES for r in MECH_OK),
            "hop2_all": sum(r["n2"] == N_SAMPLES for r in MECH_OK),
            "questions": len(FINAL),
            "dev": len(DEV),
            "train": len(TRAIN),
        },
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(META, f, ensure_ascii=False, indent=2)
else:
    # 保存済み: 元の問い・保存した問い・印（flags）・meta から、表示に要るものを読み直す（読み手・配布チャンクは使わない）。
    # 問いの順は元の問いの順（dev → train）= 残った問いの順も、乱数の例の並びも同じになる
    def _read_jsonl(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    META = SAVED_META
    _flags = {x["q_id"]: x for x in _read_jsonl(os.path.join(SAVED_DIR, "flags.jsonl"))}
    RECS = []
    for _split in ("dev", "train"):
        RECS += [
            dict(r, split=_split)
            for r in _read_jsonl(os.path.join(WORK_DIR, "syn", SRC_ID, f"{_split}.jsonl"))
        ]
    for _r in RECS:
        _r.update({k: _flags[_r["q_id"]][k] for k in ("why", "n1", "n2", "ev2")})
    DEV = _read_jsonl(os.path.join(SAVED_DIR, "dev.jsonl"))
    TRAIN = _read_jsonl(os.path.join(SAVED_DIR, "train.jsonl"))
    _saved = {r["q_id"]: r for r in DEV + TRAIN}
    MECH_OK = [r for r in RECS if not r["why"]]
    FINAL = [
        dict(_saved[r["q_id"]], split=r["split"], n1=r["n1"], n2=r["n2"], ev2=r["ev2"])
        for r in RECS
        if _flags[r["q_id"]]["kept"]
    ]
    RULES = list(META["counts"]["rule_alone"])
    RULE_NO = dict(
        zip(RULES, (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)[: len(RULES)], strict=True)
    )  # 5 は読み手
    HAS_NAMES = any(r["answer_kind"].startswith("名前（") for r in RECS)
    _seq = META["counts"]["rule_sequential_left"]

# 規則ごとの数をここでも出す（前のセルの出力は、途中でタブを開き直すと Drive の写しに残らない）
print(
    f"規則ごとの数（{SYN_ID}。元の問い {len(RECS)} 問。その規則だけで落ちる数 / 順に当てたときに残る数。規則 5 = 読み手は次の行）:"
)
for _rule in RULES:
    print(
        f"  {RULE_NO[_rule]}. {_rule}: 落ちる {META['counts']['rule_alone'][_rule]} / 残る {_seq[_rule]}"
    )
    for _k, _v in Counter(r["why"][_rule] for r in RECS if _rule in r["why"]).most_common():
        print(f"      {_k}: {_v}")
print(
    f"機械的な規則を通った {len(MECH_OK)} 問 → たどる側が {N_SAMPLES} 通りとも合う {META['counts']['hop1_all']} / "
    f"問う側が {N_SAMPLES} 通りとも合う {META['counts']['hop2_all']} → 両方 {len(FINAL)}"
)
print(
    f"残った 2 段の問い {len(FINAL)} 問（dev {len(DEV)} / train {len(TRAIN)}）。"
    f"答えのチャンクが Y の先頭チャンク {sum(r['is_lead'] for r in FINAL)} / ほかのチャンク {sum(not r['is_lead'] for r in FINAL)}。"
    f"A が X の先頭チャンク {sum(r['bridge_is_lead'] for r in FINAL)}。"
    f"答えの種類 {dict(Counter(r['answer_kind'] for r in FINAL))}。"
    f"記事 X {len({r['bridge_title'] for r in FINAL})} 種 / 記事 Y {len({r['title'] for r in FINAL})} 種"
)
if FINAL:
    print(
        f"問う側で、根拠に B を選んだ答えの割合: {sum(r['ev2'] for r in FINAL) / (N_SAMPLES * len(FINAL)):.3f}"
    )
if HAS_NAMES:
    # 答えの種類ごとの数（元の問い → 機械的な規則の後 → 読み手の後 = 残った問い）
    _k0, _k1 = Counter(r["answer_kind"] for r in RECS), Counter(r["answer_kind"] for r in MECH_OK)
    _k2 = Counter(r["answer_kind"] for r in FINAL)
    print("| 答えの種類 | 元の問い | 機械的な規則の後 | 残った問い |")
    print("|---|---|---|---|")
    for _k in sorted(_k0, key=lambda k: (k.startswith("名前（"), k)):
        print(f"| {_k} | {_k0[_k]} | {_k1[_k]} | {_k2[_k]} |")
if len(FINAL) < MIN_QUESTIONS:
    print(
        f"注意: {len(FINAL)} 問で、決めた線 {MIN_QUESTIONS} に届かない。規則をどうするかを相談する"
    )
print(
    f"\n質の確かめに読む例（train 側から乱数で {N_EXAMPLES} 問。線 = 20 問読んで、たどる側が正しいもの 15 問以上・問う側が正しいもの 15 問以上）:"
)
# 例は train 側だけから選ぶ（2026-11-21: dev は手元の物差しに使うので読まない。q4x の書き出しに dev の例が 40 問中 9 問あった）
_ex = [r for r in FINAL if r["split"] == "train"]
random.Random(SEED + 6).shuffle(_ex)
if HAS_NAMES:
    # 名前の新しい種類・いまの種類を交互に並べ、それぞれの中は種類ごとに順に 1 問ずつ（新しい種類が先）。
    # どの種類の例も最初の 20 問に出て、新しい種類が 20 問の半分（新しい種類の問いが 10 問以上あれば）
    _by_kind = {}
    for _r in _ex:
        _by_kind.setdefault(_r["answer_kind"], []).append(_r)
    _order_new = sorted(k for k in _by_kind if k.startswith("名前（"))
    _order_old = sorted(k for k in _by_kind if not k.startswith("名前（"))

    def _round_robin(kinds):
        return [
            _by_kind[k][i]
            for i in range(max((len(_by_kind[k]) for k in kinds), default=0))
            for k in kinds
            if i < len(_by_kind[k])
        ]

    _nw, _ol = _round_robin(_order_new), _round_robin(_order_old)
    _ex = [r for i in range(max(len(_nw), len(_ol))) for r in _nw[i : i + 1] + _ol[i : i + 1]]


def around(text, s, width=60):
    k = text.find(s)
    return text[: width * 2] if k < 0 else text[max(0, k - width) : k + len(s) + width]


if SAVED:
    print("（保存済みから出すので、A・B の本文の抜き書きは省く。配布チャンクを読み込んでいない）")
for _n, _r in enumerate(_ex[:N_EXAMPLES], 1):
    print(
        f"{_n}. {_r['question']} → {_r['answer']}（{_r['answer_kind']}。Y の{'先頭' if _r['is_lead'] else 'ほかの'}チャンク）"
    )
    print(f"   たどる側: {_r['hop1_question']} → {_r['title']} ／ 問う側: {_r['hop2_question']}")
    if not SAVED:
        print(
            f"   A（{_r['bridge_title']}）: …{around(read_chunk(_r['bridge_chunk_id'])['text'], _r['title'])}…"
        )
        print(
            f"   B（{_r['title']}）: …{around(read_chunk(_r['gold_chunk_id'])['text'], _r['answer'])}…"
        )
print(f"\nSYN_Q2V DONE {SYN_ID} {len(FINAL)}")

# %% [markdown]
# ## 終わったらランタイムを解放する
#
# 結果は Drive に保存済み。出力が Drive のノートに保存されるのを待ってから、ランタイムを解放する（GPU の課金を止める）。
# 途中のセルがエラーで止まったときも解放する（`_release_on_error`）。止めたいときは `AUTO_RELEASE = False`

# %%
# [q2v_5.1 release]
# 保存のセルの出力が Drive の写しに残らなかったときのために、終わりの目印をここでも出す
if globals().get("FINAL") is not None:
    print(f"SYN_Q2V DONE {SYN_ID} {len(FINAL)}")
if globals().get("AUTO_RELEASE"):
    release_runtime("SYN_Q2V の全部のセルが終わった")
