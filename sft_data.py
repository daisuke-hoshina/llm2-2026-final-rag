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
# # 回答 LLM の追加学習: 学習データを作る
#
# 計画は repo の `sft-plan.md`。使用可能データ（JSQuAD / JaQuAD / NIILC、v3 は TyDi QA の日本語 YES/NO）の問いに、
# **提出用ノートと同じ検索**をかけて資料 10 件を付け、機械的にラベルを付ける。
#
# ## 使い方
#
# 1. ランタイムのタイプ: **L4 か A100**、ランタイムのバージョン **2026.07**
# 2. **Ctrl+F9**。初回はインストール後に自動で再起動する → **もう一度 Ctrl+F9**
# 3. 最後のセルに `SFT_DATA DONE` が出たら終わり。途中で切れても、もう一度 Ctrl+F9 すれば
#    保存済みのシャードは飛ばして続きから作る
#
# ## ルール上の注意
#
# - データの取得元は使用可能データセット一覧の URL のみ（コミットを固定）
# - ラベルは機械的に作る: 正解文字列を含む最上位の資料を根拠にし、どの資料にも無い問いは除く
#   YES/NO の問い（TyDi）は、正解を「はい」「いいえ」とし、元の記事と同じタイトルの最上位の資料を根拠にする（無ければ除く）
#   （一覧の資料が推奨する「解答を含むチャンクが検索上位に来るかで絞る」手順）
# - コンペの質問ファイルは読み込まない（[step2.1] の後で、読み込んだ質問がすべて学習用か確かめて止める）
# - JEMHopQA は手元評価に使うので、ここでは使わない
# - データの処理はすべてこの Colab 上で行う（ルール 6.2）。実行するのは本人

# %%
# [sft0.1 setup]
import glob
import hashlib
import importlib.metadata as md
import json
import os
import random
import re
import time
import unicodedata
import urllib.request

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


LOG_PATH = "/content/sft_data_steps.log"
# True: 最後のセルまで終わったとき・途中のセルがエラーで止まったときに、ランタイムを解放する（GPU の課金を止める）。
# 保存先は Drive なので、解放しても結果は残る。False: 解放しない（続けて同じランタイムを使うとき）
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
    # 提出用ノートの [step0.1] は vLLM の wheel を GitHub のリリース（github.com/.../releases/download/...）から取る。
    # 2026-11-08 にこの URL がプログラムからは 504 を返し続けた（ブラウザからは取れた）。同じファイルを
    # GitHub API のリリースの入口から取り、API が示す SHA-256 と照らしてから Drive に保存し、以後はそこから入れる
    # （中身が同一なので、入る版は提出時と同じ）。提出用ノート自体は変えない
    import hashlib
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
    raise RuntimeError("GPU が無い。ランタイムのタイプで L4 か A100 を選ぶこと")
if not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError(
        f"torch が CUDA {torch.version.cuda} 向けになっている。ランタイムのバージョンを 2026.07 にすること"
    )
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

if (installed("vllm") or "").startswith("0.26.0") and installed("sudachidict-core"):
    print("インストール済み。続行する")
    # ここから先のセルがエラーで止まったら解放する（インストール直後の再起動の回には掛けない）
    for _cb in list(get_ipython().events.callbacks["post_run_cell"]):
        if getattr(_cb, "__name__", "") == "_release_on_error":
            get_ipython().events.unregister("post_run_cell", _cb)
    get_ipython().events.register("post_run_cell", _release_on_error)
else:
    run_step(
        "step0.1", cached_wheel_step(STEPS["step0.1"])
    )  # 提出用ノートと同じ版を入れる（検索の数値を提出時とそろえるため）
    print("インストール完了。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

# %% [markdown]
# ## 設定

# %%
# [sft1.1 config]
SFT_DATA_ID = "q2wc"  # 2026-11-23 07:20 から既定は q2wc = q2w の train を C の並び（_RUN050C）で取り直す（q3hc は同じノートの写しで。dt1 に戻せば前の既定）。
# 2026-11-22 14:12〜2026-11-23 07:20 の既定は dt1 = syn_date の年月日の問い（syn/d1 の train）を run048 の並びで。
# 2026-11-22 12:40〜14:12 の既定は q2wp = run048 の並び（選ぶ役 b34-t1）で q2w を取り直す（q4x に戻せばその前の既定）。
# 2026-11-21 16:50〜2026-11-22 の既定は q4x（ふるいの結果 train 1,999 問。q3h に戻せばその前の既定）。保存先 WORK_DIR/sft/<SFT_DATA_ID>/。作り直すときは変える。v1 = Ruri 単体の検索（run004）、v2 = 4 種の検索 + RRF + リランカー（run007/008 と同じ）、
# v3-yesno = TyDi QA の日本語 YES/NO 問題だけ（検索は v2 と同じ。学習ノートで v2 と合わせて使う）
# v5-awqa = auto-wiki-qa（cl-nagoya。Wikipedia から機械生成した問い）だけ。学習ノートで v1 と合わせて使う
# v6-jemhop = JEMHopQA train のうち、手元評価に使わない問い（正解記事のどれかがコーパスに無いもの）だけ
# d1 = DPO 1 周目の問い。d2 = DPO 2 周目の問い（d1 と重ならない awqa / JSQuAD + JEMHopQA は d1 と同じ 762 問）
# m1 = auto-wiki-qa の問いを 2 つつないで機械的に作った 2 段の問い（load_mh_synth。数え方は mh_count ノート）
# d3 = DPO 3 周目の問い（m1 と合わせて使う）。d1/d2 と重ならない awqa / JSQuAD + JEMHopQA（手元評価の train 半分も足す）。検索は run017 と同じ HOP2Q after_top1。
#   run017 が本番で −0.045 だったので取りやめ（Drive に途中のシャードが残っていても使わない）
# d4 = DPO 3 周目の問い。d3 + m1 の 2 段の合成問いを 1 回で作る。検索は run016 と同じ（HOP2Q なし）
# d5 = DPO 4 周目の問い。作り方は d4 と同じ（d1/d2/d4 と重ならない awqa / JSQuAD + JEMHopQA half + 2 段の合成問い）。
#   違いは検索だけ: run020 と同じ HOP2Q tail（2 段目の資料を 7〜10 位に入れる）。回答モデルを本番と同じ資料の並びで学習するため
# c1 = 比較の問いだけ（2026-11-11 合意。batch046 で比較の正解がほぼ 5 割 = 1 位の人か「はい」を答えるだけと分かったため）。
#   syn_mech の m1 の train 側（配布チャンクから機械的に作った「A と B では、どちらが先に生まれましたか → 名前」
#   「同じ年に生まれましたか → はい・いいえ」）。はい・いいえは半分ずつにそろえる。検索は d5 と同じ run020。
#   手元評価に使う問い（m1 の dev / dev_rest、JEMHopQA の 328 問）と記事が重なる問いは使わない。
#   組は dpo_sample が答えさせずに作る（良い答え = 正解、悪い答え = もう 1 人 / 逆の はい・いいえ）
# m2 = 「誰の事実か」を追う 2 段の問いだけ（2026-11-15 合意。an_jem_batch060 で、資料がそろっていても別の人・会社の同じ種類の値を写すと分かったため）。
#   syn_m2 が配布チャンクから機械的に作った問い（作品 → 人物・人物 → 家族・人物 → 事務所 × 生まれた年・出身地・所属事務所・本社の所在地・設立年）。
#   検索は run026 と同じ（BRIDGE を全問に。2 段の問いなので判定器は通さない）。答えの資料（Y のチャンクで正解を含む最上位）と X の資料が 10 件にあり、
#   答えの資料以外のチャンクに同じ種類の別の値（問いごとの value_re で取る）がある問いだけ使う。答えの資料の順位は検索のまま
# m2r = 逆向きの 1 段の問い（2026-11-16 合意）。syn_m2 の m2r が、m2b・m2c の 2 段の問いに出てくる人物について、同じ値をその人自身に問う形で
#   作った問い（「関根麻里の父は何年生まれですか？」に対して「関根麻里は何年生まれですか？」）。検索は m2 と同じ（BRIDGE を全問に）=
#   2 段の組と同じ資料の並び（1 位がその人の資料、2 位に BRIDGE が置いた別の記事）で、1 位の値が正しい問いになる。
#   m2b の組（答えの資料が 2 位のものが 85%）と対にして学習する。答えの資料（その人のチャンクで正解を含む最上位）が 10 件にあり、
#   ほかのチャンクに同じ種類の別の値がある問いだけ残す。最後に、答えさせずに組を作って dpo_train が読む形で保存する
#   （良い答え = 正解と答えの資料、悪い答え = 答えの資料より下でいちばん上にある別の値とその資料。答えの資料が 1 位の問いだけ）
# m2e = いまの検索（run037 = 最高 0.60797）で作り直した 2 段の問い（2026-11-18 合意。回答モデルを、いまの検索の資料の並びで学習し直すため）。
#   問いは m2b と m2c を合わせたもの（同じ文の問いは最初の 1 つだけ。bridge_data の b2 / b3 と同じ 1,170 問）。検索だけが m2b・m2c と違う:
#   2 つ目の記事を、学習した選ぶ役（qwen3.5-0.8b-rag-bridge@f893eba3）が選ぶ（m2b・m2c は rerank = 3 割の問いで別の記事を選んでいた）。
# m2f = m2e と同じ問いを、新しい最高 run040（0.61130）の検索で作り直す（2026-11-18 13:00 JST 合意。m2e は実行したが使わない）。
#   m2e との違いは検索の 2 か所だけ: 1 位の資料の記事も 2 つ目の記事の候補に入れる（BRIDGE_TOP1）・その形で学習した選ぶ役（@3200c314）。
#   残す条件は m2 と同じ。条件から外れた問い（同じ種類の別の値が資料に無い）も dpo_sample が一緒に答えさせる
# q2w = 書き手（問いを書くように学習した Qwen3.5-0.8B の派生モデル）で配布チャンクから作った 2 段の問い（2026-11-18 合意）。
#   syn_q2v ノートの q2w の train（dev は物差しに残すので読まない）。たどり方が 7 つの型の外にあり、答えが記事 Y の先頭チャンク以外にもある。
#   検索は m2f と同じ（run040）。同じ種類の別の値を探す正規表現は無いので、残す条件は名前を答える問い（m2d）と同じ =
#   X の資料と答えの資料（Y のチャンクで正解を含む最上位）が 10 件にあれば使う
# q3w = q2w と同じ作りの問いを増やしたもの（2026-11-20 合意。回答モデルの 2 周目の学習用）。syn_q2 の q3（2 段の問い 16,179 問）を syn_q2v が q2w と同じ規則・
#   同じ読み手でふるった q3w の train（dev は読まない）。検索・残す条件は q2w と同じ（run040）。元のモデルに答えさせるのは dpo_sample
# q3x = q3w に、syn_q2v の規則 9〜13（長い数の一部・時点の取り違え・年表の前後の記事・並んだ名前の片方・誰と聞くのに人でない）を足して
#   ふるい直した問い（2026-11-20、ユーザーの決定。q3w の質の読みで たどる側が線に届かなかったため）。q3x の train を読む。残す条件は q3w と同じ。
#   検索 = いまの最高の並び（run040 = run043 の検索。BRIDGE_SECOND なし）。
#   経緯: 13:05 に C の並び（run040 + `BRIDGE_SECOND` = 選んだ記事の点が 2 番目のチャンクも 3 位に置く）にしたが、14:30 に戻した
#   （ユーザーの決定。C が JEMHopQA の線に当たった = batch090、回答モデルを固定して em −5・2 段 −6 / 53）。C の並びで途中まで作った
#   シャードは、Drive のフォルダ sft/q3x を sft/q3x_sec に改名してよけた。保存先は SFT_DATA_ID だけで決まるので、改名を忘れて
#   同じ ID のまま回すと、下の確かめ（check_retrieval_record）が [step1.3] の前で止める
# q3h = 書き手の 1 段の問い（2026-11-21、ユーザーの決定）。q3x と同じ syn/q3x/train.jsonl の各行から、2 段目の問い hop2_question
#   （記事 Y の名前が入った 1 段の問い。syn_q2 が Y のチャンク B から書き、syn_q2v の読み手が 8 通りとも answer を答えたもの）を取り、
#   いまの検索の並び（run040 = q3x と同じ）にかける。正解 = その行の answer、根拠 = Y のチャンクで正解を含む最上位（q3x の「答えの資料」と
#   同じ決め方。10 件に無ければ使わない）。たどる側の記事 X は無い = X の資料の確かめはしない（bridge_title = None。m2_check の x_in は常に True）。
#   問う値（年月日・数・名前（記事名））は行の answer_kind のまま。m2 の bridge_kind は「1 段」（まとめの表が問う値ごとになる）、
#   答えのチャンクが Y の先頭かは m2 の place に残す。同じ文の問い（同じ Y の同じ問いが別の X の行から来たもの）は、ほかの ID と同じく最初の 1 つだけ。
#   dpo_sample が m2b に答えさせ、間違いから組を作る（いまの 1 段の守りの組 m2r-dpo3r2 = 正解から作った組・検索 run026 の置き換え）。
#   時間の見込み: q3x（1,723 問、L4）は [sft2.1] 1,626 秒・[sft3.1] 7,202 秒（計 147 分）。q3h の問いは 1,723 以下（同じ文をまとめた後）
#   なので、L4 で 2.5 時間以内
# q4x = 書き手の 2 段の問いに答えの種類を足したもの（2026-11-21、ユーザーの決定「答えの種類を増やす」）。syn_q2 の q4 を syn_q2v が
#   q3x の規則 + 規則 14・15 でふるった q4x の train を読む。作り・検索（run040）・残す条件は q3x と同じ。問う値は行の answer_kind のまま
#   = 新しい種類「名前（作品）」「名前（人名）」「名前（地名）」「名前（固有名詞）」は「名前」で始まるので、dpo_sample は完全一致で正誤を決める
#   （記事名の答えの「名前（記事名）」と同じ）。まとめの表は問う値ごとに行が増える。
#   ふるいの結果（2026-11-21 16:49）: 2,492 問（dev 493 / train 1,999）。読むのは train の 1,999 問。
#   時間の見込み（L4）: 2〜3 時間（2 段の q3x 1,723 問 = 147 分の割合なら約 170 分、q3h の 500 問あたり約 1,750 秒の割合なら約 117 分）
# q2wp = q2w を、run048（最高 0.68106、410 / 602）の検索の並びで取り直したもの（2026-11-22 12:40 ごろ、ユーザーの決定）。
#   いまの回答モデル q2wr は、q2w（run040 の並び = 選ぶ役 b3-t1）の 10 件から作った組で学習した。q2wp は並びだけを run048 に替える =
#   検索は _RUN048（_RUN040 の選ぶ役 BRIDGE_QWEN_MODEL の revision だけを b34-t1 = 1813098a にしたもの）。
#   問いの出どころ（syn/q2w の train。dev は読まない）・残す条件・保存の形は q2w とまったく同じ。保存先は sft/q2wp（sft/q2w は読まない・書かない）。
#   時間の見込み（L4）: q2w（927 問、2026-11-19）は最初のセルの開始 08:08 → 最後のセルの終わり 09:45 = 97 分。選ぶ役の大きさは同じなので 1.5〜2 時間
# dt1 = 年月日を答える問い（2026-11-22、ユーザーの決定）。syn_date ノートが配布チャンクから機械的に作った syn/d1 の train（dev は年月日の物差しに
#   残すので読まない）。1 段の date1（「X の生年月日はいつですか？」→ 括弧を除いた「1992年8月20日」）・year1（「X は何年に生まれましたか？」→「1992年」）と、
#   2 段の date2（「『X』の監督の生年月日はいつですか？」）が 1 つのファイルに混ざっている。検索は q2wp と同じ _RUN048。
#   ID を "d1" にしないのは、"d1" が DPO 1 周目の問い（上の d1。d2〜d5 が sft/d1 の問いを除く）で使用済みのため。
#   本文は年月日を「1992年〈平成4年〉8月20日」と書くので、正解の字が資料にそのまま無い。そこで根拠（答えの資料）は、
#   正解の資料 = 行の gold_chunk_ids（答えの記事の先頭チャンク）が 10 件にあり、その本文に探す字があるもの。
#   探す字は date1・date2 = 行の raw_date（本文での元の字）、year1 = 行の answer（「1992年」）。2 段は X の資料も 10 件にあるときだけ使う。
#   1 段の行には single_hop を付ける（X を見ない。q3h と同じ）。まとめには種類ごとの数と答えの資料の順位だけを出す（問いの例は出さない）
# q2wc・q3hc = C の並びで回答モデルを学習し直すための問い（2026-11-23、ユーザーの決定 = NEXT_SESSION の「案 3」）。
#   C = 選んだ 2 つ目の記事の、点が 2 番目に高いチャンクも 3 位に置く（`BRIDGE_SECOND`。評価の土台 Copy of rag_baseline にあるコード）。
#   C は規則の 2 段 dev で +0.041 ± 0.012 だが、人の 2 段で −6（前の 3 位 = 元の質問でのリランク 2 位を 4 位に押し下げ、回答モデルが 4 位より下を読まない）。
#   そこで C の並びで学習し直す: 2 段の問いだけでなく 1 段の問いも C の並びで取り直す（押し下げられた資料 = 4 位に答えがある例を学習に入れる）。
#   検索 = _RUN050C（run050 の検索 = run048 + BRIDGE_MAX_CHUNKS 100、に BRIDGE_SECOND を足したもの）。
#   q2wc = q2wp と同じ問い（syn/q2w の train。dev は読まない）・同じ残す条件で、検索だけ _RUN050C。保存先 sft/q2wc（sft/q2wp は読まない・書かない）
#   q3hc = q3h と同じ問い（syn/q3x の train の各行の 2 段目の問い hop2_question = 書き手の 1 段の問い）・同じ残す条件で、検索だけ _RUN050C。保存先 sft/q3hc
#   まとめに足す数（この 2 つの ID だけ。前の ID の出力は変えない）: 答えの資料（正解を含む最上位。q2wc は Y のチャンク）の順位を
#   1 位・2 位・3 位・4 位・5〜10 位・無い に分けた表と、3 位に置いたのが「2 番目のチャンク」だった問いの数・そのうち答えの文字列を含む数
#   （提出用ノートの BRIDGE_LOG の second_chunk を、この 2 つの ID だけ行に残す = 行の bridge_c）。
#   時間の見込み（L4）: q2wp（927 問）97 分・q3h（1,714 問）76 分に、チャンク 100 の分（[step6.1] が 1.09〜1.26 倍）を足して、
#   q2wc 約 105〜125 分・q3hc 約 85〜100 分（A100 でもリランカーが律速なのでほぼ同じ）
# c2 = 種類を広げた比較の問い（2026-11-19 合意の N1。syn_cmp ノートの m3 の train 側 = 人物 2 人の生年・没年・出身の都道府県・血液型・身長・職業を
#   見比べる問い 14 種類。名前を答える問いは答えの人が 1 人目・2 人目で半分ずつ、はい・いいえは種類ごとに半分ずつ）。
#   検索は run040 + `PAIR`（問いに出てくる 2 記事のチャンクを、問いに出てくる順に 1 位と 2 位に置く）= 本番で使う並びで回答モデルを学習するため。
#   残す条件は c1 と同じ（2 人の先頭チャンクが両方 10 件にある）。根拠 = 名前の問いは答えの人の先頭チャンク、はい・いいえは 2 つのうち上位のもの。
#   組は dpo_sample が回答モデルに答えさせて作る（c1 のように答えさせずに作ることはしない）。
#   一緒に、JEMHopQA の手元評価の train 半分の比較の問い（jem_cmp）も検索にかける。これは PAIR が拾う記事を数えるためだけで、ラベルは付けない（学習に使わない）
SMOKE = False  # True: 試運転（各データから少しだけ）。保存先は <SFT_DATA_ID>-smoke
SEED = 0
SHARD_SIZE = 500  # このくらいずつ検索して保存する（途中で切れても続きから）
# リランカーに一度に渡す組の数。提出用ノートは 4（1 問 100 件を 25 回に分けて呼ぶ）で、GPU を変えても速くならない
# （v5-awqa: L4 410 秒 / A100 390 秒 per 500 問）。学習データ作りでだけ大きくする。提出用ノートは変えない
RERANK_BATCH_SIZE = 64

# SFT_DATA_ID ごとに作る元データ。v1/v2 は ["jsquad", "jaquad", "niilc"]
PRESETS = {
    "v1": ["jsquad", "jaquad", "niilc"],
    "v2": ["jsquad", "jaquad", "niilc"],
    "v3-yesno": ["tydi_yesno"],
    "v5-awqa": ["awqa"],
    "v6-jemhop": ["jemhopqa"],
    # d1 = DPO 用の問い（dpo_sample ノートが回答モデルに答えさせる）。SFT に使った問いは除く（覚えていて全問正解になるため）
    "d1": ["awqa", "jsquad", "jemhopqa"],
    "d2": ["awqa", "jsquad", "jemhopqa"],
    "m1": ["mh_synth"],
    "d3": ["awqa", "jsquad", "jemhopqa"],
    "d4": ["awqa", "jsquad", "jemhopqa", "mh_synth"],
    "d5": ["awqa", "jsquad", "jemhopqa", "mh_synth"],
    "c1": ["syn_cmp"],
    "c2": ["syn_cmp", "jem_cmp"],  # jem_cmp = PAIR の当たり方を数えるだけの問い（ラベルなし）
    "m2": ["syn_comp2"],
    "m2b": ["syn_comp2"],  # m2 と同じ作り方で、m1 の dev / dev_rest の記事も使った問い（syn/m2b）
    "m2c": [
        "syn_comp2"
    ],  # m2b にたどり方（相方・師事・親会社）と問う値（血液型・身長・没年）を足した問い（syn/m2c。2026-11-15 合意）
    # m2d = 名前を答える 2 段の問い（syn/m2d。「『X』の監督の妻は誰ですか？」。2026-11-16 合意）。名前には「同じ種類の別の値」を探す
    # 正規表現が無いので、X の資料と答えの資料（Y のチャンクで答えの名前を含むもの）が 10 件にあれば使う
    "m2d": ["syn_comp2"],
    "m2r": ["syn_comp2"],  # 逆向きの 1 段の問い（syn/m2r）
    "m2e": ["syn_comp2"],  # m2b + m2c の問いを、run037 の検索で作り直す
    "m2f": ["syn_comp2"],  # m2e と同じ問いを、いまの検索（run040）で作り直す
    "q2w": ["syn_comp2"],  # 書き手で作った 2 段の問い（syn/q2w）。検索は run040
    "q3w": ["syn_comp2"],  # q2w と同じ作りで増やした 2 段の問い（syn/q3w）。検索は run040
    "q3x": ["syn_comp2"],  # q3w に規則 9〜13 を足した 2 段の問い（syn/q3x）。検索は run040
    "q3h": [
        "syn_comp2"
    ],  # q3x の各行の 2 段目の 1 段の問い（syn/q3x の hop2_question）。検索は run040
    "q4x": ["syn_comp2"],  # q3x に答えの種類を足した 2 段の問い（syn/q4x）。検索は run040
    "q2wp": ["syn_comp2"],  # q2w と同じ問い（syn/q2w）。検索だけ run048
    "q2wc": ["syn_comp2"],  # q2w と同じ問い（syn/q2w）。検索だけ C の並び（_RUN050C）
    "q3hc": [
        "syn_comp2"
    ],  # q3h と同じ問い（syn/q3x の hop2_question）。検索だけ C の並び（_RUN050C）
    "dt1": ["syn_comp2"],  # 年月日を答える問い（syn/d1。1 段と 2 段が混ざる）。検索は run048
}
# SFT_DATA_ID ごとの検索設定の上書き（提出用ノートの [step1.1] の 1 行代入）。
# m1 = batch026 で em が上がった HOP2Q after_top1（2 段目の資料を 2〜5 位に入れる）。学習時の資料の並びを本番に合わせる
_HOP2Q_TOP1 = {"HOP2Q": True, "HOP2Q_POSITION": "after_top1"}  # = run017
# d5 = run020（最高 0.47342）と同じ検索。Copy of rag_baseline の中身によらず run020 になるよう、2 段目に関わる切り替えをすべて書く
_RUN020 = {
    "HOP2Q": True,
    "HOP2Q_POSITION": "tail",
    "HOP2": False,
    "MULTIHOP_LLM": False,
    "MULTIHOP_THINK": False,
    "QWEN_RERANK": False,
}
# m2 = run026（最高 0.48339）の検索。2 段の問いだけなので BRIDGE は全問に（判定器 r1 を通さない = 判定器が 2 段とみた問いの並び）
_RUN026 = {
    **_RUN020,
    "BRIDGE": True,
    "BRIDGE_ROUTER": None,
    "BRIDGE_PICK": "rerank",
    "BRIDGE_CHUNK": "rerank",
}
# m2e = run037（最高 0.60797）の検索。判定器なし（全部の問いに 2 つ目の記事のチャンクを 2 位に置く）・学習した選ぶ役・置くのは最も高いチャンク 1 件。
# BRIDGE_QWEN_MODEL は提出用ノート（run037）と同じ値。[step6.1] の中で選ぶ役（vLLM）がシャードごとに動く
_RUN037 = {
    **_RUN026,
    "BRIDGE_PICK": "qwen",
    "BRIDGE_QWEN_MODEL": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-bridge",
        "revision": "f893eba3f160b6348906e9d475ec3dbd76662575",
        "max_model_len": 4096,
        "max_new_tokens": 64,
        "gpu_memory_utilization": 0.4,
    },
    "BRIDGE_LEAD": False,
    "BRIDGE_TOP1": False,
}
# m2f = run040（最高 0.61130）の検索 = run037 + 1 位の資料の記事も 2 つ目の記事の候補に入れる + その形で学習し直した選ぶ役 b3-t1。
# BRIDGE_QWEN_MODEL は提出用ノート（run040）と同じ値
_RUN040 = {
    **_RUN037,
    "BRIDGE_QWEN_MODEL": {
        **_RUN037["BRIDGE_QWEN_MODEL"],
        "revision": "3200c3148a587f1247a32c623c3b801891c32185",
    },
    "BRIDGE_TOP1": True,
}
# q2wp = run048（最高 0.68106）の検索 = run040 の選ぶ役 b3-t1 を b34-t1 に替えただけ（ほかの検索の設定は run040・run043 と同じ）。
# BRIDGE_QWEN_MODEL は提出用ノート（run048）と同じ値
_RUN048 = {
    **_RUN040,
    "BRIDGE_QWEN_MODEL": {
        **_RUN040["BRIDGE_QWEN_MODEL"],
        "revision": "1813098a8facfc7b7d9ef86884929ec64a17a600",
    },
}
# q2wc・q3hc = C の並び（2026-11-23）: run050 の検索（run048 + 2 つ目の記事から採点するチャンク 30 → 100）に、
# 選んだ記事の点が 2 番目に高いチャンクも 3 位に置く BRIDGE_SECOND を足したもの（どちらも土台の [step1.1] の 1 行の代入）
_RUN050C = {**_RUN048, "BRIDGE_MAX_CHUNKS": 100, "BRIDGE_SECOND": True}
PRESET_RETRIEVAL = {
    "m1": _HOP2Q_TOP1,
    "d3": _HOP2Q_TOP1,
    "d5": _RUN020,
    "c1": _RUN020,
    "m2": _RUN026,
    "m2b": _RUN026,
    "m2c": _RUN026,
    "m2d": _RUN026,
    "m2r": _RUN026,
    "m2e": _RUN037,
    "m2f": _RUN040,
    "q2w": _RUN040,
    "q3w": _RUN040,
    "q3x": _RUN040,  # 13:05〜14:30 は {**_RUN040, "BRIDGE_SECOND": True}（C の並び。上の q3x の説明）
    "q3h": _RUN040,
    "q4x": _RUN040,
    "q2wp": _RUN048,
    "q2wc": _RUN050C,
    "q3hc": _RUN050C,
    "dt1": _RUN048,
    "c2": {**_RUN040, "PAIR": True},
}  # d4 は上書きなし = run016
# m2r: この 2 段の問いを親に持つ逆向きの問いだけ使う（DPO で m2b の組と対にするため）。たどり始めの人 X の問い・
# 答えの記事の人 Y だけの問いを、それぞれこの数まで（SEED の乱数。検索の時間を 1 シャードに収める）
M2R_PARENT = "m2b"
M2R_PER_ROLE = 250
# m2r の組の保存先（WORK_DIR/dpo/<名前>）と、合わせて学習する m2b の組を作ったモデル（dpo_train の元のモデルと同じでないと止まる）。
# 組は正解から作るのでモデルによらないが、dpo_train は保存先ごとに「組を作ったモデル = 元のモデル」を確かめる
M2R_PAIR_TAG = "m2r-dpo3r2"
M2R_BASE = {
    "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
    "revision": "866bf9ebc7cede77c255b82923dff63286bfe256",
}
# 書き手で作った 2 段の問いか（syn_q2・syn_q2v の行の形。split・kind・bridge_kind・attr・value_re が無い）。
# q3h は同じ形の行（syn/q3x）から 2 段目の 1 段の問いを取る。q2wp は q2w の行（syn/q2w）をそのまま使う
Q2 = SFT_DATA_ID in {"q2w", "q3w", "q3x", "q3h", "q4x", "q2wp", "q2wc", "q3hc"}
# C の並び（BRIDGE_SECOND）で取り直した問いか（まとめに順位の表と 2 番目のチャンクの数を足し、行に BRIDGE_LOG の記録を残す）
C_LAYOUT = SFT_DATA_ID in {"q2wc", "q3hc"}
# 年月日を答える問いか（syn_date の行の形。raw_date・date_style があり、1 段と 2 段が混ざる）
DATE = SFT_DATA_ID in {"dt1"}
USE_SOURCES = PRESETS[SFT_DATA_ID]
# この SFT_DATA_ID の問いから除く、作成済みデータの問い（Drive の WORK_DIR/sft/<ID>/shard_*.jsonl の question）
EXCLUDE_DATA_IDS = {
    "d1": ["v1", "v2", "v3-yesno", "v5-awqa"],
    "d2": ["v1", "v2", "v3-yesno", "v5-awqa", "d1"],
    "d3": ["v1", "v2", "v3-yesno", "v5-awqa", "d1", "d2"],
    "d4": ["v1", "v2", "v3-yesno", "v5-awqa", "d1", "d2"],
    "d5": ["v1", "v2", "v3-yesno", "v5-awqa", "d1", "d2", "d4"],
}.get(SFT_DATA_ID, [])
# 除かない元データ。JEMHopQA の非評価の問いは 762 問しか無いので、d2 でも d1 と同じ問いを使う
# （2 周目の回答モデルが新しく答え直すので、組は作り直しになる）
# d5 は 2 段の合成問い（mh_synth）も d4 と同じ問いを使う（作り方が機械的に決まっていて、別の問いが無い）。
# 2 段の問いは、資料の並び（2 段目の記事が 7〜10 位に入る）が d4 と変わるところ
EXCLUDE_EXEMPT_SOURCES = {
    "d2": ["jemhopqa"],
    "d3": ["jemhopqa"],
    "d4": ["jemhopqa"],
    "d5": ["jemhopqa", "mh_synth"],
}.get(SFT_DATA_ID, [])
# JEMHopQA から何を使うか。"no_eval": train のうち手元評価（328 問）・dev と重ならない問い（v6 / d1 / d2、762 問）。
# "half": train・dev の両方から、手元評価の eval 半分（jem_half() が "eval"、161 問）以外をすべて（rr_data j1 と同じ規則）。
# 手元評価の train 半分は学習に使い、eval 半分で効き目を確かめる（2026-11-08 合意）
JEM_MODE = {"d3": "half", "d4": "half", "d5": "half"}.get(SFT_DATA_ID, "no_eval")
# SFT_DATA_ID ごとの抽出件数（COUNTS より優先）
PRESET_COUNTS = {
    "d1": {"awqa": 8000, "jsquad": 2000, "jemhopqa": None},
    "d2": {"awqa": 8000, "jsquad": 2000, "jemhopqa": None},
    "d3": {"awqa": 8000, "jsquad": 2000, "jemhopqa": None},
    "d4": {"awqa": 8000, "jsquad": 2000, "jemhopqa": None, "mh_synth": None},
    "d5": {"awqa": 8000, "jsquad": 2000, "jemhopqa": None, "mh_synth": None},
}
# 元データごとの抽出件数（None = 全件）。試運転では SMOKE_COUNTS を使う
COUNTS = {
    "jsquad": 7000,
    "jaquad": 4000,
    "niilc": None,
    "tydi_yesno": None,
    "awqa": 24000,  # v1（12,000 問 → ラベルあり 6,832）の 2 倍。検索が律速（A100 で数時間）
    "jemhopqa": None,
    "mh_synth": None,
    "syn_cmp": None,
    "jem_cmp": None,
    "syn_comp2": None,
}  # 2026-11-03: 3500/2000 → 7000/4000（正解付きで残るのが約 55% のため）
SMOKE_COUNTS = {
    "jsquad": 120,
    "jaquad": 60,
    "niilc": 40,
    "tydi_yesno": 40,
    "awqa": 60,
    "jemhopqa": 40,
    "mh_synth": 40,
    "syn_cmp": 40,
    "jem_cmp": 20,
    "syn_comp2": 40,
}
YES_NO_ANSWERS = {"YES": "はい", "NO": "いいえ"}  # TyDi の yes_no_answer → 学習させる回答
MIN_ANSWER_CHARS = 2  # これより短い正解（1 文字）は偶然一致しやすいので除く
# auto-wiki-qa は機械生成で、答えが文になっているものがある。短答で、元の文章にそのまま現れる答えだけ使う
AWQA_MAX_ANSWER_CHARS = 20

# 取得元（使用可能データセット一覧の URL。コミットを固定）
SOURCES = {
    "jsquad": {
        "urls": [
            "https://raw.githubusercontent.com/yahoojapan/JGLUE/"
            "6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jsquad-v1.3/train-v1.3.json"
        ],
        "format": "squad",
    },
    "jaquad": {
        "urls": [
            "https://raw.githubusercontent.com/SkelterLabsInc/JaQuAD/"
            f"23f5d72cc273c49b35e2d9efe0f51757aa1770bd/data/train/jaquad_train_{i:04d}.json"
            for i in range(30)
        ],
        "format": "squad",
    },
    "niilc": {
        "urls": [
            "https://raw.githubusercontent.com/mynlp/niilc-qa/"
            f"b6d47968b2e301a5e953fb1922a08ed56099646b/data/NIILC-ECQA2015_{s}.xml"
            for s in ("dev", "test")
        ],
        "format": "niilc",
    },
    # auto-wiki-qa（一覧の 2 番）。4 ファイル（約 238 万問）のうち 1 ファイルだけ取る（それで COUNTS より十分多い）
    "awqa": {
        "hf_repo": "cl-nagoya/auto-wiki-qa",
        "hf_revision": "672dd0d496352282b4064e944a16e00315b796a8",
        "files": ["data/train-00000-of-00004.parquet"],
        "format": "awqa",
    },
    # JEMHopQA（一覧の 6 番）。train だけ取る。dev と、手元評価に使う問いは学習に入れない
    "jemhopqa": {
        "url": "https://raw.githubusercontent.com/aiishii/JEMHopQA/"
        "fed5024f4f39f02727e699cb7ccb67935a779a5a/corpus_ver1.2/{split}_ver1.2.json",
        "format": "jemhopqa",
    },
    # 2 段の合成問い。auto-wiki-qa（一覧の 2 番）の 4 ファイル全部から、配布コーパスにある記事の問いだけを使う
    "mh_synth": {
        "hf_repo": "cl-nagoya/auto-wiki-qa",
        "hf_revision": "672dd0d496352282b4064e944a16e00315b796a8",
        "files": [f"data/train-0000{i}-of-00004.parquet" for i in range(4)],
        "format": "mh_synth",
    },
    # 比較の問い（syn_mech が配布チャンクから機械的に作った m1 の train 側。WORK_DIR からの相対パス）。
    # held = 手元評価に使う m1 のファイル（ここに出る記事の問いは使わない）
    # c2 は syn_cmp ノートの m3（種類を広げた比較の問い）。m3 の dev / dev_rest の記事も使わない
    "syn_cmp": {
        "rel_path": "syn/m3/train.jsonl" if SFT_DATA_ID == "c2" else "syn/m1/train.jsonl",
        "held": (["syn/m3/dev.jsonl", "syn/m3/dev_rest.jsonl"] if SFT_DATA_ID == "c2" else [])
        + ["syn/m1/dev.jsonl", "syn/m1/dev_rest.jsonl"],
        "jemhopqa_url": "https://raw.githubusercontent.com/aiishii/JEMHopQA/"
        "fed5024f4f39f02727e699cb7ccb67935a779a5a/corpus_ver1.2/{split}_ver1.2.json",
        "format": "syn_cmp",
    },
    # JEMHopQA の手元評価 328 問のうち train 半分（jem_half() が "train"）の比較の問い。PAIR が拾う 2 記事が正解記事と合うかを数えるためだけに
    # 検索にかける（ラベルは付けない = 学習には使わない）。eval 半分は読み込んでも使わない
    "jem_cmp": {
        "url": "https://raw.githubusercontent.com/aiishii/JEMHopQA/"
        "fed5024f4f39f02727e699cb7ccb67935a779a5a/corpus_ver1.2/{split}_ver1.2.json",
        "format": "jem_cmp",
    },
    # 「誰の事実か」を追う 2 段の問い（syn_m2 が配布チャンクから機械的に作った m2。手元評価の記事は syn_m2 で除いてある）
    # m2 → syn/m2、m2b → syn/m2b（SFT_DATA_ID と同じ名前の syn_m2 の出力）
    # m2e・m2f は m2b と m2c の 2 本を合わせる（同じ文の問いは最初の 1 つだけ）。q3h は q3x の train（2 段目の問いを取る）。
    # q2wp は q2w の train（同じ問いを run048 の並びで取り直す）
    "syn_comp2": {
        "rel_paths": ["syn/m2b/train.jsonl", "syn/m2c/train.jsonl"]
        if SFT_DATA_ID in {"m2e", "m2f"}
        else ["syn/q3x/train.jsonl"]
        if SFT_DATA_ID in {"q3h", "q3hc"}
        else ["syn/q2w/train.jsonl"]
        if SFT_DATA_ID in {"q2wp", "q2wc"}
        else ["syn/d1/train.jsonl"]
        if SFT_DATA_ID == "dt1"
        else [f"syn/{SFT_DATA_ID}/train.jsonl"],
        "format": "syn_comp2",
    },
    # TyDi QA（日本語・Primary Task）。一覧の取得元は HF のみ。11 言語混在の parquet を全部取り、日本語の YES/NO だけ使う
    "tydi_yesno": {
        "hf_repo": "google-research-datasets/tydiqa",
        "hf_revision": "da78f23f9119363459acbaf46bf89426ff26c259",
        "files": [f"primary_task/train-{i:05d}-of-00012.parquet" for i in range(12)]
        + ["primary_task/validation-00000-of-00001.parquet"],
        "format": "tydi_yesno",
    },
}

OUT_NAME = SFT_DATA_ID + ("-smoke" if SMOKE else "")
print(
    "SFT_DATA_ID:",
    OUT_NAME,
    "/ 元データ:",
    USE_SOURCES,
    "/ 件数:",
    SMOKE_COUNTS
    if SMOKE
    else {s: {**COUNTS, **PRESET_COUNTS.get(SFT_DATA_ID, {})}[s] for s in USE_SOURCES},
)

# %% [markdown]
# ## 元データを取得して問いを抽出する

# %%
# [sft2.1 sources]
import xml.etree.ElementTree as ET
from collections import Counter


def check_retrieval_record(out_dir, overrides):
    # 検索の並びが違うシャードを混ぜない。保存先は SFT_DATA_ID だけで決まり、保存済みのシャードは飛ばして続きから進むため、
    # 検索の上書きを変えて同じ ID で回すと、前の並びのシャードがそのまま残って混ざる。
    # 最初の回に上書きを retrieval_overrides.json に書き、次からはそれ（無ければ前の manifest.json の retrieval_overrides）と照らして、違えば止める
    want = json.loads(json.dumps(overrides))
    rec_path = os.path.join(out_dir, "retrieval_overrides.json")
    man_path = os.path.join(out_dir, "manifest.json")
    if os.path.isfile(rec_path):
        with open(rec_path, encoding="utf-8") as f:
            prev = json.load(f)
    elif os.path.isfile(man_path):
        # 上書きを残す前の古い manifest（retrieval_overrides が無い）は照らせない
        with open(man_path, encoding="utf-8") as f:
            prev = json.load(f).get("retrieval_overrides", want)
    elif glob.glob(os.path.join(out_dir, "shard_*.jsonl")):
        raise RuntimeError(
            f"{out_dir} に、検索の設定の記録が無いシャードがある。並びの違うシャードを混ぜないように止める"
            "（SFT_DATA_ID を変えるか、保存先を空にする）"
        )
    else:
        prev = want
    if prev != want:
        raise RuntimeError(
            f"{out_dir} のシャードは別の検索の設定で作られている。前: {prev} / いま: {want}"
            "（SFT_DATA_ID を変えるか、保存先を空にする）"
        )
    os.makedirs(out_dir, exist_ok=True)
    with open(rec_path, "w", encoding="utf-8") as f:
        json.dump(want, f, ensure_ascii=False, indent=1)


run_step(
    "step1.1",
    apply_overrides(
        STEPS["step1.1"],
        {
            "RUN_ID": f"sft/{OUT_NAME}/_run",
            "QUESTION_LIMIT": None,
            **PRESET_RETRIEVAL.get(SFT_DATA_ID, {}),
        },
    ),
)
if USE_RERANKER:
    RERANKER = dict(RERANKER, batch_size=RERANK_BATCH_SIZE)  # [step4.2] がこれで Reranker を作る
# WORK_DIR は [step1.1] で決まり、Drive はこのノートの最初でマウント済み = データの取得（[step1.3]）の前に照らせる
check_retrieval_record(
    os.path.join(WORK_DIR, "sft", OUT_NAME), PRESET_RETRIEVAL.get(SFT_DATA_ID, {})
)
run_step("step1.2")
run_step("step1.3")
OUT_DIR = os.path.join(WORK_DIR, "sft", OUT_NAME)
os.makedirs(OUT_DIR, exist_ok=True)
print("保存先:", OUT_DIR)
print(
    "検索設定: RETRIEVERS",
    RETRIEVERS,
    "/ USE_RERANKER",
    USE_RERANKER,
    "/ RERANK_CANDIDATES",
    RERANK_CANDIDATES,
    "/ CONTEXT_TOP_K",
    CONTEXT_TOP_K,
    "/ HOP2Q",
    HOP2Q,
    HOP2Q_POSITION if HOP2Q else "",
    "/ HOP2",
    HOP2,
    "/ MULTIHOP_LLM",
    MULTIHOP_LLM,
)


def norm_match(s):
    # 一致判定だけに使う正規化（NFKC と空白の除去）。保存する正解は元の文字列のまま
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


def fetch(url):
    with urllib.request.urlopen(url) as r:
        body = r.read()
    return body, hashlib.sha256(body).hexdigest()


def parse_squad(body, source):
    out = []
    for art in json.loads(body)["data"]:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                if qa.get("is_impossible") or not qa.get("answers"):
                    continue
                out.append(
                    {
                        "src_id": str(qa["id"]),
                        "question": qa["question"],
                        "answers": [qa["answers"][0]["text"]],
                    }
                )
    return out


def parse_niilc(body, source):
    out = []
    for q in ET.fromstring(body).iter("question"):
        answers = [a.text.strip() for a in q.iter("answer") if a.text and a.text.strip()]
        text = (q.findtext("text") or "").strip()
        if text and answers:
            out.append({"src_id": q.get("id"), "question": text, "answers": answers})
    return out


def as_records(seq):
    # HF の sequence(dict) は parquet では「キーごとのリスト」の形で入っている。どちらの形でも [dict] にする
    if isinstance(seq, dict):
        keys = list(seq)
        return [
            dict(zip(keys, vals, strict=True)) for vals in zip(*(seq[k] for k in keys), strict=True)
        ]
    return list(seq or [])


def load_tydi_yesno(spec):
    # 日本語で、注釈の多数決が YES か NO の問いだけ。本文の列は読まない（メモリと時間の節約）
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows, info, n_ja = [], {}, 0
    tmp_dir = "/content/tydiqa_tmp"
    for fname in spec["files"][:1] if SMOKE else spec["files"]:
        t0 = time.time()
        path = hf_hub_download(
            spec["hf_repo"],
            fname,
            repo_type="dataset",
            revision=spec["hf_revision"],
            local_dir=tmp_dir,
        )
        table = pq.read_table(
            path, columns=["language", "question_text", "document_title", "annotations"]
        )
        info[fname] = {"rows": table.num_rows}
        for i, r in enumerate(table.to_pylist()):
            if r["language"] != "japanese":
                continue
            n_ja += 1
            votes = Counter(a["yes_no_answer"] for a in as_records(r["annotations"]))
            if not votes:
                continue
            top, n_top = votes.most_common(1)[0]
            if top in YES_NO_ANSWERS and list(votes.values()).count(n_top) == 1:  # 同数は除く
                rows.append(
                    {
                        "src_id": f"{fname}:{i}",
                        "question": r["question_text"],
                        "answers": [YES_NO_ANSWERS[top]],
                        "doc_title": r["document_title"],
                    }
                )
        os.remove(path)  # 1 ファイル約 220 MB。読んだら消す
        print(
            f"  {fname}: {table.num_rows} 行 → 日本語の YES/NO 累計 {len(rows)}（{time.time() - t0:.0f} s）",
            flush=True,
        )
    print(f"  TyDi 日本語 {n_ja} 問のうち YES/NO {len(rows)} 問")
    return rows, info


def load_awqa(spec):
    # auto-wiki-qa: 問い・答え・元の文章・記事名。機械的な絞り込み: 答えが AWQA_MAX_ANSWER_CHARS 文字以下で、
    # 元の文章にそのまま現れるもの（文になっている答えや、言い換えた答えを除く）
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows, info = [], {}
    for fname in spec["files"]:
        t0 = time.time()
        path = hf_hub_download(
            spec["hf_repo"],
            fname,
            repo_type="dataset",
            revision=spec["hf_revision"],
            local_dir="/content/awqa_tmp",
        )
        table = pq.read_table(path, columns=["passage_id", "query", "answer", "text", "title"])
        cols = {c: table.column(c).to_pylist() for c in table.column_names}
        n_short = 0
        for i in range(table.num_rows):
            ans = (cols["answer"][i] or "").strip()
            if not ans or len(norm_match(ans)) > AWQA_MAX_ANSWER_CHARS:
                continue
            n_short += 1
            if norm_match(ans) not in norm_match(cols["text"][i]):
                continue
            rows.append(
                {
                    "src_id": f"{fname}:{cols['passage_id'][i]}:{i}",
                    "question": cols["query"][i] or "",
                    "answers": [ans],
                    "src_title": cols["title"][i],
                }
            )
        info[fname] = {"rows": table.num_rows, "short_answer": n_short, "in_passage": len(rows)}
        del table, cols
        os.remove(path)
        print(
            f"  {fname}: {info[fname]['rows']} 問 → 答え {AWQA_MAX_ANSWER_CHARS} 文字以下 {n_short}"
            f" → 答えが元の文章にある {len(rows)}（{time.time() - t0:.0f} s）",
            flush=True,
        )
    return rows, info


def corpus_titles():
    titles = set()
    with open(os.path.join(LOCAL_DATA, "data/ATTRIBUTION.jsonl"), encoding="utf-8") as f:
        for line in f:
            t = json.loads(line).get("title")
            if t:
                titles.add(t)
    if not titles:
        raise RuntimeError("ATTRIBUTION.jsonl に title がない")
    return titles


def jem_half(split, qid):
    # eval_jemhopqa / rr_data と同じ規則（q_id の SHA-1 の偶奇）
    h = int(hashlib.sha1(f"jemhop-half-v1:{split}:{qid}".encode()).hexdigest(), 16)
    return "train" if h % 2 else "eval"


def load_jemhopqa(spec):
    # 手元評価（eval_jemhopqa）は dev + train のうち「正解記事（derivations の主語）がすべてコーパスにある問い」を使う。
    # JEM_MODE "no_eval": 学習には train のうち、それ以外の問いだけを使う（dev は取らない）。
    # JEM_MODE "half": train・dev の両方から、手元評価の eval 半分以外をすべて使う。
    # どちらも評価と同じ規則で判定し、手元評価に残す問いと重ならないことを確かめる
    data = {}
    for split in ("train", "dev"):
        body, sha = fetch(spec["url"].format(split=split))
        data[split] = (json.loads(body), sha)
    titles = corpus_titles()

    def gold(r):
        return list(dict.fromkeys(d[0] for d in r["derivations"]))

    def in_eval(r):
        return all(t in titles for t in gold(r))

    held = {  # 学習に使わない問い
        r["question"]
        for split in ("train", "dev")
        for r in data[split][0]
        if (JEM_MODE == "no_eval" and (in_eval(r) or split == "dev"))
        or (JEM_MODE == "half" and in_eval(r) and jem_half(split, r["qid"]) == "eval")
    }
    rows, n_from = [], Counter()
    for split in ("train", "dev") if JEM_MODE == "half" else ("train",):
        for r in data[split][0]:
            if r["question"] in held:
                continue
            ans = str(r["answer"]).strip()
            rec = {"src_id": f"{split}_{r['qid']}", "question": r["question"], "answers": [ans]}
            if JEM_MODE == "no_eval":
                rec["src_id"] = str(r["qid"])  # d1 / d2 と同じ
            if ans.upper() in YES_NO_ANSWERS:
                rec["answers"] = [YES_NO_ANSWERS[ans.upper()]]
                rec["yn_titles"] = gold(r)  # 根拠 = 正解記事のどれかと同じタイトルの最上位の資料
            rows.append(rec)
            n_from[(split, "評価の train 半分" if in_eval(r) else "評価外")] += 1
    if {r["question"] for r in rows} & held:
        raise RuntimeError("手元評価に残す問いが学習データに混ざった")
    print(
        f"  JEMHopQA（JEM_MODE {JEM_MODE}）: 使う {len(rows)} 問 {dict(n_from)} / 使わない {len(held)} 問"
    )
    return rows, {k: {"sha256": v[1], "rows": len(v[0])} for k, v in data.items()}


# 2 段の合成問い（m1）。mh_count ノートの 2 回目と同じ規則 + 2 つの上限:
# - Q1（記事 X の問い）の答えが、配布コーパスにある別の記事 Y の名前と一致し、Q1 が X の名前を含む
# - Q2（記事 Y の問い）が「Y + 助詞」で始まる。答えは X・Y の名前と違う
# - Q1 を規則で名詞句にし、Q2 の先頭の Y と置き換える。指示語（この・その・彼 など）を含むものは使わない
# - 同じ Q2 は 1 回、同じ Q1 は 1 回、同じ橋 Y は MH_MAX_PER_BRIDGE 回まで（「東京都の高齢化率」の繰り返しを防ぐ）
MH_MAX_PER_BRIDGE = 3
MH_PARTICLE = "(は|の|が|を|に|で|と|へ|も|、|って|という)"
MH_DEIXIS = re.compile(r"(この|その|あの|彼女|彼ら|彼|本作|同社|同年|当時|これ|それ)")
_MH_END = r"(ですか|でしょうか|か)?[？?]?$"
MH_RULES = [  # 上から順に試す。(.+) は貪欲なので、最後の「は」で切る
    (r"^(.+)(の|ん)は(誰|だれ|何者)" + _MH_END, r"\1人物"),  # 〜したのは誰 → 〜した人物
    (r"^(.+)(の|ん)は(どこ|何処)" + _MH_END, r"\1場所"),
    (r"^(.+)(の|ん)は(何|なに|なん)" + _MH_END, r"\1もの"),
    (
        r"^(.+)は(誰|だれ|何者|どこ|何処|何|なに|なん)" + _MH_END,
        r"\1",
    ),  # 〜の主人公は誰 → 〜の主人公
    (
        r"^(.+)は(どの|どんな|何という|なんという).+?" + _MH_END,
        r"\1",
    ),  # 〜の作者はどの作家 → 〜の作者
    (
        r"^(.+の.+)は[？?]$",
        r"\1",
    ),  # 〜の本名は？ → 〜の本名（疑問詞の無い形。「の」を含むものだけ）
]


def mh_noun_phrase(q):
    q = q.strip()
    for pat, rep_ in MH_RULES:
        if re.match(pat, q):
            return re.sub(pat, rep_, q)
    return None


def load_mh_synth(spec):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    titles = corpus_titles()
    title_by_norm = {norm_match(t): t for t in titles}
    rows_all, info = [], {}
    for fname in spec["files"]:
        t0 = time.time()
        path = hf_hub_download(
            spec["hf_repo"],
            fname,
            repo_type="dataset",
            revision=spec["hf_revision"],
            local_dir="/content/awqa_tmp",
        )
        table = pq.read_table(path, columns=["query", "answer", "text", "title"])
        cols = {c: table.column(c).to_pylist() for c in table.column_names}
        n0 = len(rows_all)
        for q, a, text, title in zip(
            cols["query"], cols["answer"], cols["text"], cols["title"], strict=True
        ):
            a = (a or "").strip()
            if not a or not q or title not in titles:
                continue
            if len(norm_match(a)) > AWQA_MAX_ANSWER_CHARS or norm_match(a) not in norm_match(text):
                continue
            rows_all.append((title, q, a))
        info[fname] = {"rows": table.num_rows, "in_corpus": len(rows_all) - n0}
        del table, cols
        os.remove(path)
        print(
            f"  {fname}: 記事がコーパスにある問い {len(rows_all) - n0}（{time.time() - t0:.0f} s）",
            flush=True,
        )
    by_title = {}
    for title, q, a in rows_all:
        by_title.setdefault(title, []).append((q, a))
    rng_mh = random.Random(SEED)
    rng_mh.shuffle(rows_all)
    used_q1, used_q2, per_bridge, out = set(), set(), Counter(), []
    for x, q1, a1 in rows_all:
        y = title_by_norm.get(norm_match(a1))
        if not y or y == x or len(norm_match(y)) < 2 or q1 in used_q1:
            continue
        if norm_match(re.sub(r"\s*[(（].*?[)）]\s*$", "", x)) not in norm_match(q1):
            continue
        np_ = mh_noun_phrase(q1)
        if not np_ or y in np_ or MH_DEIXIS.search(np_) or per_bridge[y] >= MH_MAX_PER_BRIDGE:
            continue
        cands = [
            (q2, a2)
            for q2, a2 in by_title.get(y, [])
            if q2 not in used_q2
            and re.match(re.escape(y) + MH_PARTICLE, q2)
            and not MH_DEIXIS.search(q2)
            and norm_match(a2) not in (norm_match(y), norm_match(x))
        ]
        if not cands:
            continue
        q2, a2 = rng_mh.choice(cands)
        used_q1.add(q1)
        used_q2.add(q2)
        per_bridge[y] += 1
        out.append(
            {
                "src_id": f"{x}|{y}",
                "question": np_ + q2[len(y) :],
                "answers": [a2],
                "src_title": y,  # 答えの記事（dpo_train の FILTER_SOURCE_IN_CONTEXT もこれを見る）
                "bridge_title": x,  # 途中の記事
                "hop_questions": [q1, q2],
            }
        )
    print(f"  2 段の合成問い: {len(out)} 問（橋の記事 {len(per_bridge)}）")
    for r in random.Random(SEED + 1).sample(out, min(15, len(out))):
        print(
            f"    - {r['question']} → {r['answers'][0]}（{r['bridge_title']} → {r['src_title']}）"
        )
    return out, info


def load_syn_cmp(spec):
    # 比較の問い（c1 = m1、c2 = m3 の train 側）。手元評価に使う問いと記事が重なるものは除く:
    # spec["held"] の dev / dev_rest（m1 は 2 段の問いの X・Y を含む）と、JEMHopQA の手元評価 328 問の正解記事
    def read(rel):
        with open(os.path.join(WORK_DIR, rel), encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    train = read(spec["rel_path"])
    held = set()
    for rel in spec["held"]:
        for r in read(rel):
            held.update(r["gold_titles"])
    n_m1 = len(held)
    titles = corpus_titles()
    for split in ("train", "dev"):
        body, _ = fetch(spec["jemhopqa_url"].format(split=split))
        for r in json.loads(body):
            gold = list(dict.fromkeys(d[0] for d in r["derivations"]))
            if all(t in titles for t in gold):  # 手元評価の 328 問（eval_jemhopqa と同じ規則）
                held.update(gold)
    print(
        f"  使わない記事: syn の dev / dev_rest（{len(spec['held'])} 本）{n_m1}、JEMHopQA の手元評価と合わせて {len(held)}"
    )
    rows, why = [], Counter()
    for r in train:
        if r["type"] != "comparison":
            why["比較でない"] += 1
            continue
        if r["split"] != "train":
            raise RuntimeError(f"train.jsonl に train 側でない問いがある: {r['q_id']}")
        if set(r["gold_titles"]) & held:
            why["手元評価の記事を含む"] += 1
            continue
        q, a = r["question"], r["answer"]
        if r.get("names"):
            # m3（syn_cmp ノート）: 問いに出てくる順の名前と、答えの人が何人目かが行に書いてある
            idx = r["answer_idx"]
            if r["form"] == "yn":
                other = "いいえ" if a == "はい" else "はい"
            else:
                other = r["names"][1 - idx]
                if r["names"][idx] != a or not other or other == a:
                    raise RuntimeError(f"答えの人が名前と合わない: {r['q_id']}")
        elif r["kind"] == "yn":
            idx, other = None, "いいえ" if a == "はい" else "はい"
        else:
            # 「A と B では、どちらが先に生まれましたか？」の A・B は gold_titles と同じ順。答えでないほうの名前を取る
            m = re.match(r"^(.+)では、どちらが先に生まれましたか？$", q)
            pair = m.group(1) if m else ""
            if pair.startswith(a + "と"):
                idx, other = 0, pair[len(a) + 1 :]
            elif pair.endswith("と" + a):
                idx, other = 1, pair[: -len(a) - 1]
            else:
                why["問いから名前が取れない"] += 1
                continue
            if not other or other == a:
                why["問いから名前が取れない"] += 1
                continue
        form = r.get("form") or ("yn" if r["kind"] == "yn" else "name")
        why[f"使う: {r['kind']}" + (f"・{a}" if form == "yn" else "")] += 1
        rows.append(
            {
                "src_id": r["q_id"],
                "question": q,
                "answers": [a],
                "cmp": {
                    "kind": r["kind"],
                    "form": form,  # "name" = 名前を答える / "yn" = はい・いいえ
                    "titles": r["gold_titles"],
                    "chunk_ids": r["gold_chunk_ids"],
                    "answer_idx": idx,  # 名前の問い: 答えの人が gold_titles の何番目か。はい・いいえは None
                    "other": other,  # 悪い答え（もう 1 人の名前 / 逆の はい・いいえ）
                },
            }
        )
    # 種類ごとに、答えを半分ずつにそろえる（はい・いいえ / 名前の問いは答えの人が 1 人目・2 人目。
    # 「いつも はい」「いつも 1 人目」で半分しか取れないように）。c1（m1）は はい・いいえ だけそろえる（前と同じ）
    rng_c = random.Random(SEED)
    by_kind, kept = {}, []
    for x in rows:
        by_kind.setdefault(x["cmp"]["kind"], []).append(x)
    for kind in by_kind:
        xs = by_kind[kind]
        if xs[0]["cmp"]["form"] != "yn" and SFT_DATA_ID == "c1":
            kept += xs
            continue
        side = {}
        for x in xs:
            side.setdefault(
                x["answers"][0] if x["cmp"]["form"] == "yn" else x["cmp"]["answer_idx"], []
            ).append(x)
        for v in side.values():
            rng_c.shuffle(v)
        k = min(len(v) for v in side.values()) if len(side) == 2 else 0
        for v in side.values():
            kept += v[:k]
        why[f"そろえた後: {kind}"] = 2 * k
    rows = kept
    print(f"  比較の問い: {dict(sorted(why.items()))} → 答えを半分ずつにそろえて {len(rows)} 問")
    with open(os.path.join(WORK_DIR, spec["rel_path"]), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return rows, {"path": spec["rel_path"], "sha256": sha, "held_titles": len(held)}


def load_jem_cmp(spec):
    # JEMHopQA の手元評価 328 問（正解記事がすべてコーパスにある問い）のうち、train 半分の比較の問い。
    # PAIR が拾う 2 記事を数えるためだけに検索にかける（probe。label() は必ず None を返す = 学習に使わない）
    titles = corpus_titles()
    rows, hashes, n = [], {}, Counter()
    for split in ("train", "dev"):
        body, sha = fetch(spec["url"].format(split=split))
        hashes[split] = sha
        for r in json.loads(body):
            gold = list(dict.fromkeys(d[0] for d in r["derivations"]))
            if not all(t in titles for t in gold):
                continue
            half = jem_half(split, r["qid"])
            n[(half, r["type"])] += 1
            if half == "train" and r["type"] == "comparison":
                rows.append(
                    {
                        "src_id": f"{split}_{r['qid']}",
                        "question": r["question"],
                        "answers": ["（数えるだけ）"],
                        "probe": {"titles": gold},
                    }
                )
    print(
        f"  JEMHopQA の手元評価の問い: {dict(sorted(n.items()))} → train 半分の比較 {len(rows)} 問（数えるだけ）"
    )
    return rows, hashes


def load_syn_comp2(spec):
    # m2 の 2 段の問い。label() が使う形（bridge_title = たどり始めの記事 X、src_title = 答えの記事 Y）と、
    # 同じ種類の別の値を探す正規表現（distract）を付ける
    if Q2 and not all(p.endswith("/train.jsonl") for p in spec["rel_paths"]):
        # 書き手で作った問いは train.jsonl だけを読む（dev は物差しに残す）。ファイルを開く前に確かめる
        raise RuntimeError(f"書き手で作った問いは train.jsonl だけを読む: {spec['rel_paths']}")
    if DATE and not all(p.endswith("/train.jsonl") for p in spec["rel_paths"]):
        # 年月日の問いも train.jsonl だけを読む（dev は年月日の物差しに残す）。ファイルを開く前に確かめる
        raise RuntimeError(f"年月日の問いは train.jsonl だけを読む: {spec['rel_paths']}")
    src, shas, seen, n_dup = [], [], set(), 0
    for rel in spec["rel_paths"]:
        path = os.path.join(WORK_DIR, rel)
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if (
                    len(spec["rel_paths"]) > 1 and r["question"] in seen
                ):  # 2 本目以降: 同じ文の問いは前のものを使う
                    n_dup += 1
                    continue
                seen.add(r["question"])
                src.append(r)
        with open(path, "rb") as f:
            shas.append(hashlib.sha256(f.read()).hexdigest())
    if len(spec["rel_paths"]) > 1:
        print(
            f"  m2 の元ファイル {spec['rel_paths']}: 同じ文の問いが前にある {n_dup} 問を除いて {len(src)} 問"
        )
    rows = []
    if DATE:
        # 年月日を答える問い（syn_date の行）。1 段（date1・year1、type single）と 2 段（date2、type compositional）が混ざる。
        # 根拠を探す字（date_match）と正解の資料（gold_chunk_ids = 答えの記事の先頭チャンク）を付け、label()・m2_check() がそれで決める。
        # 1 段の行は X が無い（bridge_title = None）ので single_hop を付ける（q3h と同じ = X の資料を確かめない）
        for r in src:
            one = r["kind"] in ("date1", "year1")
            if (
                r["split"] != "train"
                or r["kind"] not in ("date1", "date2", "year1")
                or r["type"] != ("single" if one else "compositional")
                or bool(r["bridge_title"]) == one
                or not r["title"]
                or not r.get("raw_date")
                or not r.get("gold_chunk_ids")
            ):
                raise RuntimeError(f"年月日の問いの形が違う: {r['q_id']}")
            rows.append(
                {
                    "src_id": r["q_id"],
                    "question": r["question"],
                    "answers": [r["answer"]],
                    "bridge_title": r["bridge_title"],  # 1 段は None
                    "src_title": r["title"],
                    "distract": None,
                    **({"single_hop": True} if one else {}),
                    # 探す字: date1・date2 = 本文での元の字（「1992年〈平成4年〉8月20日」）、year1 = 正解（「1992年」）
                    "date_match": r["answer"] if r["kind"] == "year1" else r["raw_date"],
                    "gold_chunk_ids": [int(x) for x in r["gold_chunk_ids"]],
                    "m2": {
                        "kind": r["kind"],
                        "bridge_kind": r["bridge_kind"],
                        "attr": r["attr"],
                        "date_style": r["date_style"],
                        "bracket": r["bracket"],
                        "raw_date": r["raw_date"],
                    },
                }
            )
        print(
            f"  年月日の問い: {len(rows)} 問"
            f" {dict(sorted(Counter(x['m2']['kind'] + '・' + x['m2']['date_style'] for x in rows).items()))}"
        )
        return rows, {"path": spec["rel_paths"][0], "sha256": shas[0]}
    if Q2:
        # 書き手で作った 2 段の問い。たどる形・問う値の代わりに、
        # 答えのチャンクの場所（記事 Y の先頭チャンクか）と答えの種類を付ける。記事名の答えは名前の答えとして扱う
        # （dpo_sample が、正解と同じ名前だけを正しいとする）
        # q3h: 行の 2 段目の問い hop2_question（Y の名前が入った 1 段の問い）を問いにする。たどる側の記事 X は持たない
        # （bridge_title = None、single_hop = True → label() は X の資料を確かめない）。答え・Y・問う値は行のまま
        one_hop = SFT_DATA_ID in {"q3h", "q3hc"}  # q3hc は q3h と同じ読み方
        for r in src:
            if r["type"] != "compositional" or not r["bridge_title"] or not r["title"]:
                raise RuntimeError(f"書き手で作った問いの形が違う: {r['q_id']}")
            _place = "先頭チャンク" if r["is_lead"] else "ほかのチャンク"
            _attr = "名前（記事名）" if r["answer_kind"] == "記事名" else r["answer_kind"]
            if one_hop:
                if not r.get("hop2_question"):
                    raise RuntimeError(f"2 段目の問いが無い: {r['q_id']}")
                rows.append(
                    {
                        "src_id": r["q_id"],
                        "question": r["hop2_question"],
                        "answers": [r["answer"]],
                        "bridge_title": None,
                        "src_title": r["title"],
                        "distract": None,
                        "single_hop": True,
                        "m2": {
                            "kind": "1 段・" + _attr,
                            "bridge_kind": "1 段",
                            "attr": _attr,
                            "place": _place,
                        },
                    }
                )
                continue
            rows.append(
                {
                    "src_id": r["q_id"],
                    "question": r["question"],
                    "answers": [r["answer"]],
                    "bridge_title": r["bridge_title"],
                    "src_title": r["title"],
                    "distract": None,
                    "m2": {"kind": _place + "・" + _attr, "bridge_kind": _place, "attr": _attr},
                }
            )
        print(
            f"  書き手で作った{'問いの 2 段目の 1 段の問い' if one_hop else '問い'}: {len(rows)} 問"
            f" {dict(Counter(x['m2']['kind'] for x in rows))}"
            + (
                f"（同じ文の問い {len(rows) - len({x['question'] for x in rows})} 問は、下で最初の 1 つだけ使う）"
                if one_hop
                else ""
            )
        )
        if one_hop:
            return rows, {
                "path": spec["rel_paths"][0],
                "sha256": shas[0],
                "question_field": "hop2_question",
            }
        return rows, {"path": spec["rel_paths"][0], "sha256": shas[0]}
    reverse = SFT_DATA_ID == "m2r"
    if reverse:
        # 逆向きの 1 段の問い: M2R_PARENT の問いを親に持つものだけ。X の問い（roles に x）と Y だけの問いを M2R_PER_ROLE ずつ
        n_all = len(src)
        src = [r for r in src if M2R_PARENT in r["parent_ids"]]
        _rng = random.Random(SEED)
        _x = [r for r in src if "x" in r["roles"]]
        _y = [r for r in src if "x" not in r["roles"]]
        _rng.shuffle(_x)
        _rng.shuffle(_y)
        print(
            f"  逆向きの問い {n_all} → 親が {M2R_PARENT} のもの {len(src)}（X の問い {len(_x)} / Y だけの問い {len(_y)}）"
            f" → それぞれ {M2R_PER_ROLE} まで"
        )
        src = _x[:M2R_PER_ROLE] + _y[:M2R_PER_ROLE]
    for r in src:
        if r["type"] != ("single" if reverse else "compositional") or r["split"] != "train":
            raise RuntimeError(f"m2 の問いの形が違う: {r['q_id']}")
        if reverse and (r["bridge_title"] is not None or not r.get("value_re")):
            raise RuntimeError(f"逆向きの問いの形が違う: {r['q_id']}")
        rows.append(
            {
                "src_id": r["q_id"],
                "question": r["question"],
                "answers": [r["answer"]],
                "bridge_title": r[
                    "bridge_title"
                ],  # 逆向きの問い（m2r）は None = たどり始めの記事が無い
                "src_title": r["title"],
                # 名前を答える問い（m2d）は value_re が無い → distract なし（label() は X の資料と答えの資料だけを見る）
                "distract": {"re": r["value_re"], "group": r["value_group"], "fmt": r["value_fmt"]}
                if r.get("value_re")
                else None,
                "m2": {
                    "kind": r["kind"],
                    "bridge_kind": r["bridge_kind"],
                    "attr": r["attr"],
                    **({"roles": r["roles"]} if reverse else {}),
                },
            }
        )
    print(
        f"  m2 の問い: {len(rows)} 問 {dict(Counter(x['m2']['bridge_kind'] + '・' + x['m2']['attr'] for x in rows))}"
    )
    if len(spec["rel_paths"]) == 1:  # 前と同じ形で残す
        return rows, {"path": spec["rel_paths"][0], "sha256": shas[0]}
    return rows, {"paths": spec["rel_paths"], "sha256": shas}


PARSERS = {"squad": parse_squad, "niilc": parse_niilc}
counts = SMOKE_COUNTS if SMOKE else {**COUNTS, **PRESET_COUNTS.get(SFT_DATA_ID, {})}
EXCLUDED_QUESTIONS = set()
for _d in EXCLUDE_DATA_IDS:
    _paths = sorted(glob.glob(os.path.join(WORK_DIR, "sft", _d, "shard_*.jsonl")))
    if not _paths:
        raise RuntimeError(f"除く対象のデータ {_d} が Drive に無い")
    for _p in _paths:
        with open(_p, encoding="utf-8") as f:
            EXCLUDED_QUESTIONS |= {json.loads(line)["question"] for line in f}
if EXCLUDE_DATA_IDS:
    print(f"除く問い: {EXCLUDE_DATA_IDS} の {len(EXCLUDED_QUESTIONS)} 問")
rng = random.Random(SEED)
ITEMS, MANIFEST = (
    [],
    {
        "sources": {},
        "seed": SEED,
        "smoke": SMOKE,
        "counts": counts,
        "jem_mode": JEM_MODE,
        "retrieval_overrides": PRESET_RETRIEVAL.get(SFT_DATA_ID, {}),
    },
)
for name in USE_SOURCES:
    spec = SOURCES[name]
    if spec["format"] == "tydi_yesno":
        rows, hashes = load_tydi_yesno(spec)
        hashes = {"hf_repo": spec["hf_repo"], "hf_revision": spec["hf_revision"], "files": hashes}
    elif spec["format"] == "awqa":
        rows, hashes = load_awqa(spec)
        hashes = {"hf_repo": spec["hf_repo"], "hf_revision": spec["hf_revision"], "files": hashes}
    elif spec["format"] == "mh_synth":
        rows, hashes = load_mh_synth(spec)
        hashes = {"hf_repo": spec["hf_repo"], "hf_revision": spec["hf_revision"], "files": hashes}
    elif spec["format"] == "jemhopqa":
        rows, hashes = load_jemhopqa(spec)
    elif spec["format"] == "syn_cmp":
        rows, hashes = load_syn_cmp(spec)
    elif spec["format"] == "jem_cmp":
        rows, hashes = load_jem_cmp(spec)
    elif spec["format"] == "syn_comp2":
        rows, hashes = load_syn_comp2(spec)
    else:
        rows, hashes = [], {}
        for url in spec["urls"]:
            body, sha = fetch(url)
            hashes[url] = sha
            rows += PARSERS[spec["format"]](body, name)
    n_raw = len(rows)
    # 機械的な絞り込み: 問い・正解が空でない、正解が MIN_ANSWER_CHARS 文字以上、同じ問い文は 1 つだけ
    seen, kept = set(), []
    for r in rows:
        r["answers"] = [a for a in r["answers"] if len(a.strip()) >= MIN_ANSWER_CHARS]
        if (
            r["question"].strip()
            and r["answers"]
            and r["question"] not in seen
            and (name in EXCLUDE_EXEMPT_SOURCES or r["question"] not in EXCLUDED_QUESTIONS)
        ):
            seen.add(r["question"])
            kept.append(r)
    rng.shuffle(kept)
    if counts[name] is not None:
        kept = kept[: counts[name]]
    for i, r in enumerate(kept):
        ITEMS.append(dict(r, q_id=f"sft_{name}_{i:05d}", source=name))
    MANIFEST["sources"][name] = {"urls_sha256": hashes, "raw": n_raw, "sampled": len(kept)}
    MANIFEST["excluded_data_ids"] = EXCLUDE_DATA_IDS
    MANIFEST["exclude_exempt_sources"] = EXCLUDE_EXEMPT_SOURCES
    print(f"{name}: 元 {n_raw} 問 → 抽出 {len(kept)} 問")

rng.shuffle(ITEMS)
SHARDS = [ITEMS[i : i + SHARD_SIZE] for i in range(0, len(ITEMS), SHARD_SIZE)]
print(f"合計 {len(ITEMS)} 問 / {len(SHARDS)} シャード")

# %% [markdown]
# ## シャードごとに検索してラベルを付ける
#
# 提出用ノートの Step 2〜6 をそのまま実行し、`generation_inputs`（資料 10 件）を得る。
# ラベル: `answer` = 正解（NIILC で複数あるときは、資料に現れる最初のもの）、
# `chunk_id` = その正解文字列を含む最上位の資料。どの資料にも正解が無い問いは除く。

# %%
# [sft3.1 retrieve-label]


def m2_check(item, contexts):
    # m2 の問いの資料の確かめ: X の資料があるか / 答えの資料の順位（Y のチャンクで正解を含む最上位）/
    # 答えの資料以外のチャンクにある同じ種類の別の値（[順位, 値]。正解と一致・正解の一部・正解を含む値は数えない）
    # 逆向きの 1 段の問い（m2r）はたどり始めの記事が無い（bridge_title = None）→ X の資料は「ある」とみなす
    x = norm_match(item["bridge_title"]) if item.get("bridge_title") else None
    y, ans = norm_match(item["src_title"]), norm_match(item["answers"][0])
    if item.get("date_match") is not None:
        # 年月日の問い（dt1）: 答えの資料 = 正解の資料（gold_chunk_ids = 答えの記事の先頭チャンク）で、探す字（date_match）を含むもの
        gold, want = {int(g) for g in item["gold_chunk_ids"]}, norm_match(item["date_match"])
        rank = next(
            (
                i
                for i, c in enumerate(contexts)
                if int(c["chunk_id"]) in gold and want in norm_match(c["text"])
            ),
            None,
        )
    else:
        rank = next(
            (
                i
                for i, c in enumerate(contexts)
                if norm_match(c["title"]) == y and ans in norm_match(c["text"])
            ),
            None,
        )
    d = item.get("distract")
    pat = re.compile(d["re"]) if d else None
    others = []
    for i, c in enumerate(contexts):
        if i == rank or pat is None:  # 名前を答える問い（m2d）は別の値を探さない
            continue
        for m in pat.finditer(unicodedata.normalize("NFKC", c["text"]) + "。"):
            v = d["fmt"].format(m.group(d["group"]))
            nv = norm_match(v)
            if nv and nv not in ans and ans not in nv and [i, v] not in others:
                others.append([i, v])
    return {
        "x_in": x is None or any(norm_match(c["title"]) == x for c in contexts),
        "rank": rank,
        "distractors": others[:10],
    }


def label(item, contexts):
    if item.get("probe"):
        return None, None, None  # 数えるだけの問い（jem_cmp）。学習に使わない
    if item.get("cmp"):
        # 比較の問い（c1）: 比べる 2 人の先頭チャンクが両方資料にあるときだけ使う（片方しか無ければ見比べられない）。
        # 根拠 = 名前の問いは答えの人の先頭チャンク、はい・いいえは 2 つのうち上位のもの
        pos = {int(c["chunk_id"]): i for i, c in enumerate(contexts)}
        cids = [int(x) for x in item["cmp"]["chunk_ids"]]
        if not all(x in pos for x in cids):
            return None, None, None
        idx = item["cmp"]["answer_idx"]
        rank = pos[cids[idx]] if idx is not None else min(pos[x] for x in cids)
        return item["answers"][0], contexts[rank]["chunk_id"], rank
    if item.get("date_match") is not None:
        # 年月日の問い（dt1）: 答えの資料（m2_check と同じ決め方）が 10 件にあれば使う。2 段（date2）は X の資料もあるときだけ、
        # 1 段（single_hop）は X を見ない（m2_check の x_in が常に True）。根拠 = 答えの資料
        chk = m2_check(item, contexts)
        if not (chk["x_in"] and chk["rank"] is not None):
            return None, None, None
        return item["answers"][0], contexts[chk["rank"]]["chunk_id"], chk["rank"]
    if item.get("distract"):
        # m2: X の資料と答えの資料が 10 件にあり、答えの資料以外に同じ種類の別の値があるときだけ使う
        chk = m2_check(item, contexts)
        if not (chk["x_in"] and chk["rank"] is not None and chk["distractors"]):
            return None, None, None
        return item["answers"][0], contexts[chk["rank"]]["chunk_id"], chk["rank"]
    if item.get("bridge_title") or item.get("single_hop"):
        # 2 段の合成問い: 途中の記事 X のチャンクが資料にあり、答えの記事 Y のチャンクが正解文字列を含むときだけ使う。
        # 根拠 = Y のチャンクのうち正解を含む最上位（別の記事に偶然現れた正解は根拠にしない）
        # q3h（書き手の 1 段の問い、single_hop）: X が無いので X の資料は確かめない。根拠の決め方は同じ
        if item.get("bridge_title") and not any(
            norm_match(c["title"]) == norm_match(item["bridge_title"]) for c in contexts
        ):
            return None, None, None
        y, ans = norm_match(item["src_title"]), item["answers"][0]
        for rank, c in enumerate(contexts):
            if norm_match(c["title"]) == y and norm_match(ans) in norm_match(c["text"]):
                return ans, c["chunk_id"], rank
        return None, None, None
    if item.get("yn_titles"):
        # JEMHopQA の YES/NO: 正解記事のどれかと同じタイトルの最上位の資料を根拠にする。無ければ除く
        titles = {norm_match(t) for t in item["yn_titles"]}
        for rank, c in enumerate(contexts):
            if norm_match(c["title"]) in titles:
                return item["answers"][0], c["chunk_id"], rank
        return None, None, None
    if item.get("doc_title"):
        # YES/NO の問い: 正解（はい/いいえ）は資料に文字列として現れないので、
        # 元データの記事と同じタイトルの資料のうち最上位を根拠にする。無ければ除く
        title = norm_match(item["doc_title"])
        for rank, c in enumerate(contexts):
            if norm_match(c["title"]) == title:
                return item["answers"][0], c["chunk_id"], rank
        return None, None, None
    # 最上位の資料から順に見て、どれかの正解文字列を含む最初の資料を根拠にする
    answers = [(ans, norm_match(ans)) for ans in item["answers"]]
    for rank, c in enumerate(contexts):
        text = norm_match(c["text"])
        for ans, a in answers:
            if a and a in text:
                return ans, c["chunk_id"], rank
    return None, None, None


TRAIN_IDS = {it["q_id"] for it in ITEMS}
for si, shard in enumerate(SHARDS):
    path = os.path.join(OUT_DIR, f"shard_{si:03d}.jsonl")
    if os.path.isfile(path):
        print(f"シャード {si}: 保存済み。飛ばす")
        continue
    t0 = time.time()
    qpath = os.path.join(OUT_DIR, f"_questions_{si:03d}.json")
    write_json(qpath, [{"q_id": it["q_id"], "question": it["question"]} for it in shard])
    QUESTIONS_PATH = qpath  # 提出用ノートの質問ファイルを学習用の問いに差し替える
    run_step("step2.1", quiet=True)
    if not questions or not all(q["q_id"] in TRAIN_IDS for q in questions):
        raise RuntimeError("学習用以外の質問が読み込まれた。QUESTIONS_PATH を確認すること")
    for _tag in ("step3.1", "step3.2", "step4.1", "step4.2", "step5.1", "step6.1"):
        run_step(_tag, quiet=True)
    run_step("step6.2", STEPS["step6.2"].rstrip() + ";", quiet=True)

    by_id = {it["q_id"]: it for it in shard}
    n_keep = 0
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for gi in generation_inputs:
            it = by_id[gi["q_id"]]
            ans, cid, rank = label(it, gi["contexts"])
            rec = {
                "q_id": it["q_id"],
                "source": it["source"],
                "src_id": it["src_id"],
                "question": it["question"],
                "doc_title": it.get("doc_title"),
                "src_title": it.get("src_title"),
                "bridge_title": it.get("bridge_title"),
                "yn_titles": it.get("yn_titles"),
                "cmp": it.get("cmp"),
                "probe": it.get("probe"),
                # PAIR の記録（問いの形・拾った記事名・置いた 2 記事・置いたチャンク。当たらなければ titles が None）
                "pair": PAIR_LOG.get(it["question"]) if globals().get("PAIR") else None,
                "m2": it.get("m2"),
                "m2_check": m2_check(it, gi["contexts"]) if it.get("m2") else None,
                "answer": ans,
                "chunk_id": cid,
                "gold_rank": rank,
                "contexts": gi["contexts"],
            }
            if C_LAYOUT:
                # C の並び（q2wc・q3hc）: 提出用ノートの BRIDGE_LOG（問い → 置いたチャンク）から、2 番目のチャンクを置いたか・
                # 置く前に 10 件の何位にあったか（0 = 無かった）と、まとめで「答えの文字列を含むか」を見る正解の文字列を残す
                _bl = globals().get("BRIDGE_LOG", {}).get(it["question"]) or {}
                rec["bridge_c"] = {
                    "picked_chunk": _bl.get("picked_chunk"),
                    "second_chunk": _bl.get("second_chunk"),
                    "second_was_in_top": _bl.get("second_was_in_top"),
                    "answer": it["answers"][0],
                }
            n_keep += ans is not None
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(
        tmp, path
    )  # 除く問いも answer=None で残す（集計用）。学習ノートが answer のある行だけ使う
    os.remove(qpath)
    bm25 = reranker = None  # 次のシャードの前にメモリを空ける
    free_gpu()
    print(
        f"シャード {si}/{len(SHARDS) - 1}: {len(shard)} 問 → ラベルあり {n_keep}"
        f"（{time.time() - t0:.0f} s）",
        flush=True,
    )

# %% [markdown]
# ## まとめ

# %%
# [sft4.1 summary]
recs = []
for p in sorted(glob.glob(os.path.join(OUT_DIR, "shard_*.jsonl"))):
    with open(p, encoding="utf-8") as f:
        recs += [json.loads(line) for line in f]
by_src = Counter(r["source"] for r in recs)
kept_src = Counter(r["source"] for r in recs if r["answer"] is not None)
ranks = Counter(r["gold_rank"] for r in recs if r["answer"] is not None)
ctx_chars = sorted(sum(len(c["text"]) + len(c["title"]) for c in r["contexts"]) for r in recs)

MANIFEST.update(
    {
        "baseline_notebook": BASELINE_NOTEBOOK,
        "baseline_code_sha1": hashlib.sha1(
            "".join(STEPS[k] for k in sorted(STEPS)).encode()
        ).hexdigest()[:12],
        "retrieval": {
            "retrievers": RETRIEVERS,
            "use_reranker": USE_RERANKER,
            "reranker": RERANKER_NAME if USE_RERANKER else None,
            "rerank_candidates": RERANK_CANDIDATES,
            "rerank_batch_size": RERANKER["batch_size"] if USE_RERANKER else None,
            "context_top_k": CONTEXT_TOP_K,
            "hop2q": {
                "source_chars": HOP2Q_SOURCE_CHARS,
                "slots": HOP2Q_SLOTS,
                "position": HOP2Q_POSITION,
            }
            if HOP2Q
            else None,
        },
        "total": len(recs),
        "labeled": sum(kept_src.values()),
        "labeled_by_source": dict(kept_src),
        "gold_rank_hist": {str(k): v for k, v in sorted(ranks.items())},
    }
)
write_json(os.path.join(OUT_DIR, "manifest.json"), MANIFEST)

print(f"SFT_DATA DONE {OUT_NAME}")
print("| 元データ | 検索した問い | ラベルあり | 割合 |")
print("|---|---|---|---|")
for s in USE_SOURCES:
    n, k = by_src[s], kept_src[s]
    print(f"| {s} | {n} | {k} | {k / n:.3f} |" if n else f"| {s} | 0 | 0 | - |")
print("根拠の資料の順位（0 = 最上位）:", dict(sorted(ranks.items())))
if HOP2Q and HOP2Q_POSITION == "tail":
    _tail = range(CONTEXT_TOP_K - HOP2Q_SLOTS, CONTEXT_TOP_K)
    print(
        f"根拠が 2 段目の枠（{_tail.start + 1}〜{_tail.stop} 位）にある問い:",
        {
            s: sum(
                r["gold_rank"] in _tail
                for r in recs
                if r["source"] == s and r["answer"] is not None
            )
            for s in USE_SOURCES
        },
    )
print(
    "回答の内訳:",
    dict(Counter(r["answer"] for r in recs if r["answer"] in YES_NO_ANSWERS.values())),
)
print("資料 10 件の文字数: 中央値", ctx_chars[len(ctx_chars) // 2], "/ 最大", ctx_chars[-1])
if "syn_cmp" in USE_SOURCES:
    # 比較の問い: 2 人の先頭チャンクが両方資料にあるか、名前の問いで答えの人が上位にある割合（半々に近いほど、
    # 「上位の人を答える」で正解できない = 見比べないと正解できない）
    _c = [r for r in recs if r["source"] == "syn_cmp"]
    _k = [r for r in _c if r["answer"] is not None]

    def _form(r):
        return r["cmp"].get("form") or ("yn" if r["cmp"]["kind"] == "yn" else "name")

    print(f"比較の問い: 2 人の先頭チャンクが両方資料にある {len(_k)} / {len(_c)}")
    print(
        "  使う問いの内訳:",
        dict(
            sorted(
                Counter(
                    r["cmp"]["kind"] + "・" + (r["answer"] if _form(r) == "yn" else "名前")
                    for r in _k
                ).items()
            )
        ),
    )
    _first = [r for r in _k if _form(r) == "name"]

    def _rank_of(r, cid):
        return next(i for i, c in enumerate(r["contexts"]) if int(c["chunk_id"]) == int(cid))

    _up = sum(
        r["gold_rank"] < _rank_of(r, r["cmp"]["chunk_ids"][1 - r["cmp"]["answer_idx"]])
        for r in _first
    )
    if _first:
        print(
            f"  名前の問いで、答えの人のほうが上位: {_up} / {len(_first)}（{_up / len(_first):.2f}）"
        )
    print(
        "  2 人のうち上位の先頭チャンクの順位（0 = 1 位）:",
        dict(
            sorted(Counter(min(_rank_of(r, x) for x in r["cmp"]["chunk_ids"]) for r in _k).items())
        ),
    )
    for _r in random.Random(SEED).sample(_k, min(6, len(_k))):
        print(
            f"  - {_r['question']} → {_r['answer']}（悪い答え {_r['cmp']['other']}、根拠 {_r['gold_rank'] + 1} 位）"
        )
    if SFT_DATA_ID != "c1":
        # 作り方の確かめ: 種類・答えの向きごとに 1 問ずつ（問い → 答え、2 人の先頭チャンクの「は、」の後ろ）。
        # syn_cmp の例（種類ごとに 3 問）に出なかった向き（「どちらも〈職業〉ですか」の いいえ など）を見るため
        def _lead(r, cid):
            t = next(c["text"] for c in r["contexts"] if int(c["chunk_id"]) == int(cid))
            i = t.find("は、")
            return t[i + 2 : i + 42].replace("\n", " ") if i >= 0 else t[:40].replace("\n", " ")

        print("  種類・答えの向きごとの例:")
        _seen = set()
        for _r in sorted(_k, key=lambda r: r["q_id"]):
            _key = (
                _r["cmp"]["kind"],
                _r["answer"] if _form(_r) == "yn" else f"{_r['cmp']['answer_idx'] + 1} 人目",
            )
            if _key in _seen:
                continue
            _seen.add(_key)
            a, b = _r["cmp"]["chunk_ids"]
            print(f"  - [{_key[0]}・{_key[1]}] {_r['question']} → {_r['answer']}")
            print(f"      1 人目: {_lead(_r, a)!r} / 2 人目: {_lead(_r, b)!r}")

if globals().get("PAIR"):
    # PAIR（問いに出てくる 2 記事のチャンクを 1 位と 2 位に置く）の当たり方。決めた線（2026-11-19、結果を見る前）:
    #   (1) 1 段の問い（s2 の dev + dev_rest）と 2 段の問い（q2w の train）で当たるのが 5% 以下
    #   (2) 比較の問いで、置いた 2 記事が正解の 2 記事と合うのが 8 割以上
    def _fired(r):
        return bool(r.get("pair") and r["pair"]["titles"])

    def _pair_table(name, rows, gold_of):
        # 当たった問い・置いた 2 記事が正解の 2 記事と同じ問い（順は問わない）の数
        n = len(rows)
        fired = [r for r in rows if _fired(r)]
        match = [r for r in fired if set(r["pair"]["titles"]) == set(gold_of(r))]
        print(
            f"  {name}: {n} 問 → 当たった {len(fired)}（{len(fired) / max(n, 1):.3f}）/ "
            f"置いた 2 記事が正解の 2 記事と同じ {len(match)}（{len(match) / max(n, 1):.3f}）"
        )
        return fired, match

    print("PAIR の当たり方:")
    _c = [r for r in recs if r["source"] == "syn_cmp"]
    _fired_c, _match_c = _pair_table("作った比較の問い（c2）", _c, lambda r: r["cmp"]["titles"])
    _by = Counter(r["cmp"]["kind"] for r in _c)
    _hit = Counter(r["cmp"]["kind"] for r in _match_c)
    print("    種類ごと（合った / 全部）:", {k: f"{_hit[k]} / {_by[k]}" for k in sorted(_by)})
    # 置いた 2 件が 2 人の先頭チャンクそのものか（別のチャンクが選ばれることがある）・問いに出てくる順か
    _lead2 = sum(
        [int(x) for x in r["pair"]["chunks"]] == [int(x) for x in r["cmp"]["chunk_ids"]]
        for r in _match_c
    )
    _order = sum(r["pair"]["titles"] == r["cmp"]["titles"] for r in _match_c)
    print(
        f"    合った {len(_match_c)} 問のうち: 1・2 位が 2 人の先頭チャンク {_lead2} / 問いに出てくる順 {_order} / "
        f"ラベルあり（2 人の先頭チャンクが 10 件にある）{sum(r['answer'] is not None for r in _match_c)}"
    )
    _why = Counter(
        "問いの形が当たらない"
        if not r.get("pair") or r["pair"]["kind"] is None
        else "記事名が 2 つ拾えない"
        if len(r["pair"]["scanned"]) < 2
        else "上位の資料に 2 記事がそろわない"
        for r in _c
        if not _fired(r)
    )
    print("    当たらなかった理由:", dict(_why))
    _j = [r for r in recs if r["source"] == "jem_cmp"]
    if _j:
        _fired_j, _match_j = _pair_table(
            "JEMHopQA の手元評価の train 半分の比較の問い", _j, lambda r: r["probe"]["titles"]
        )
        _two = [r for r in _j if len(r["probe"]["titles"]) == 2]
        print(f"    正解記事がちょうど 2 つの問い {len(_two)} / {len(_j)}")
        _share = len(_match_j) / max(len(_j), 1)
        print(
            f"  線 (2): 置いた 2 記事が正解の 2 記事と合う割合 {_share:.3f}"
            f" = {'8 割以上' if _share >= 0.8 else '8 割に届かない → 学習の前に相談'}"
        )
        for _r in random.Random(SEED).sample(_j, min(8, len(_j))):
            _pl = _r.get("pair") or {}
            print(
                f"    - {_r['question']} / 正解記事 {_r['probe']['titles']} / 形 {_pl.get('kind')} / "
                f"拾った {_pl.get('scanned')} / 置いた {_pl.get('titles')}"
            )

    # 線 (1): 検索にかけずに数える上限 = 問いの形が当たり、記事名が 2 つ以上拾える問い
    # （実際に当たるのは、このうち上位の資料に 2 記事がそろう問いだけ = これ以下）。q2w の dev は読まない
    def _upper(rel):
        with open(os.path.join(WORK_DIR, rel), encoding="utf-8") as f:
            qs = [json.loads(line)["question"] for line in f if line.strip()]
        hit = 0
        for q in qs:
            spans, rest = pair_scan(q)
            hit += pair_kind(rest) is not None and len(spans) >= 2
        return hit, len(qs)

    _ok = True
    for _name, _rels in (
        ("1 段の問い（s2 の dev + dev_rest）", ["syn/s2/dev.jsonl", "syn/s2/dev_rest.jsonl"]),
        ("2 段の問い（q2w の train）", ["syn/q2w/train.jsonl"]),
    ):
        _h, _n = (sum(x) for x in zip(*(_upper(rel) for rel in _rels), strict=True))
        _ok = _ok and _h <= 0.05 * _n
        print(f"  {_name}: {_n} 問のうち、当たりうる問い（上限）{_h}（{_h / max(_n, 1):.3f}）")
    print(f"  線 (1): {'どちらも 5% 以下' if _ok else '5% を超えた → 学習の前に相談'}")
print("保存先:", OUT_DIR)

if DATE:
    # 年月日の問い（dt1）: 種類ごとの数と、答えの資料（答えの記事の先頭チャンク）の順位だけを出す（問いの例は出さない）
    _m = [r for r in recs if r["source"] == "syn_comp2"]

    def _date_row(name, a):
        # X の資料の列は 2 段（date2）の行だけで数える（1 段の行と合計は「-」）
        _two = bool(a) and all(r["m2"]["kind"] == "date2" for r in a)
        _x = sum(r["m2_check"]["x_in"] for r in a) if _two else "-"
        _ans = sum(r["m2_check"]["rank"] is not None for r in a)
        _both = (
            sum(r["m2_check"]["x_in"] and r["m2_check"]["rank"] is not None for r in a)
            if _two
            else "-"
        )
        _br = [r for r in a if r["m2"]["date_style"] == "bracket"]
        print(
            f"| {name} | {len(a)} | {_x} | {_ans} | {_both} | {sum(r['answer'] is not None for r in a)} |"
            f" {sum(r['answer'] is not None for r in _br)} / {len(_br)} |"
        )

    print(
        "\n数えた表: 年月日の問いの数（種類ごと。X の資料あり = たどり始めの記事のチャンクが 10 件にある（date2 だけ）、"
        "答えの資料あり = 答えの記事の先頭チャンクが 10 件にあり探す字を含む、使う = 根拠が付いた問い）"
    )
    print(
        "| 種類 | 問い | X の資料あり | 答えの資料あり | 両方 | 使う | 使う / 問い（括弧入りの行） |"
    )
    print("|---|---|---|---|---|---|---|")
    for _kind in ("date1", "date2", "year1"):
        _date_row(_kind, [r for r in _m if r["m2"]["kind"] == _kind])
    _date_row("合計", _m)
    print("\n数えた表: 答えの資料の順位（種類ごと、全部の問い。無い = 10 件に無い）")
    print("| 種類 | 問い | 1 位 | 2 位 | 3 位より下 | 無い |")
    print("|---|---|---|---|---|---|")
    for _kind in ("date1", "date2", "year1", "合計"):
        _a = [r for r in _m if _kind == "合計" or r["m2"]["kind"] == _kind]
        _rk = Counter(
            "無い"
            if r["m2_check"]["rank"] is None
            else ("1 位", "2 位")[r["m2_check"]["rank"]]
            if r["m2_check"]["rank"] < 2
            else "3 位より下"
            for r in _a
        )
        print(
            f"| {_kind} | {len(_a)} | {_rk['1 位']} | {_rk['2 位']} | {_rk['3 位より下']} | {_rk['無い']} |"
        )

if "syn_comp2" in USE_SOURCES and not DATE:
    # m2: 資料の確かめで落ちた問い・使う問いの数と、答えの資料・別の値の順位
    _m = [r for r in recs if r["source"] == "syn_comp2"]
    _k = [r for r in _m if r["answer"] is not None]
    _ck = [r["m2_check"] for r in _m]
    _both = [c for c in _ck if c["x_in"] and c["rank"] is not None]
    print(
        f"m2: {len(_m)} 問 → X の資料あり {sum(c['x_in'] for c in _ck)} / 答えの資料あり {sum(c['rank'] is not None for c in _ck)}"
        f" / 両方 {len(_both)} → 使う {len(_k)}"
        "（値を問う問いは同じ種類の別の値もあるものだけ。名前を答える問いは両方あれば使う）"
    )
    if SFT_DATA_ID in {"q3h", "q3hc"}:
        print(
            "  q3h は 1 段の問い: たどる側の記事 X が無い = X の資料ありは全部の問い、使う = 答えの資料あり。下の表は問う値ごと"
        )
    print("| たどる形・問う値 | 問い | 使う |")
    print("|---|---|---|")
    for _key in sorted({(r["m2"]["bridge_kind"], r["m2"]["attr"]) for r in _m}):
        _a = [r for r in _m if (r["m2"]["bridge_kind"], r["m2"]["attr"]) == _key]
        print(f"| {_key[0]}・{_key[1]} | {len(_a)} | {sum(r['answer'] is not None for r in _a)} |")
    print(
        "  使う問いの答えの資料の順位（0 = 1 位）:",
        dict(sorted(Counter(r["gold_rank"] for r in _k).items())),
    )
    _kd = [r for r in _k if r["m2_check"]["distractors"]]  # 名前を答える問い（m2d）には別の値が無い
    if _kd:
        print(
            "  いちばん上の別の値の順位:",
            dict(
                sorted(
                    Counter(min(i for i, _ in r["m2_check"]["distractors"]) for r in _kd).items()
                )
            ),
            f"/ 答えの資料より上に別の値がある問い {sum(min(i for i, _ in r['m2_check']['distractors']) < r['gold_rank'] for r in _kd)}",
        )
    for _r in random.Random(SEED).sample(_k, min(8, len(_k))):
        print(
            f"  - {_r['question']} → {_r['answer']}（答えの資料 {_r['gold_rank'] + 1} 位）"
            f" / 別の値: {', '.join(f'{v}（{i + 1} 位）' for i, v in _r['m2_check']['distractors'][:4])}"
        )

if C_LAYOUT:
    # C の並び（q2wc・q3hc）: 答えの資料（正解を含む最上位。q2wc は Y のチャンク = m2_check の rank）の順位を 1・2・3・4・5〜10 位・無いに分けて数える。
    # 押し下げられた資料（前の 3 位 → 4 位）に答えがある例がどれだけ学習に入るかを見る
    _m = [r for r in recs if r["source"] == "syn_comp2"]
    _BUCKETS = ["1 位", "2 位", "3 位", "4 位", "5〜10 位", "無い"]

    def _bucket(rank):
        return "無い" if rank is None else _BUCKETS[min(rank, 4)]

    print(
        "\n数えた表: 答えの資料の順位（全部の問い = m2_check の順位、使う問い = 根拠の順位。q2wc は Y のチャンクで正解を含む最上位）"
    )
    print("| 問い | 数 | " + " | ".join(_BUCKETS) + " |")
    print("|---|---|" + "---|" * len(_BUCKETS))
    for _lab, _ranks in (
        ("全部の問い", [r["m2_check"]["rank"] for r in _m]),
        ("使う問い", [r["gold_rank"] for r in _m if r["answer"] is not None]),
    ):
        _c = Counter(_bucket(x) for x in _ranks)
        print(f"| {_lab} | {len(_ranks)} | " + " | ".join(str(_c[b]) for b in _BUCKETS) + " |")
    # 3 位に置いたのが「2 番目のチャンク」だった問い（BRIDGE_LOG の second_chunk が 3 位のチャンク）と、そのうち正解の文字列を含む問い
    _sec = [r for r in _m if (r.get("bridge_c") or {}).get("second_chunk") is not None]
    _at3 = [
        r
        for r in _sec
        if len(r["contexts"]) > 2
        and int(r["contexts"][2]["chunk_id"]) == int(r["bridge_c"]["second_chunk"])
    ]
    _hit = [
        r
        for r in _at3
        if norm_match(r["bridge_c"]["answer"]) in norm_match(r["contexts"][2]["text"])
    ]
    print(
        f"2 番目のチャンクを置いた問い {len(_sec)} / {len(_m)}（3 位にあるのは {len(_at3)}、そのうち正解の文字列を含む {len(_hit)}"
        f"・使う問い {sum(r['answer'] is not None for r in _hit)}）"
    )

if SFT_DATA_ID == "m2r":
    # 逆向きの組を、答えさせずに作る（dpo_train が読む形で保存。dpo_sample は通さない）。
    # 答えの資料が 1 位の問いだけ: 良い答え = 正解と答えの資料、悪い答え = 2 位以下でいちばん上にある同じ種類の別の値とその資料
    def m2r_pair(r):
        if r["gold_rank"] != 0:
            return None
        i, v = min(r["m2_check"]["distractors"], key=lambda d: d[0])
        good = {"answer": r["answer"], "chunk_id": r["chunk_id"]}
        bad = {"answer": v, "chunk_id": r["contexts"][i]["chunk_id"]}
        return json.dumps(good, ensure_ascii=False), json.dumps(bad, ensure_ascii=False), i

    _pairs = []
    for _r in sorted(_k, key=lambda r: r["q_id"]):
        _p = m2r_pair(_r)
        if _p is None:
            continue
        _pairs.append(
            {
                "q_id": _r["q_id"],
                "source": _r["source"],
                "question": _r["question"],
                "gold": _r["answer"],
                "contexts": _r["contexts"],
                "gold_rank": _r["gold_rank"],
                "greedy": None,
                "greedy_correct": None,
                "n_correct": 0,
                "n_unreadable": 0,
                "n_partial": 0,
                "chosen": _p[0],
                "rejected": _p[1],
                "chosen_from": "constructed",
                "rejected_rank": _p[2],
                "m2": _r["m2"],
                "m2_check": _r["m2_check"],
            }
        )
    print(
        f"逆向きの組: 使う問い {len(_k)} → 答えの資料が 1 位 {len(_pairs)} 組"
        f"（悪い答えの資料の順位（0 = 1 位）: {dict(sorted(Counter(p['rejected_rank'] for p in _pairs).items()))}）"
    )
    print(
        "  X の問い・Y だけの問い:",
        dict(Counter("X" if "x" in p["m2"]["roles"] else "Y だけ" for p in _pairs)),
        "/ 問う値:",
        dict(Counter(p["m2"]["attr"] for p in _pairs)),
    )
    for _p in random.Random(SEED + 1).sample(_pairs, min(8, len(_pairs))):
        print(f"  - {_p['question']} 良い {_p['chosen']} / 悪い {_p['rejected']}")
    if not SMOKE:
        _pd = os.path.join(WORK_DIR, "dpo", M2R_PAIR_TAG)
        os.makedirs(_pd, exist_ok=True)
        _tmp = os.path.join(_pd, "pairs_000.jsonl.tmp")
        with open(_tmp, "w", encoding="utf-8") as f:
            for _p in _pairs:
                f.write(json.dumps(_p, ensure_ascii=False) + "\n")
        os.replace(_tmp, os.path.join(_pd, "pairs_000.jsonl"))
        write_json(
            os.path.join(_pd, "manifest.json"),
            {
                "data_id": SFT_DATA_ID,
                "base": "dpo3r2",
                "base_model": M2R_BASE,
                "n_samples": 0,
                "constructed": True,
                "reverse": True,
                "gold_fallback": False,
                "judge_contains": False,
                "m2_dropped": False,
                "temperature": None,
                "top_p": None,
                "max_tokens": None,
                "questions": len(_k),
                "pairs": len(_pairs),
                "made_by": "sft_data",
            },
        )
        print("逆向きの組の保存先:", _pd)

# %% [markdown]
# ## 終わったらランタイムを解放する
#
# ここまで来たら全部終わっている。出力が Drive のノートに保存されるのを待ってから、ランタイムを解放する（GPU の課金を止める）。
# `AUTO_RELEASE = False`（セットアップのセル）で止められる。試運転（SMOKE）では解放しない。

# %%
# [sft9.1 release]
import sys  # noqa: E402

if globals().get("AUTO_RELEASE") and not SMOKE and "google.colab" in sys.modules:
    release_runtime("SFT_DATA の全部のセルが終わった")
