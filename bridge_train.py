# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: A100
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
# # B: 2 つ目の記事を選ぶ役を LoRA で学習し、マージして Hugging Face に置く
#
# `bridge_data` ノートが作った例（上位 3 件（b3w・b4w は 5 件）の資料・2 段の問い・BRIDGE が絞った候補の記事 → 正解記事。
# b2 = 配布チャンクから機械的に作った 2 段の問いの答えの記事 / b1 = JEMHopQA の正解記事 /
# b3 = b2 の問いで、候補に 1 位の資料の記事も入れたもの / b4 = 書き手が作った 2 段の問い（syn_q2v の q2w の train 側）で、候補の作り方は b3 と同じ）で、
# Qwen3.5-0.8B に提出用ノートの `bridge_qwen_prompt()` への答え `{"title": "<正解記事>"}` を学習させる。
# `BRIDGE_DATA_ID = "b34"` は b3 と b4 の保存先を両方読み、合わせた例で学習する（2026-11-22。元のモデル・ハイパーパラメータ・プロンプトは b3-t1 と同じ）。
# `BRIDGE_DATA_ID = "b34w"`（2026-11-23。案 2）は、同じ問いを候補の形を広げて作り直した b3w・b4w（記事名を拾う資料 5 件・拾う記事 50・
# 絞る記事 8。選ぶ役に見せる資料も 5 件）を読み、b34 と同じ元のモデル・ハイパーパラメータ・検証のやり方で学習する（変えるのはデータだけ）。
# `BRIDGE_DATA_ID = "b34wj"`（2026-11-24。人の問いを足す）は、b3w・b4w に bjw（JEMHopQA の手元評価の問いのうち、学習に回した半分の 2 段の問い。
# 広い形。評価に使う半分は入れない）を足す。人の例は少ないので学習の例だけ `REPEAT` 倍（既定 5）に重ね、検証には重ねない。ほかは b34w-t1 と同じ。
# 検証は出どころ（b3w / b4w / bjw）ごとに数え、いまの選ぶ役 b34w-t1（`67531783`）と並べる（bjw の検証は数例しか無い）。
# `BRIDGE_DATA_ID = "b34w-r4"`（2026-11-29。ユーザーの決定「選ぶ役は、いつも新しいリランカーで作った候補で学習し直す」）は、b34w-t1（`67531783`）と
# 同じ作り方（同じ問い・同じ広い形・同じ元のモデル・ハイパーパラメータ・検証のやり方）で、データだけを、候補を r4 のリランカーで作り直した
# b3w-r4・b4w-r4 にする（bridge_data の `RERANKER_R4_REVISION`。このノートの `RERANKER_R4_REVISION` にも同じ 40 桁を書く）。
# いまの選ぶ役 b34w-t1（`67531783`）を、学習の前に同じ検証の例（r4 で作った候補）で解かせて、出どころごと・合計で学習後と並べる。
# 本番（提出用ノートの `BRIDGE_PICK = "qwen"`）は、`BRIDGE_QWEN_MODEL` をこのモデルにして、出力を候補の記事名に制約して選ばせる。
# 学習の仕方・マージ・HF への置き方は `sft_train` / `judge_train` と同じ（差分を**元の safetensors に直接足し込む**。重みの名前・形・config が元と同一）。
#
# ## 検証（学習に使わない正解記事の問い）
#
# 正解記事の名前のハッシュで 1 割を検証に回す（同じ記事が答えの問いが学習と検証に分かれない）。学習の前と後で次を出す。
#
# - 検証損失（答えのトークンの交差エントロピー）
# - 選ぶ正しさ: 候補ごとに `{"title": "<候補>"}` の対数確率の和を出し、最も高い候補が正解記事か
#   （本番は出力を候補に制約した貪欲な生成なので、近い見立て）。同じ問いで今の選び方 rerank が正解を選ぶ数と並べる
#
# 本番に効くかは本番の点で決める。ここでは、学習後の選ぶ正しさが、検証で今の選び方 rerank より上がっていることを確かめる
# （結果を見る前に決めた線。上がらなければ先へ進む前に相談する）。
#
# b34 では、検証を出どころ（b3 / b4）ごとにも数え、学習の前に、いまの選ぶ役（`qwen3.5-0.8b-rag-bridge@3200c314` = b3-t1）にも
# 同じ検証の例を同じ数え方で解かせて並べる。線（結果を見る前に決めた。2026-11-22）: (i) b4 の検証で、学習後がいまの選ぶ役を上回る /
# (ii) b3 の検証で、学習後がいまの選ぶ役の数 − 1 以上。出どころごとに「通過 / 届かない」を出す（届かなければ先へ進む前に相談する）。
# b34w も同じ表を出す（出どころ = b3w / b4w。いまの選ぶ役 = b34-t1 `1813098a` を、広い形の候補の検証の例で解かせる）。
# 線はまだ決めていない（決めたら学習の前に `SRC_LINE_MARGIN` に足す。無ければ表だけで、通過 / 届かないは出さない）。
#
# ## 使い方
#
# 1. ランタイムのタイプ: **A100（なければ L4）**、ランタイムのバージョン **2026.07**
#    （b34w-r4 は、`[bt1.1 config]` の `RERANKER_R4_REVISION` に r4 の 40 桁が書いてあること。仮の値のままだと `[bt1.1]` で止まる）
# 2. Colab のシークレットに `HF_TOKEN`（書き込み権限）があること。最初のセルで 1 回だけ取る（アクセスの許可を聞かれたら許可する。
#    b34・b34w では、いまの選ぶ役（非公開）を読むのにも使う）
# 3. **Ctrl+F9**。初回はインストール後にランタイムが止まり、Colab に「セッションがクラッシュしました」と出る（予定どおり）
#    → **もう一度 Ctrl+F9**
# 4. `BRIDGE_TRAIN DONE` と、提出用ノートの `BRIDGE_QWEN_MODEL` に書く `model` / `revision` が出たら終わり。
#    そのあと 120 秒待ってランタイムを解放する（GPU の課金を止める。最後のセルの `AUTO_RELEASE = False` で止められる）。
#    途中で切れても、もう一度 Ctrl+F9 すれば Drive のチェックポイントから続ける
#
# ## ルール上の注意
#
# - 学習はすべてこの Colab 上で行う（ルール 6.4）。学習データは、配布チャンクから機械的に作った問い（b2・b3）、
#   配布チャンクから Qwen3.5-0.8B の派生モデル（問いの書き手）で作った問い（b4。train 側だけ。dev は物差しに残す）か
#   JEMHopQA（b1。使用可能データ。手元評価の 328 問は除いてある / bjw。手元評価の 328 問のうち学習に回した半分の 2 段の問いだけ。
#   評価に使う半分は入れない）の問いと、配布チャンクからの検索結果だけ
# - 最終モデルの構造は元と同一（LoRA は学習中だけ。最後に差分を足し込む）。config・chat template は変えない
# - HF のリポジトリは非公開で作る。11/30 17:00 までに置き、それ以降は更新しない

# %%
# [bt0.1 setup]
import glob
import hashlib
import importlib.metadata as md
import json
import math
import os
import random
import re
import shutil
import time

from google.colab import drive, userdata
from IPython.utils.capture import capture_output

os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error")


def take_secret(name):
    # Colab のシークレットを、ユーザーが画面の前にいる最初の方のセルで 1 回だけ取る（値は表示しない）。
    # 2026-11-21: 80 分の学習の後、HF に置くセルの userdata.get が、タブが後ろにあったために時間切れで止まった
    try:
        value = userdata.get(name)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Colab のシークレット {name} を取れない（{type(e).__name__}）。左の鍵アイコンに {name} があり、"
            "このノートからのアクセスを許可しているかを確かめて、タブを前に出したまま、もう一度 Ctrl+F9"
        ) from None
    if not value:
        raise RuntimeError(
            f"Colab のシークレット {name} が空。左の鍵アイコンで値を確かめて、もう一度 Ctrl+F9"
        )
    return value


HF_TOKEN = take_secret("HF_TOKEN")  # HF に置くセルと、いまの選ぶ役（非公開）の読み込みもこれを使う
os.environ["HF_TOKEN"] = HF_TOKEN
BASELINE_NOTEBOOK = (
    "/content/drive/MyDrive/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb"
)
# MANUAL のとき、このノート（いまの設定 = b34w）が使うもの。聞かれたときにまとめて上げれば、あとで聞かれない
# （2 つ目は [bt1.1] で、選んだ BRIDGE_DATA_ID の保存先に書き直す）
MANUAL_NEEDS = [
    "マイドライブ/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb（ファイル）",
    "マイドライブ/LLM講座最終コンペ_work/bridge の b3w・b4w（フォルダ 2 つ）",
]

# --- manual begin ---
# Drive をマウントできないとき（2026-11-17: 許可を VM に渡す段が「credential propagation was unsuccessful」で、どのノートでも
# どのブラウザでも通らなかった）は、止めずに MANUAL = True で続ける。/content/drive/MyDrive/… はただの VM のフォルダになり、
# 要るファイルは Drive の画面（drive.google.com）から手で落として上げたものを使う（need_path が足りないものを言って、その場で受け取る）。
# 学習の記録（CKPT_DIR）は VM と一緒に消えるので、残るのはノートの出力と HF に上げたモデルだけ。
# Drive をマウントできたときは今までと同じ（need_path は「ある」ことを確かめるだけ）
MANUAL_STAGE = (
    "/content/manual_uploads"  # 手で上げたファイルの置き場（ランタイムを止めても消えない）
)
try:
    drive.mount("/content/drive", force_remount=False)
    MANUAL = False
except Exception as _e:  # noqa: BLE001
    MANUAL = True
    print(f"Drive をマウントできない（{_e}）→ 手で上げたファイルで続ける")


def _plain_name(p):
    # ブラウザが同じ名前に付ける「 (1)」を除いた名前
    return re.sub(r" \(\d+\)(?=(\.[^./]+)?$)", "", os.path.basename(p))


def _expect_ok(path, kind, expect):
    if kind == "file":
        return os.path.isfile(path)
    return os.path.isdir(path) and all(glob.glob(os.path.join(path, e)) for e in expect)


def _from_stage(path, kind, expect):
    # 置き場のファイルから path を作る。ファイル = 同じ名前のファイル（zip の中でもよい）。フォルダ = zip の中の同じ名前のフォルダ
    # （Drive の画面でフォルダをダウンロードすると zip になり、中に <フォルダ名>/ が入る。上のフォルダごと落とした zip でもよい）。
    # 同じ名前のフォルダが別の場所にもありうるので、上のフォルダの名前も合うものを先に使い、expect のファイルがあるものだけ採る
    import zipfile

    name, parent = os.path.basename(path), os.path.basename(os.path.dirname(path))
    staged = sorted(glob.glob(os.path.join(MANUAL_STAGE, "*")), key=os.path.getmtime, reverse=True)
    if kind == "file":
        for f in staged:
            if os.path.isfile(f) and _plain_name(f) == name:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                shutil.copy(f, path)
                return True
    cands = []  # (点, zip, フォルダまでの部品の数 / ファイルの名前)
    for f in staged:
        if not (os.path.isfile(f) and zipfile.is_zipfile(f)):
            continue
        with zipfile.ZipFile(f) as z:
            for m in z.namelist():
                parts = m.split("/")
                if m.endswith("/") or ".." in parts:
                    continue
                if kind == "file":
                    if parts[-1] == name:
                        cands.append((2 if parts[-2:-1] == [parent] else 1, f, m))
                    continue
                for i in range(len(parts) - 1):
                    if parts[i] == name:
                        score = 2 if parts[i - 1 : i] == [parent] else (1 if i == 0 else 0)
                        cands.append((score, f, "/".join(parts[: i + 1]) + "/"))
    for score, f, key in sorted(set(cands), key=lambda c: (-c[0], staged.index(c[1]), c[2])):
        if score < 1:
            continue
        tmp = path + ".manual_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(f) as z:
            if kind == "file":
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with z.open(key) as src, open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                return True
            for m in z.namelist():
                if not m.startswith(key) or m.endswith("/") or ".." in m.split("/"):
                    continue
                out = os.path.join(tmp, *m[len(key) :].split("/"))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with z.open(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        if _expect_ok(tmp, kind, expect):
            shutil.rmtree(path, ignore_errors=True)
            os.replace(tmp, path)
            return True
        shutil.rmtree(tmp, ignore_errors=True)
    return False


def need_path(path, kind, what, expect=()):
    # path（kind = "file" | "dir"）があることを確かめる。MANUAL のときは、無ければ手で上げたファイルから作り、
    # それも無ければ何が要るかを言って、その場で受け取る（ファイルを選ぶボタンが出る）
    if _expect_ok(path, kind, expect):
        return
    if not MANUAL:
        raise FileNotFoundError(f"{what} が Drive に無い: {path}（{list(expect)}）")
    os.makedirs(MANUAL_STAGE, exist_ok=True)
    shown = path.replace("/content/drive/MyDrive/", "マイドライブ/")
    for asked in (False, True):
        if _from_stage(path, kind, expect) and _expect_ok(path, kind, expect):
            print(f"[手で上げたファイル] {what} → {path}")
            return
        if asked:
            break
        print(
            f"[手で上げる] {what} が要る。Drive の画面（drive.google.com）で「{shown}」を右クリック → ダウンロードして、"
            "下の「ファイルを選択」で選ぶ（フォルダは zip のまま。まとめて選んでよい）。このノートが使うもの:"
        )
        for line in MANUAL_NEEDS:
            print("  -", line)
        from google.colab import files

        cwd = os.getcwd()
        os.chdir(MANUAL_STAGE)
        try:
            files.upload()
        finally:
            os.chdir(cwd)
    raise FileNotFoundError(
        f"{what} が、上げたファイルの中に無い: {shown}（フォルダなら {list(expect)} が入っているもの）"
    )


# --- manual end ---
need_path(BASELINE_NOTEBOOK, "file", "提出用ノートの元")


def load_steps(path):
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


def cached_wheel_step(src):
    # eval_jemhopqa と同じ。vLLM の wheel を Drive の控えから入れる（無ければ GitHub API から取り、SHA-256 を照らして控える）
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


import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("bf16 が使える GPU が無い。ランタイムのタイプで A100 か L4 を選ぶこと")
if not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError("ランタイムのバージョンを 2026.07 にすること")
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

PEFT_VERSION = "0.21.2"  # sft_train と同じ（0.17.1 は transformers 5 で落ちる）
if (
    (installed("vllm") or "").startswith("0.26.0")
    and installed("peft") == PEFT_VERSION
    and not installed("torchao")
):
    print("インストール済み。続行する")
else:
    # 提出用ノートと同じ版（vLLM が引き込む transformers が Qwen3.5 に対応している）+ peft
    if not (installed("vllm") or "").startswith("0.26.0"):
        with capture_output() as cap:
            res = get_ipython().run_cell(
                cached_wheel_step(load_steps(BASELINE_NOTEBOOK)["step0.1"])
            )
        if not res.success or not (installed("vllm") or "").startswith("0.26.0"):
            print(cap.stdout[-3000:])
            raise RuntimeError("インストールに失敗した")
    get_ipython().system(f"pip install -q peft=={PEFT_VERSION} > /tmp/pip_peft.log 2>&1")
    # Colab に最初から入っている torchao は peft 0.21 が「古すぎる」として落ちる。量子化は使わないので削除する（sft_train と同じ）
    get_ipython().system("pip uninstall -y -q torchao > /tmp/pip_torchao.log 2>&1")
    if installed("peft") != PEFT_VERSION or installed("torchao"):
        print(open("/tmp/pip_peft.log").read()[-3000:])
        raise RuntimeError("peft のインストールに失敗した")
    # 線形注意の高速カーネル（無くても動くが遅い）。入らなくても続行する
    get_ipython().system("pip install -q flash-linear-attention > /tmp/pip_fla.log 2>&1")
    print(
        "インストール完了。ランタイムを止める（Colab に「セッションがクラッシュしました」と出るのは予定どおり）"
        " → もう一度 Ctrl+F9"
    )
    os.kill(os.getpid(), 9)

print(
    "transformers",
    installed("transformers"),
    "/ peft",
    installed("peft"),
    "/ flash-linear-attention",
    installed("flash-linear-attention"),
)

# %% [markdown]
# ## 設定

# %%
# [bt1.1 config]
# bridge_data ノートの BRIDGE_DATA_ID（b1 = JEMHopQA、b2 = 機械的に作った 2 段の問い、
# b3 = b2 と同じ問いで、候補に 1 位の資料の記事も入れたもの = B-2。2026-11-17 /
# b4 = 書き手が作った 2 段の問い（syn_q2v の q2w の train 側）。候補の作り方は b3 と同じ（run040 の検索）。2026-11-19 /
# b3w・b4w = b3・b4 と同じ問いで、候補の形を広げたもの（資料 5 件・拾う記事 50・絞る記事 8）。2026-11-23）か、
# 下の BRIDGE_DATA_SETS の名前（複数の保存先を合わせて学習する）
BRIDGE_DATA_ID = "b34w-r4"
# 合わせて読む保存先（WORK_DIR/bridge/<名前>）。例ごとに出どころ（src = 保存先の名前）の印を付け、学習は合わせた例で、
# 検証は保存先ごとの検証の例（下の VAL_MOD の分け方）を合わせたもので行う。ここに無い名前は、その名前の保存先 1 つだけを読む（前と同じ）。
# b34（2026-11-22 04:30 ごろユーザーの了承）: いまの選ぶ役 b3-t1（3200c314）は b3 だけで学習し、書き手の 2 段の問い（2 段 dev 278 問）では
# 正解記事が候補にある 256 問のうち 213 しか選べない（43 問は別の記事を選ぶ）。b3 に b4 の 843 例を足して学習し直す。変えるのはデータだけ
# b34w（2026-11-23 ユーザーの決定 = 案 2）: 2 つ目の正解記事が候補に入らない問い（書き手の 2 段 dev 278 問で 22・人の 2 段 113 問で 19）を減らすため、
# 候補の形を広げる。絞る数だけ 5 → 8 にした確かめ（batch107）は、候補に戻った問いを「5 記事 + 1 位の記事」で学習した選ぶ役が選べなかった
# → 同じ問いを広い形で作り直した b3w・b4w で、b34-t1 と同じ設定で学習し直す。変えるのはデータだけ
# b34wj（2026-11-24 ユーザーの決定「選ぶ役に人の問いを足して学習」）: b34w に、JEMHopQA の学習に回した半分の 2 段の問い（bjw。広い形。
# 評価に使う半分は入れない）を足す。人の例は少ないので、学習の例だけ REPEAT 倍に重ねる（検証には重ねない）。ほかの設定は b34w-t1 と同じ
# b34w-r4（2026-11-29 ユーザーの決定「選ぶ役は、いつも新しいリランカーで作った候補で学習し直す」）: b34w と同じ問い・同じ広い形で、
# 候補を作るときのリランカーだけを r4 に替えた b3w-r4・b4w-r4 で、b34w-t1 と同じ設定で学習し直す。変えるのはデータ（候補を作ったリランカー）だけ
BRIDGE_DATA_SETS = {
    "b34": ["b3", "b4"],
    "b34w": ["b3w", "b4w"],
    "b34wj": ["b3w", "b4w", "bjw"],
    "b34w-r4": ["b3w-r4", "b4w-r4"],
}
DATA_IDS = BRIDGE_DATA_SETS.get(BRIDGE_DATA_ID, [BRIDGE_DATA_ID])
MULTI = len(DATA_IDS) > 1
# b34w-r4: 候補を作ったリランカー（r4）。★ bridge_data の RERANKER_R4_REVISION と同じ 40 桁を書く（仮の値のままだと、このセルで止まる）
RERANKER_R4_REVISION = "83d6ad9f74d44623e458d74d3ff87d7177103cb4"
# 保存先の manifest の reranker（bridge_data が b3w-r4・b4w-r4 に残す）がこれと同じでなければ止める。ほかの ID では確かめない（前と同じ）
EXPECT_RERANKER = {
    "b34w-r4": {
        "name": "ruri_r4",
        "model": "daisuke-hoshina/ruri-v3-reranker-310m-rag-ft",
        "revision": RERANKER_R4_REVISION,
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 4,
    }
}.get(BRIDGE_DATA_ID)
if EXPECT_RERANKER and not re.fullmatch(r"[0-9a-f]{40}", EXPECT_RERANKER["revision"]):
    raise RuntimeError(
        f"{BRIDGE_DATA_ID} は r4 のリランカーで作った候補で学習するが、RERANKER_R4_REVISION がまだ仮の値（{RERANKER_R4_REVISION!r}）。"
        "このセルの RERANKER_R4_REVISION に、bridge_data に書いたのと同じ r4 の revision（英小文字と数字の 40 桁）を書いてから、もう一度 Ctrl+F9"
    )
# 保存先が、決めた候補の形で作ったものか（bridge_data が manifest の retrieval に残す上書きの値。b34w・b34wj = 広い形の 3 つの値。
# b34w-r4 = 広い形の 3 つの値 + RERANKER_NAME "ruri_r4"）
_WIDE3 = {"BRIDGE_SOURCE_TOP": 5, "BRIDGE_SCAN_TITLES": 50, "BRIDGE_MAX_TITLES": 8}
EXPECT_RETRIEVAL = {
    "b34w": _WIDE3,
    "b34wj": _WIDE3,
    "b34w-r4": dict(_WIDE3, RERANKER_NAME="ruri_r4"),
}.get(BRIDGE_DATA_ID)
# 出どころ → 学習の例を何倍に重ねるか（検証の例は重ねない。書いていない出どころは 1 倍）。b34wj の bjw = 5 倍（main の案。2026-11-24）
REPEAT = {"b34wj": {"bjw": 5}}.get(BRIDGE_DATA_ID, {})
if MULTI:
    # MANUAL のとき、手で上げるフォルダの案内を、選んだ保存先に合わせる
    MANUAL_NEEDS[1] = (
        f"マイドライブ/LLM講座最終コンペ_work/bridge の {'・'.join(DATA_IDS)}（フォルダ {len(DATA_IDS)} つ）"
    )
# True: 試運転（<BRIDGE_DATA_ID>-smoke のデータで数ステップだけ。HF には -smoke で置く。b34 は b3-smoke・b4-smoke を読む）
SMOKE = False
RUN_NAME = "t1"  # 学習の名前。設定を変えて学習し直すときは変える

MODEL_ID = "Qwen/Qwen3.5-0.8B"  # 提出用ノートの BRIDGE_QWEN_MODEL の元と同じ
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
HF_REPO_NAME = "qwen3.5-0.8b-rag-bridge"  # 自分のアカウントの下に作る（非公開）

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05  # sft_train / judge_train と同じ
# 言語モデル部分の線形層（通常の注意・線形注意・MLP）。画像側と MTP には付けない（sft_train と同じ）
LORA_TARGET = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)"
)
# 実効バッチを小さくして 3 周する（b1 のときに決めた設定のまま。b2 は例が 1,000 前後の見込み = 約 300 更新）
LR, WARMUP_RATIO, EPOCHS = 1e-4, 0.05, 3
GRAD_ACCUM = 8
MAX_LEN = 4000  # 提出用ノートの BRIDGE_QWEN_MODEL の max_model_len 4096 から出力の分を引いた長さ。これより長い例は除く
VAL_MOD = 10  # 正解記事の名前のハッシュが VAL_MOD で割り切れる例を検証に回す（約 1 割）
EVAL_EVERY, SAVE_EVERY = 50, 10  # 更新ステップ単位（b1 は 20。b2 は検証の例が多いので間を空ける）
TRAIN_CHECK_N = 200  # 学習例で選ぶ正しさを測る数（先頭から。全部測ると時間がかかる）
SEED = 0
# b3 の線（結果を見る前に決めた）: 検証で正解記事を選ぶ数が、いまの選ぶ役 b2-t1（f893eba3）を上回る。
# b2-t1 は b2 の検証 142 例で 140 を選んだ。b3 の検証は、同じ 142 例（候補に 1 位の資料の記事が足されただけ）+ 1 位の資料の記事が正解の例。
# いまの選ぶ役は後者を選べない（候補に無い）ので、同じ検証の問いで選べるのは 140。
# (b2 の検証の例の数, b2-t1 が選べた数)。前者が合わなければ、検証の問いが b2 と違っているので線をそのまま使わずに相談する
PREV_PICKER = {"b3": (142, 140)}.get(BRIDGE_DATA_ID)
# b34: いまの選ぶ役（run040〜run047 の提出用ノートの BRIDGE_QWEN_MODEL = b3-t1。非公開）。学習の前に、同じ検証の例を同じ数え方（pick）で
# 解かせ、出どころごとに正解記事を選ぶ数を出す（下の線の比べる相手。b3-t1 の学習後の数は b3 の検証 151 例で 148）。
# b34w: いまの選ぶ役 = run048・run050 の BRIDGE_QWEN_MODEL = b34-t1（狭い形 b3 + b4 で学習。b34-t1 の学習後の数は
# 狭い形の検証で b3 151 例 148・b4 86 例 84）を、広い形の候補の検証の例で解かせる
CURRENT_PICKER = {
    "b34": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-bridge",
        "revision": "3200c3148a587f1247a32c623c3b801891c32185",
    },
    "b34w": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-bridge",
        "revision": "1813098a8facfc7b7d9ef86884929ec64a17a600",
    },
    # b34wj: いまの選ぶ役 = run051 の BRIDGE_QWEN_MODEL = b34w-t1（b3w + b4w で学習）。同じ広い形の検証の例（bjw を含む）で解かせる
    "b34wj": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-bridge",
        "revision": "67531783860acf1d90a2d64f7c9b2be6f6c7d4a3",
    },
    # b34w-r4: いまの選ぶ役 = run051〜run056 の BRIDGE_QWEN_MODEL = b34w-t1（b3w + b4w = ruri で作った候補で学習）を、r4 で作った候補の検証の例で解かせる
    "b34w-r4": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-bridge",
        "revision": "67531783860acf1d90a2d64f7c9b2be6f6c7d4a3",
    },
}.get(BRIDGE_DATA_ID)
# b34 の線（結果を見る前に決めた。2026-11-22）: 出どころごとの検証の例で「学習後の数 ≥ いまの選ぶ役の数 + この値」なら通過。
# b4 = +1（いまの選ぶ役を上回る）/ b3 = −1（148 なら 147 以上）。表示するだけ（届かなければ先へ進む前に相談する）。
# b34w の線はまだ決めていない（2026-11-23）。決めたら学習の前に "b34w": {"b3w": …, "b4w": …} を足す（無ければ表だけで判定しない）
SRC_LINE_MARGIN = {"b34": {"b4": 1, "b3": -1}}.get(BRIDGE_DATA_ID)
# 検証の合計で、学習後といまの選ぶ役（CURRENT_PICKER）を並べる ID（b34w-r4 だけ。ほかの ID は前と同じ = 合計の行は出さない）。
# 値 = 線の幅（「学習後の合計 ≥ いまの選ぶ役の合計 + この値」なら通過）。None = 線はまだ決めていない（数だけ出し、通過 / 届かないは出さない）。
# main が線を決めたら学習の前に書く（案: 0 = 学習後がいまの選ぶ役を下回らない）
TOTAL_LINE_MARGIN = {"b34w-r4": 0}  # 2026-11-29 08:0x に main が決めた（線 r4 の (P1)。結果の前）

if SMOKE:
    VAL_MOD, EVAL_EVERY, SAVE_EVERY, MAX_STEPS = 3, 4, 4, 6
    GRAD_ACCUM = 2
else:
    MAX_STEPS = None

DATA_NAME = BRIDGE_DATA_ID + ("-smoke" if SMOKE else "")
TAG = f"{DATA_NAME}-{RUN_NAME}"
WORK_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_work"
# 出どころ → 保存先（b3 だけのときは前の DATA_DIR = WORK_DIR/bridge/<DATA_NAME> と同じ 1 つ）
DATA_DIRS = {d: f"{WORK_DIR}/bridge/{d}" + ("-smoke" if SMOKE else "") for d in DATA_IDS}
CKPT_DIR = f"{WORK_DIR}/bridge/train/{TAG}"
os.makedirs(CKPT_DIR, exist_ok=True)
print("学習:", TAG, "/ データ:", " + ".join(DATA_DIRS.values()), "/ チェックポイント:", CKPT_DIR)

# %% [markdown]
# ## 学習例を作る
#
# 入力 = 保存した `prompt`（提出用ノートの `bridge_qwen_prompt()` の文）を chat template に通したもの
# （user 1 発話、`enable_thinking=False`。提出用ノートの `bridge_qwen_pick()` が vLLM の `llm.chat` で作るものと同じ）。
# 出力 = `{"title": "<正解記事>"}` と終わりの記号。損失は出力の部分だけにかける。

# %%
# [bt2.1 examples]
import ast

from transformers import AutoTokenizer


def prompt_fn_from_steps(steps):
    # 提出用ノートの [step5.1] から bridge_qwen_prompt() の定義だけを取り出す（bridge_data と同じ）
    src = steps["step5.1"]
    node = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "bridge_qwen_prompt"
    )
    ns = {}
    exec(ast.get_source_segment(src, node), ns)
    return ns["bridge_qwen_prompt"]


def is_val(title):
    h = int(hashlib.sha1(f"bridge-val-v1:{title}".encode()).hexdigest(), 16)
    return h % VAL_MOD == 0


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def answer_text(title):
    return json.dumps({"title": title}, ensure_ascii=False)


# 保存先ごとに、書式を確かめてから例を読む。例には出どころ（src = 保存先の名前）の印を付ける
DATA_MANIFESTS, RECS = {}, []
for _src, _dir in DATA_DIRS.items():
    need_path(_dir, "dir", "選ぶ役の学習データ", expect=("manifest.json", "examples.jsonl"))
    with open(os.path.join(_dir, "manifest.json"), encoding="utf-8") as f:
        DATA_MANIFESTS[_src] = json.load(f)
    # 学習データの書式が、いまの提出用ノートの書式と同じか（違えば、本番と違う文で学習することになる）
    _template = prompt_fn_from_steps(load_steps(BASELINE_NOTEBOOK))(
        "{質問}", [{"title": "{記事名}", "text": "{本文}"}], ["{候補1}", "{候補2}"]
    )
    if (
        hashlib.sha1(_template.encode()).hexdigest()[:12]
        != DATA_MANIFESTS[_src]["prompt_template_sha1"]
    ):
        raise RuntimeError(
            "提出用ノートの bridge_qwen_prompt() が、学習データを作ったときと違う。bridge_data を作り直すこと"
        )
    # 書き手の問い（source "q2" = b4）は train 側だけから作った保存先か（bridge_data が manifest に残す m2_files で確かめる。dev は物差しに残す）
    _files = DATA_MANIFESTS[_src].get("m2_files") or []
    if DATA_MANIFESTS[_src].get("source") == "q2" and (
        not _files or not all(str(p).endswith("/train.jsonl") for p in _files)
    ):
        raise RuntimeError(
            f"{_dir} が、書き手の問いの train 側だけから作った保存先ではない（m2_files {_files}）。dev は読まない"
        )
DATA_MANIFEST = DATA_MANIFESTS[DATA_IDS[0]]
# 合わせて学習するときは、候補の作り方（検索の設定）が保存先どうしで同じか
_retrievals = {s: m.get("retrieval") for s, m in DATA_MANIFESTS.items()}
if len({json.dumps(v, sort_keys=True) for v in _retrievals.values()}) > 1:
    raise RuntimeError(f"保存先によって検索の設定（候補の作り方）が違う: {_retrievals}")
# b34w: 保存先が広い形で作ったものか（前の狭い形の保存先を読んでいないか）
if EXPECT_RETRIEVAL and any(
    (v or {}).get(k) != x for v in _retrievals.values() for k, x in EXPECT_RETRIEVAL.items()
):
    raise RuntimeError(
        f"{BRIDGE_DATA_ID} の保存先が、決めた候補の形 {EXPECT_RETRIEVAL} で作ったものでない: {_retrievals}"
    )
# b34w-r4: 保存先の候補が、決めた r4 のリランカーで作ったものか（前の b3w・b4w = ruri の保存先や、別の revision の保存先を読んでいないか）
if EXPECT_RERANKER:
    _rerankers = {s: m.get("reranker") for s, m in DATA_MANIFESTS.items()}
    if any(v != EXPECT_RERANKER for v in _rerankers.values()):
        raise RuntimeError(
            f"{BRIDGE_DATA_ID} の保存先が、決めたリランカー {EXPECT_RERANKER['model']}@{EXPECT_RERANKER['revision']} で"
            f"作ったものでない: {_rerankers}"
        )
    print(
        f"候補を作ったリランカー（{'・'.join(DATA_IDS)} とも）: {EXPECT_RERANKER['name']} = "
        f"{EXPECT_RERANKER['model']}@{EXPECT_RERANKER['revision']}"
    )

tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
END = "<|im_end|>"
if END not in tok.get_vocab():
    raise RuntimeError(f"{END} が語彙に無い")


def jem_half(split, qid):
    # eval_jemhopqa / bridge_data と同じ規則（q_id の SHA-1 の偶奇）
    h = int(hashlib.sha1(f"jemhop-half-v1:{split}:{qid}".encode()).hexdigest(), 16)
    return "train" if h % 2 else "eval"


for _src, _dir in DATA_DIRS.items():
    _recs = read_jsonl(os.path.join(_dir, "examples.jsonl"))
    if not _recs:
        raise RuntimeError(f"{_dir} に学習データが無い。bridge_data ノートを先に実行すること")
    # 人の問い（source "jem_train" = bjw）は、学習に回した半分だけから作った保存先か（manifest と、例ごとの q_id の jem_half で確かめる）
    if DATA_MANIFESTS[_src].get("source") == "jem_train":
        _evalq = [
            r["q_id"]
            for r in _recs
            if not (m := re.fullmatch(r"jem_(dev|train)_(.+)", r["q_id"]))
            or jem_half(m.group(1), m.group(2)) != "train"
        ]
        if DATA_MANIFESTS[_src].get("jem_half") != "train" or _evalq:
            raise RuntimeError(
                f"{_dir} が、JEMHopQA の学習に回した半分だけから作った保存先ではない（評価に使う半分の例 {len(_evalq)}）。使わない"
            )
    RECS += [dict(r, src=_src) for r in _recs]


def build(r):
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": r["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    t_ids = tok(answer_text(r["label"]) + END, add_special_tokens=False)["input_ids"]
    return {
        "src": r["src"],  # 出どころ（保存先の名前。b3 / b4）
        "q_id": r["q_id"],
        "label": r["label"],
        "rerank_title": r["rerank_title"],
        "order": r["order"],
        "label_top1": bool(r.get("label_top1")),  # b3: 正解記事が、候補に足した 1 位の資料の記事
        "prefix_ids": p_ids,
        "input_ids": p_ids + t_ids,
        "n_target": len(t_ids),
        # 選ぶ正しさを測るための、候補ごとの出力（終わりの記号は付けない。候補どうしの比べ方をそろえる）
        "cand_ids": [
            tok(answer_text(t), add_special_tokens=False)["input_ids"] for t in r["order"]
        ],
    }


t0 = time.time()
EXAMPLES = [build(r) for r in RECS]
lens = sorted(len(e["input_ids"]) for e in EXAMPLES)
n_long = sum(L > MAX_LEN for L in lens)
TRAIN = [e for e in EXAMPLES if not is_val(e["label"]) and len(e["input_ids"]) <= MAX_LEN]
VAL = [e for e in EXAMPLES if is_val(e["label"]) and len(e["input_ids"]) <= MAX_LEN]
# REPEAT: 出どころごとに学習の例を重ねる（検証は重ねない）。重ねる前の数は TRAIN_UNIQUE に残す
TRAIN_UNIQUE = {s: sum(e["src"] == s for e in TRAIN) for s in DATA_IDS}
if REPEAT:
    TRAIN = [e for e in TRAIN for _ in range(REPEAT.get(e["src"], 1))]
random.Random(SEED).shuffle(TRAIN)
print(
    f"例 {len(EXAMPLES)} → 長すぎて除く {n_long} → 学習 {len(TRAIN)} / 検証 {len(VAL)}"
    f"（正解記事 {len({e['label'] for e in VAL})} 種）（{time.time() - t0:.0f} s）"
)
print(
    "トークン長: 中央値",
    lens[len(lens) // 2],
    "/ 90%",
    lens[int(len(lens) * 0.9)],
    "/ 最大",
    lens[-1],
)
print(
    "入力の末尾（chat template の確認）:",
    repr(tok.decode(EXAMPLES[0]["input_ids"][-EXAMPLES[0]["n_target"] - 12 :])),
)
if MULTI:
    # 出どころごとの例の数（例 → 長すぎて除く → 学習 / 検証）
    print(
        "出どころごと:",
        " / ".join(
            f"{s} 例 {sum(e['src'] == s for e in EXAMPLES)}"
            f" → 長すぎて除く {sum(e['src'] == s and len(e['input_ids']) > MAX_LEN for e in EXAMPLES)}"
            f" → 学習 {sum(e['src'] == s for e in TRAIN)} / 検証 {sum(e['src'] == s for e in VAL)}"
            for s in DATA_IDS
        ),
    )
if REPEAT:
    print(
        "学習の例を重ねる（検証には重ねない）:",
        " / ".join(
            f"{s} {TRAIN_UNIQUE[s]} × {REPEAT[s]} = {TRAIN_UNIQUE[s] * REPEAT[s]}" for s in REPEAT
        ),
        f"→ 学習 {len(TRAIN)}",
    )
if not VAL or not TRAIN:
    raise RuntimeError("学習か検証の例が無い")
if MULTI and not all(any(e["src"] == s for e in VAL) for s in DATA_IDS):
    raise RuntimeError("検証の例が無い出どころがある（出どころごとの線を見られない）")

steps_per_epoch = max(1, len(TRAIN) // GRAD_ACCUM)
TOTAL_STEPS = MAX_STEPS or steps_per_epoch * EPOCHS
print("更新ステップ数:", TOTAL_STEPS)

# %% [markdown]
# ## モデルを読み込み、LoRA を付ける

# %%
# [bt3.1 model]
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup

torch.manual_seed(SEED)
DEV = "cuda"
base = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, revision=REVISION, dtype=torch.bfloat16
).to(DEV)
base.config.use_cache = False
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.enable_input_require_grads()

lcfg = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=LORA_TARGET,
    bias="none",
)
model = get_peft_model(base, lcfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()  # LoRA の重みは fp32 で持つ（計算は bf16 の autocast）
model.print_trainable_parameters()
LORA_MODULES = sorted(
    {n.split(".lora_A")[0] for n, _ in model.named_parameters() if ".lora_A." in n}
)
print("LoRA を付けた層:", len(LORA_MODULES), "例:", LORA_MODULES[:3])


def seq_loss(ids_list, n_target):
    # 末尾 n_target トークンの交差エントロピー（平均）。語彙が大きい（約 25 万）ので、末尾の位置だけロジットを作る
    ids = torch.tensor([ids_list], device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, logits_to_keep=n_target + 1)
    logits = out.logits[0, :-1].float()
    return F.cross_entropy(logits, ids[0, -n_target:])


def example_loss(e):
    return seq_loss(e["input_ids"], e["n_target"])


@torch.no_grad()
def pick(e):
    # 候補ごとに、出力 {"title": "<候補>"} の対数確率の和。最も高い候補を選ぶ（同点なら先の候補）
    scores = []
    for c in e["cand_ids"]:
        scores.append(-seq_loss(e["prefix_ids"] + c, len(c)).item() * len(c))
    return e["order"][max(range(len(scores)), key=lambda j: (scores[j], -j))]


def count_src(examples, hits):
    # 出どころごとの、hits が真の例の数（hits は examples と同じ並びの真偽）
    return {
        s: sum(bool(h) for e, h in zip(examples, hits, strict=True) if e["src"] == s)
        for s in DATA_IDS
    }


@torch.no_grad()
def evaluate(examples, with_loss=True, by_src=False):
    # by_src = True のときは、出どころごとの正解の数も返す
    model.eval()
    losses = [example_loss(e).item() for e in examples] if with_loss else [0.0]
    hits = [pick(e) == e["label"] for e in examples]
    model.train()
    if by_src:
        return sum(losses) / len(losses), sum(hits), count_src(examples, hits)
    return sum(losses) / len(losses), sum(hits)


N_RERANK_VAL = sum(e["rerank_title"] == e["label"] for e in VAL)
TRAIN_CHECK = TRAIN[:TRAIN_CHECK_N]  # TRAIN は並べ替え済み
N_RERANK_TRAIN = sum(e["rerank_title"] == e["label"] for e in TRAIN_CHECK)
print(
    f"今の選び方 rerank が正解記事を選ぶ数: 検証 {N_RERANK_VAL} / {len(VAL)}、学習例の先頭 {N_RERANK_TRAIN} / {len(TRAIN_CHECK)}"
)
VAL_N_SRC = count_src(VAL, [True] * len(VAL))
N_RERANK_VAL_SRC = count_src(VAL, [e["rerank_title"] == e["label"] for e in VAL])
if MULTI:
    print(
        "  出どころごとの検証（rerank / 例）:",
        " / ".join(f"{s} {N_RERANK_VAL_SRC[s]} / {VAL_N_SRC[s]}" for s in DATA_IDS),
    )

# %% [markdown]
# ## いまの選ぶ役を同じ検証の例で測る（b34・b34w）
#
# 学習の前に、いまの選ぶ役（`CURRENT_PICKER`。足し込み済みのモデル）を読み込み、上の `pick` と同じ数え方で検証の例を解かせて、
# 出どころごとの正解の数を出す（学習後の線の比べる相手）。`CURRENT_PICKER` が無い設定（b3 など）では何もしない。


# %%
# [bt3.2 current]
def report_src(before_src, current_src, after_src):
    # 何を数えた表か = 出どころ（保存先）ごとの検証の例で、正解記事を選んだ数。
    # 線 = 学習後の数 ≥ いまの選ぶ役の数 + SRC_LINE_MARGIN[出どころ]（結果を見る前に決めた）。{出どころ: 通過したか} を返す
    print("出どころごとの検証で、正解記事を選んだ数:")
    print("| 出どころ | 検証の例 | rerank | 素の Qwen | いまの選ぶ役 | 学習後 | 線 |")
    print("|---|---|---|---|---|---|---|")
    passed = {}
    for s in DATA_IDS:
        line = "—"
        if SRC_LINE_MARGIN and current_src and s in SRC_LINE_MARGIN:
            need = current_src[s] + SRC_LINE_MARGIN[s]
            passed[s] = after_src[s] >= need
            line = f"{need} 以上（いまの選ぶ役 {current_src[s]} {SRC_LINE_MARGIN[s]:+d}）→ " + (
                "通過" if passed[s] else "届かない"
            )
        print(
            f"| {s} | {VAL_N_SRC[s]} | {N_RERANK_VAL_SRC[s]} | {(before_src or {}).get(s, '—')}"
            f" | {current_src[s] if current_src else '—'} | {after_src[s]} | {line} |"
        )
    for s, ok in passed.items():
        if not ok:
            print(
                f"注意: 出どころ {s} の検証で、学習後が決めた線（いまの選ぶ役 {current_src[s]} {SRC_LINE_MARGIN[s]:+d} 以上）に届かない。先へ進む前に相談する"
            )
    for s in REPEAT:  # 重ねた出どころ（人の問い）は検証の例が少ない
        print(
            f"注意: {s} の検証は {VAL_N_SRC[s]} 例だけ（1 例 = {1 / max(1, VAL_N_SRC[s]):.0%}）。1〜2 例の差は大きく読まない"
        )
    return passed


CURRENT_OK, CURRENT_OK_SRC = None, None
if CURRENT_PICKER:
    t0 = time.time()
    _lora_model = model
    # pick() は大域の model を使うので、測る間だけ model をいまの選ぶ役に差し替える（LoRA 付きのモデルはそのまま残す）
    model = AutoModelForImageTextToText.from_pretrained(
        CURRENT_PICKER["model"],
        revision=CURRENT_PICKER["revision"],
        dtype=torch.bfloat16,
        token=HF_TOKEN,
    ).to(DEV)
    model.eval()
    with torch.no_grad():
        _cur_hits = [pick(e) == e["label"] for e in VAL]
    del model
    torch.cuda.empty_cache()
    model = _lora_model
    CURRENT_OK, CURRENT_OK_SRC = sum(_cur_hits), count_src(VAL, _cur_hits)
    print(
        f"いまの選ぶ役 {CURRENT_PICKER['model']}@{CURRENT_PICKER['revision'][:8]} が正解記事を選ぶ数:"
        f" 検証 {CURRENT_OK} / {len(VAL)}（"
        + " / ".join(f"{s} {CURRENT_OK_SRC[s]} / {VAL_N_SRC[s]}" for s in DATA_IDS)
        + f"）（{time.time() - t0:.0f} s）"
    )

# %% [markdown]
# ## 学習
#
# 1 例ずつ流し、`GRAD_ACCUM` 例ごとに更新する。`SAVE_EVERY` ステップごとに Drive へ保存し、切れたらそこから続ける。
# 学習の前（= 素の Qwen）と、`EVAL_EVERY` ステップごと・最後に、検証損失と選ぶ正しさを出す。

# %%
# [bt4.1 train]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, math.ceil(TOTAL_STEPS * WARMUP_RATIO), TOTAL_STEPS)
LOG_PATH = os.path.join(CKPT_DIR, "log.jsonl")
STATE_PATH = os.path.join(CKPT_DIR, "state.pt")


def log_eval(step, label, extra=None):
    if MULTI:
        # 出どころごとの正解の数も記録して出す（val_ok_src）
        v, ok, ok_src = evaluate(VAL, by_src=True)
        extra = {**(extra or {}), "val_ok_src": ok_src}
    else:
        v, ok = evaluate(VAL)
    rec = {"step": step, "val_loss": v, "val_ok": ok, **(extra or {})}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        f"[{label}] step {step} 検証損失 {v:.4f} / 正解記事を選んだ {ok} / {len(VAL)}（rerank {N_RERANK_VAL}）"
        + (
            "（" + " / ".join(f"{s} {ok_src[s]} / {VAL_N_SRC[s]}" for s in DATA_IDS) + "）"
            if MULTI
            else ""
        ),
        flush=True,
    )
    return rec


step = 0
if os.path.isfile(STATE_PATH):
    st = torch.load(STATE_PATH, map_location=DEV, weights_only=False)
    set_peft_model_state_dict(model, st["lora"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    step = st["step"]
    print(f"チェックポイントから再開: step {step}")
    with open(LOG_PATH) as f:
        BEFORE = next(r for r in map(json.loads, f) if r.get("step") == 0 and "val_ok" in r)
else:
    _, _tr0 = evaluate(TRAIN_CHECK, with_loss=False)
    print(
        f"学習前の学習例（先頭 {len(TRAIN_CHECK)}）で正解記事を選んだ {_tr0} / {len(TRAIN_CHECK)}（rerank {N_RERANK_TRAIN}）"
    )
    BEFORE = log_eval(0, "学習前 = 素の Qwen", {"train_ok": _tr0})


def save_state():
    tmp = STATE_PATH + ".tmp"
    torch.save(
        {
            "lora": get_peft_model_state_dict(model),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "step": step,
        },
        tmp,
    )
    os.replace(tmp, STATE_PATH)


model.train()
t0, run_loss = time.time(), []
while step < TOTAL_STEPS:
    batch = [TRAIN[(step * GRAD_ACCUM + i) % len(TRAIN)] for i in range(GRAD_ACCUM)]
    for e in batch:
        loss = example_loss(e) / GRAD_ACCUM
        loss.backward()
        run_loss.append(loss.item() * GRAD_ACCUM)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    with open(LOG_PATH, "a") as f:
        f.write(
            json.dumps(
                {
                    "step": step,
                    "train_loss": sum(run_loss[-GRAD_ACCUM:]) / GRAD_ACCUM,
                    "lr": sched.get_last_lr()[0],
                }
            )
            + "\n"
        )
    if step % SAVE_EVERY == 0 or step == TOTAL_STEPS:
        save_state()
    if step % 5 == 0:
        el = time.time() - t0
        eta = el / max(1, len(run_loss)) * GRAD_ACCUM * (TOTAL_STEPS - step)
        print(
            f"step {step}/{TOTAL_STEPS} train {sum(run_loss[-GRAD_ACCUM * 5 :]) / len(run_loss[-GRAD_ACCUM * 5 :]):.4f}"
            f" / 残り約 {eta / 60:.0f} 分",
            flush=True,
        )
    if step % EVAL_EVERY == 0 and step != TOTAL_STEPS:
        log_eval(step, "途中")
_after = log_eval(step, "学習後")
AFTER_LOSS, AFTER_OK = _after["val_loss"], _after["val_ok"]
_, AFTER_TRAIN_OK = evaluate(TRAIN_CHECK, with_loss=False)
print("学習終了")
print(
    f"選ぶ正しさ: 検証 {len(VAL)} 問で rerank {N_RERANK_VAL} / 素の Qwen {BEFORE['val_ok']} / 学習後 {AFTER_OK}。"
    f"学習例の先頭 {len(TRAIN_CHECK)} 問で rerank {N_RERANK_TRAIN} / 素の Qwen {BEFORE.get('train_ok')} / 学習後 {AFTER_TRAIN_OK}"
)
# 今の選び方が外した検証の例のうち、学習後に正解記事を選んだ数（選ぶ役で直る分）と、その逆（選ぶ役で外れる分）
model.eval()
with torch.no_grad():
    _picks = [(e, pick(e)) for e in VAL]
model.train()
VAL_FIXED = sum(e["rerank_title"] != e["label"] and t == e["label"] for e, t in _picks)
VAL_BROKEN = sum(e["rerank_title"] == e["label"] and t != e["label"] for e, t in _picks)
print(
    f"検証で、rerank が外して学習後は当てた {VAL_FIXED} / rerank が当てて学習後は外した {VAL_BROKEN}"
    f"（rerank が外した {len(VAL) - N_RERANK_VAL}）"
)
# b3: 検証を「1 位の資料の記事が正解の例」と「それ以外（b2 と同じ問い）」に分けて数える
VAL_TOP1 = [(e, t) for e, t in _picks if e["label_top1"]]
VAL_REST = [(e, t) for e, t in _picks if not e["label_top1"]]
VAL_TOP1_OK = sum(t == e["label"] for e, t in VAL_TOP1)
VAL_REST_OK = sum(t == e["label"] for e, t in VAL_REST)
# それ以外の例で、足した 1 位の資料の記事を誤って選んだ数（候補を足したことによる損）
VAL_REST_TOP1_PICK = sum(t != e["label"] and t == e["order"][-1] for e, t in VAL_REST)
if PREV_PICKER:
    print(
        f"検証の内訳: 1 位の資料の記事が正解の例 {len(VAL_TOP1)} 問で学習後 {VAL_TOP1_OK} /"
        f" それ以外 {len(VAL_REST)} 問で学習後 {VAL_REST_OK}（うち、外した中で候補の最後の記事を選んだ {VAL_REST_TOP1_PICK}）"
    )
    print(
        f"いまの選ぶ役 b2-t1 が同じ検証の問いで選べる数: {PREV_PICKER[1]}（b2 の検証 {PREV_PICKER[0]} 例で）→ 学習後 {AFTER_OK}"
    )
    if len(VAL_REST) != PREV_PICKER[0]:
        print(
            f"注意: 1 位の資料の記事が正解でない検証の例が {len(VAL_REST)} で、b2 の検証 {PREV_PICKER[0]} と違う。線をそのまま使わずに相談する"
        )
    if AFTER_OK <= PREV_PICKER[1]:
        print(
            "注意: 学習後も、検証でいまの選ぶ役 b2-t1 より正解記事を選べていない（決めた線を満たさない）。先へ進む前に相談する"
        )
AFTER_OK_SRC = _after.get("val_ok_src")
SRC_LINES = None
if MULTI:
    # 出どころごとの表と線（線は CURRENT_PICKER・SRC_LINE_MARGIN があるとき = b34）
    SRC_LINES = report_src(BEFORE.get("val_ok_src"), CURRENT_OK_SRC, AFTER_OK_SRC)
# b34w-r4: 検証の合計で、いまの選ぶ役（同じ検証の例 = r4 で作った候補で、学習の前に測った数）と学習後を並べる
TOTAL_LINE = None
if BRIDGE_DATA_ID in TOTAL_LINE_MARGIN and CURRENT_OK is not None:
    _m = TOTAL_LINE_MARGIN[BRIDGE_DATA_ID]
    TOTAL_LINE = {
        "val": len(VAL),
        "current": CURRENT_OK,
        "after": AFTER_OK,
        "diff": AFTER_OK - CURRENT_OK,
        "margin": _m,
        "passed": None if _m is None else AFTER_OK >= CURRENT_OK + _m,
    }
    print(
        f"検証の合計（{len(VAL)} 例。r4 で作った候補）で正解記事を選んだ数: いまの選ぶ役 {CURRENT_PICKER['revision'][:8]} {CURRENT_OK}"
        f" / 学習後 {AFTER_OK}（差 {AFTER_OK - CURRENT_OK:+d}）"
        + (
            " / 線はまだ決めていない（TOTAL_LINE_MARGIN が None）"
            if _m is None
            else f" / 線 {CURRENT_OK + _m} 以上（いまの選ぶ役 {CURRENT_OK} {_m:+d}）→ "
            + ("通過" if TOTAL_LINE["passed"] else "届かない。先へ進む前に相談する")
        )
    )
if AFTER_OK <= BEFORE["val_ok"]:
    print("注意: 学習後も、検証で素の Qwen より正解記事を選べていない。先へ進む前に相談する")
if AFTER_OK <= N_RERANK_VAL:
    print(
        "注意: 学習後も、検証で今の選び方 rerank より正解記事を選べていない（決めた線を満たさない）。先へ進む前に相談する"
    )

# %% [markdown]
# ## 元の重みに足し込んで保存する
#
# `sft_train` と同じ。transformers の `save_pretrained` は使わず、元の safetensors に LoRA の差分 `B·A·(alpha/r)` を足し、
# 同じファイル名・同じ重みの名前・同じ dtype で書き出す。config・tokenizer・chat template は元のファイルをそのまま使う。

# %%
# [bt5.1 merge]
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE_DIR = snapshot_download(MODEL_ID, revision=REVISION, local_dir="/content/base_model")
OUT_DIR = f"/content/merged_{TAG}"
shutil.rmtree(OUT_DIR, ignore_errors=True)
os.makedirs(OUT_DIR)

lora_sd = {n: p.detach() for n, p in model.named_parameters() if ".lora_" in n}
scale = LORA_ALPHA / LORA_R
DELTAS = {}
for mod in LORA_MODULES:
    A = lora_sd[f"{mod}.lora_A.default.weight"].float()
    B = lora_sd[f"{mod}.lora_B.default.weight"].float()
    key = mod.removeprefix("base_model.model.") + ".weight"
    DELTAS[key] = (B @ A) * scale

n_merged = 0
shards = sorted(glob.glob(os.path.join(BASE_DIR, "*.safetensors")))
for shard in shards:
    with safe_open(shard, "pt") as f:
        meta = f.metadata()
    sd = load_file(shard)
    for key, delta in DELTAS.items():
        if key in sd:
            w = sd[key]
            if w.shape != delta.shape:
                raise RuntimeError(f"{key} の形が合わない: {w.shape} vs {delta.shape}")
            sd[key] = (w.float() + delta.cpu()).to(w.dtype).contiguous()
            n_merged += 1
    save_file(sd, os.path.join(OUT_DIR, os.path.basename(shard)), metadata=meta)
if n_merged != len(DELTAS):
    raise RuntimeError(
        f"足し込めた重みが {n_merged} / {len(DELTAS)}。重みの名前の対応を確認すること"
    )

# 重み以外（config・tokenizer・chat template・index など）は元のファイルをそのままコピーする
for p in glob.glob(os.path.join(BASE_DIR, "*")):
    name = os.path.basename(p)
    if os.path.isfile(p) and not name.endswith(".safetensors") and name != "README.md":
        shutil.copy(p, os.path.join(OUT_DIR, name))

# 構造が元と同一か確かめる（重みの名前・形・dtype がすべて一致）
for shard in shards:
    out = os.path.join(OUT_DIR, os.path.basename(shard))
    with safe_open(shard, "pt") as a, safe_open(out, "pt") as b:
        if set(a.keys()) != set(b.keys()):
            raise RuntimeError("重みの名前の集合が元と違う")
        for k in a.keys():
            sa, sb = a.get_slice(k), b.get_slice(k)
            if sa.get_shape() != sb.get_shape() or sa.get_dtype() != sb.get_dtype():
                raise RuntimeError(f"{k} の形か dtype が元と違う")
print(f"足し込んだ重み {n_merged} 個。重みの名前・形・dtype は元と一致")

# 足し込んだモデルを読み直し、LoRA 付きのモデルと検証損失・選ぶ正しさがほぼ同じか確かめる
check = VAL[:50]
lora_val, lora_ok = evaluate(check)
opt = None
del model, base
torch.cuda.empty_cache()
model = AutoModelForImageTextToText.from_pretrained(OUT_DIR, dtype=torch.bfloat16).to(DEV)
merged_val, merged_ok = evaluate(check)
print(
    f"検証損失（{len(check)} 例）: LoRA 付き {lora_val:.4f} / 足し込み後 {merged_val:.4f}。"
    f"正解記事を選んだ {lora_ok} / {merged_ok}"
)
if abs(merged_val - lora_val) > 0.05 * max(1.0, lora_val):
    raise RuntimeError("足し込み後の損失がずれている。マージの手順を確認すること")

# %% [markdown]
# ## Hugging Face に置く

# %%
# [bt6.1 push]
from huggingface_hub import HfApi

# アップロードは別のプロセスで動かし、UPLOAD_TIMEOUT_S 秒で打ち切って UPLOAD_TRIES 回までやり直す
# （2026-11-21 の朝、dpo_train の 2 本とも upload_folder が表示なしで 1 時間以上止まった。ふだんは 13〜17 秒）。
# 打ち切った回が HF ではコミットまで済んでいたときは、次の回は同じ中身を上げることになり、upload_folder は空のコミットを作らずに
# いまの最新のコミット（= 済んでいた回のコミット）の sha を返す（huggingface_hub 0.36・2.4 の create_commit の「変更なし」の扱い）。
# トークンは子のプロセスの環境変数で渡す（コマンドの引数・表示には出さない）
UPLOAD_TIMEOUT_S = 600  # 1 回の上限（秒）
UPLOAD_TRIES = 3
UPLOAD_TICK_S = 60  # 待っている間、この秒数ごとに 1 行出す
UPLOAD_SCRIPT = (
    "import os, sys\n"
    "from huggingface_hub import HfApi\n"
    "info = HfApi(token=os.environ['HF_TOKEN']).upload_folder("
    "repo_id=sys.argv[1], folder_path=sys.argv[2], commit_message=sys.argv[3])\n"
    "print('UPLOAD_OID', info.oid, flush=True)\n"
)


def upload_folder_retry(token, repo_id, folder_path, commit_message):
    # 上げたコミットの sha を返す。UPLOAD_TRIES 回とも打ち切りかエラーなら止まる
    import re
    import signal
    import subprocess
    import sys
    import tempfile

    env = dict(os.environ, HF_TOKEN=token or "", HF_HUB_DISABLE_PROGRESS_BARS="1")
    for n in range(1, UPLOAD_TRIES + 1):
        t0 = time.time()
        print(
            f"アップロード {n} / {UPLOAD_TRIES} 回目を始めた（{UPLOAD_TIMEOUT_S} 秒で打ち切る）",
            flush=True,
        )
        with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
            proc = subprocess.Popen(
                [sys.executable, "-c", UPLOAD_SCRIPT, repo_id, folder_path, commit_message],
                stdout=out,
                stderr=err,
                env=env,
                start_new_session=True,  # 打ち切るときに、子が作ったプロセスもまとめて止める
            )
            code = None
            while code is None and time.time() - t0 < UPLOAD_TIMEOUT_S:
                try:
                    code = proc.wait(
                        timeout=min(UPLOAD_TICK_S, UPLOAD_TIMEOUT_S - (time.time() - t0))
                    )
                except subprocess.TimeoutExpired:
                    if time.time() - t0 < UPLOAD_TIMEOUT_S:
                        print(
                            f"  {n} 回目: {time.time() - t0:.0f} 秒（まだ終わっていない）",
                            flush=True,
                        )
            if code is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                print(
                    f"アップロード {n} 回目: {time.time() - t0:.0f} 秒で打ち切った（止まっていた）",
                    flush=True,
                )
                continue
            out.seek(0)
            err.seek(0)
            m = re.search(r"^UPLOAD_OID ([0-9a-f]{40})$", out.read(), re.M)
            if code == 0 and m:
                print(
                    f"アップロード {n} 回目: {time.time() - t0:.0f} 秒で終わった（{m.group(1)}）",
                    flush=True,
                )
                return m.group(1)
            last = (err.read().strip().splitlines() or ["（エラーの表示なし）"])[-1]
            if token:
                last = last.replace(token, "***")
            print(
                f"アップロード {n} 回目: {time.time() - t0:.0f} 秒でエラー（{last[:300]}）",
                flush=True,
            )
    raise RuntimeError(
        f"アップロードが {UPLOAD_TRIES} 回とも止まった。もう一度 Ctrl+F9（チェックポイントから再開する）"
    )


# トークンは最初のセルで取ったもの（HF_TOKEN）を使う（2026-11-21: 長い学習の後、このセルの userdata.get がタブが後ろにあって時間切れで止まった）。
# このセルを単独で実行したとき（HF_TOKEN が無い）だけ取り直す
if not globals().get("HF_TOKEN"):
    try:
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception as _e:  # noqa: BLE001
        raise RuntimeError(
            f"HF_TOKEN を取れない（{type(_e).__name__}）。タブを前に出して、もう一度 Ctrl+F9（チェックポイントから再開する）"
        ) from None
api = HfApi(token=HF_TOKEN)
user = api.whoami()["name"]
repo_id = f"{user}/{HF_REPO_NAME}" + ("-smoke" if SMOKE else "")
# 選ぶ役に見せる資料の数（bridge_data が上書きした BRIDGE_SOURCE_TOP。上書きしていない保存先 = b1〜b4 は提出用ノートの土台の 3）
N_SOURCE = (DATA_MANIFEST.get("retrieval") or {}).get("BRIDGE_SOURCE_TOP", 3)

if MULTI and any(DATA_MANIFESTS[s].get("source") == "jem_train" for s in DATA_IDS):
    # b34wj: b34w の 2 つに、JEMHopQA の手元評価の問いのうち学習に回した半分の 2 段の問い（bjw）を足した例。学習の例だけ REPEAT 倍に重ねた
    _n_src = {
        k: sum(TRAIN_UNIQUE[s] for s in DATA_IDS if DATA_MANIFESTS[s].get("source") == k)
        for k in ("m2", "q2", "jem_train")
    }
    _rep = " / ".join(f"{s} {k} 倍" for s, k in REPEAT.items())
    _data_text = f"""- 学習データ: 次の 3 つの 2 段の問いに、同じチャンクからの検索結果の上位 {N_SOURCE} 件と、資料に出てくる記事の候補（最後に、検索結果の 1 位の資料の記事も入れる）を付け、
  答えの記事を出力にしたもの。例 {sum(_n_src.values())}（検証 {len(VAL)} は除く。学習では {_rep} に重ねて {len(TRAIN)}）
  (1) 運営配布の日本語 Wikipedia チャンクから機械的に（型どおりの文で）作った 2 段の問い（「『作品』の監督は何年生まれですか？」など）{_n_src["m2"]} 例
  (2) 同じチャンクから、記事 X の本文に記事 Y の名前が出てくる組を機械的に選び、問いの書き手（Qwen/Qwen3.5-0.8B を JSQuAD・JaQuAD の問いで追加学習した自作のモデル）に
  1 段の問いを書かせて機械的につないだ 2 段の問い（機械的な規則と回答モデルの答えでふるったもの）{_n_src["q2"]} 例
  (3) JEMHopQA の 2 段の問いのうち、手元評価の問いを 2 つに分けた片方（評価に使う半分は除いた）{_n_src["jem_train"]} 例。正解は JEMHopQA の 2 つ目以降の正解記事

## 使用データと帰属表示

- 問い・検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0、https://creativecommons.org/licenses/by-sa/4.0/ ）。改変あり（問いの文を作り、検索結果と候補を付けた。自作の問いの書き手による問いの生成を含む）
- 問いの書き手の学習データ: JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0 / JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD , CC BY-SA 3.0 Unported
- JEMHopQA: Ishii et al., https://github.com/aiishii/JEMHopQA , CC BY-SA 4.0。(3) の問いと正解記事を使い、改変あり（検索結果と候補を付けた）"""
elif MULTI:
    # b34・b34w: 機械的な 2 段の問い（b3・b3w = source m2）と、書き手の 2 段の問い（b4・b4w = source q2。train 側）を合わせた例。
    # 候補の作り方は同じ（上で確かめた）。例の数は出どころの問いの種類（manifest の source）ごとに数える
    _n_src = {
        k: sum(
            e["src"] == s for e in TRAIN for s in DATA_IDS if DATA_MANIFESTS[s].get("source") == k
        )
        for k in ("m2", "q2")
    }
    _data_text = f"""- 学習データ: 次の 2 つの 2 段の問いに、同じチャンクからの検索結果の上位 {N_SOURCE} 件と、資料に出てくる記事の候補（最後に、検索結果の 1 位の資料の記事も入れる）を付け、
  答えの記事を出力にしたもの。例 {len(TRAIN)}（検証 {len(VAL)} は除く）。手元評価に使う記事を含む問いは除いてある
  (1) 運営配布の日本語 Wikipedia チャンクから機械的に（型どおりの文で）作った 2 段の問い（「『作品』の監督は何年生まれですか？」など）{_n_src["m2"]} 例
  (2) 同じチャンクから、記事 X の本文に記事 Y の名前が出てくる組を機械的に選び、問いの書き手（Qwen/Qwen3.5-0.8B を JSQuAD・JaQuAD の問いで追加学習した自作のモデル）に
  1 段の問いを書かせて機械的につないだ 2 段の問い（機械的な規則と回答モデルの答えでふるったもの）{_n_src["q2"]} 例

## 使用データと帰属表示

- 問い・検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0、https://creativecommons.org/licenses/by-sa/4.0/ ）。改変あり（問いの文を作り、検索結果と候補を付けた。自作の問いの書き手による問いの生成を含む）
- 問いの書き手の学習データ: JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0 / JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD , CC BY-SA 3.0 Unported
- JEMHopQA（Ishii et al., https://github.com/aiishii/JEMHopQA , CC BY-SA 4.0）は、手元評価の問い・記事を学習から除く確かめにだけ使った"""
elif DATA_MANIFEST.get("source", "jemhopqa") == "m2":
    # b3: 候補の最後に、検索結果の 1 位の資料の記事も入れてある
    _cand_text = (
        "（最後に、検索結果の 1 位の資料の記事も入れる）"
        if (DATA_MANIFEST.get("retrieval") or {}).get("BRIDGE_TOP1")
        else ""
    )
    _data_text = f"""- 学習データ: 運営配布の日本語 Wikipedia チャンクから機械的に（型どおりの文で）作った 2 段の問い
  （「『作品』の監督は何年生まれですか？」など。たどり始めの記事と答えの記事が分かっている）に、同じチャンクからの検索結果の上位 {N_SOURCE} 件と、
  資料に出てくる記事の候補{_cand_text}を付け、答えの記事を出力にしたもの。例 {len(TRAIN)}（検証 {len(VAL)} は除く）。手元評価に使う記事を含む問いは除いてある

## 使用データと帰属表示

- 問い・検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0、https://creativecommons.org/licenses/by-sa/4.0/ ）。改変あり（問いの文を作り、検索結果と候補を付けた）
- JEMHopQA（Ishii et al., https://github.com/aiishii/JEMHopQA , CC BY-SA 4.0）は、手元評価の問い・記事を学習から除く確かめにだけ使った"""
else:
    _data_text = f"""- 学習データ: JEMHopQA の 2 段の問い（手元評価に使う問いを除く）に、配布 Wikipedia チャンクからの検索結果の上位 {N_SOURCE} 件と、
  資料に出てくる記事の候補を付け、JEMHopQA の正解記事（2 つ目）を出力にしたもの。例 {len(TRAIN)}（検証 {len(VAL)} は除く）

## 使用データと帰属表示

- JEMHopQA: Ishii et al., https://github.com/aiishii/JEMHopQA , CC BY-SA 4.0。問いと正解記事を使い、改変あり（検索結果と候補を付けた）
- 検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0、https://creativecommons.org/licenses/by-sa/4.0/ ）"""

if EXPECT_RERANKER:
    # b34w-r4: 候補を作った検索の並べ替えに使ったリランカー（自分で追加学習したもの）をデータの説明に足す
    _data_text = _data_text.replace(
        "\n\n## 使用データと帰属表示",
        f"\n- 候補を作った検索の並べ替え（リランカー）: 自作の `{EXPECT_RERANKER['model']}`（revision `{EXPECT_RERANKER['revision']}`）"
        "\n\n## 使用データと帰属表示",
        1,
    )
readme = f"""---
license: apache-2.0
base_model: {MODEL_ID}
---

# {repo_id.split("/")[1]}

`{MODEL_ID}`（revision `{REVISION}`）を LoRA で追加学習し、差分を元の重みに足し込んだモデル。
構造・config・tokenizer・chat template は元のモデルと同一。
東大 松尾・岩澤研 LLM講座2 2026 最終課題（RAG コンペ）の開発モデル。
2 段階で調べる質問で、検索の上位 {N_SOURCE} 件の資料と質問を読み、資料に出てくる記事の候補から次に調べる記事を 1 つ選ぶ役
（出力は JSON `{{"title": "<候補の記事名>"}}`。選んだ記事のチャンクを検索結果に加えるのに使う）。

- 学習: `{TAG}`。LoRA r={LORA_R}, alpha={LORA_ALPHA}, lr={LR}, 実効バッチ {GRAD_ACCUM}, 更新 {TOTAL_STEPS} ステップ。損失は出力の部分だけ
{_data_text}
"""
with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme)

# 同じリポジトリに新しいコミットを足すだけ（前の revision は消さない・書き換えない。提出用ノートは revision で固定している）
api.create_repo(repo_id, private=True, exist_ok=True)
sha = upload_folder_retry(HF_TOKEN, repo_id, OUT_DIR, f"{TAG}")
result = {
    "tag": TAG,
    "repo_id": repo_id,
    "revision": sha,
    "data_manifest": DATA_MANIFEST,
    "before": BEFORE,
    "after": {"val_loss": AFTER_LOSS, "val_ok": AFTER_OK, "train_ok": AFTER_TRAIN_OK},
    "rerank": {"val_ok": N_RERANK_VAL, "train_ok": N_RERANK_TRAIN},
    "val_fixed": VAL_FIXED,
    "val_broken": VAL_BROKEN,
    "val_top1": {"n": len(VAL_TOP1), "ok": VAL_TOP1_OK},
    "val_rest": {"n": len(VAL_REST), "ok": VAL_REST_OK, "picked_top1": VAL_REST_TOP1_PICK},
    "prev_picker": PREV_PICKER,
    "n": {"train": len(TRAIN), "val": len(VAL), "train_check": len(TRAIN_CHECK)},
    "lora_val_loss": lora_val,
    "merged_val_loss": merged_val,
    "total_steps": TOTAL_STEPS,
}
if MULTI:
    # 出どころごとの数（検証の例・rerank・素の Qwen・いまの選ぶ役・学習後）と線、保存先ごとの manifest
    result.update(
        {
            "data_ids": DATA_IDS,
            "data_manifests": DATA_MANIFESTS,
            "n_src": {
                s: {
                    "train": sum(e["src"] == s for e in TRAIN),
                    "val": VAL_N_SRC[s],
                }
                for s in DATA_IDS
            },
            "val_src": {
                "rerank": N_RERANK_VAL_SRC,
                "before": BEFORE.get("val_ok_src"),
                "current": CURRENT_OK_SRC,
                "after": AFTER_OK_SRC,
            },
            "current_picker": dict(CURRENT_PICKER or {}, val_ok=CURRENT_OK),
            "src_line_margin": SRC_LINE_MARGIN,
            "src_lines_passed": SRC_LINES,
        }
    )
if EXPECT_RERANKER:
    # b34w-r4: 候補を作ったリランカーと、検証の合計の並び（いまの選ぶ役 / 学習後 / 線）
    result.update(reranker=EXPECT_RERANKER, total_line=TOTAL_LINE)
with open(os.path.join(CKPT_DIR, "result.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"BRIDGE_TRAIN DONE {repo_id}@{sha}")
print("提出用ノートの BRIDGE_QWEN_MODEL に書く値:")
print(f'    "model": "{repo_id}",')
print(f'    "revision": "{sha}",')
print(
    f"選ぶ正しさ（検証 {len(VAL)} 問）: rerank {N_RERANK_VAL} / 素の Qwen {BEFORE['val_ok']} / 学習後 {AFTER_OK}"
)
print(
    f"検証で、rerank が外して学習後は当てた {VAL_FIXED} / rerank が当てて学習後は外した {VAL_BROKEN}"
)
if PREV_PICKER:
    print(
        f"検証の内訳: 1 位の資料の記事が正解の例 {VAL_TOP1_OK} / {len(VAL_TOP1)}、それ以外 {VAL_REST_OK} / {len(VAL_REST)}。"
        f"いまの選ぶ役 b2-t1 が選べる数 {PREV_PICKER[1]} → 学習後 {AFTER_OK}"
    )
if MULTI:
    print(
        "出どころごと（検証の例: rerank / 素の Qwen / いまの選ぶ役 / 学習後 → 線）: "
        + " / ".join(
            f"{s} {VAL_N_SRC[s]} 例: {N_RERANK_VAL_SRC[s]} / {(BEFORE.get('val_ok_src') or {}).get(s, '—')}"
            f" / {CURRENT_OK_SRC[s] if CURRENT_OK_SRC else '—'} / {AFTER_OK_SRC[s]}"
            + (
                f" → {'通過' if SRC_LINES[s] else '届かない'}"
                if SRC_LINES and s in SRC_LINES
                else ""
            )
            for s in DATA_IDS
        )
    )
if TOTAL_LINE:
    print(
        f"検証の合計（{TOTAL_LINE['val']} 例）: いまの選ぶ役 {CURRENT_PICKER['revision'][:8]} {TOTAL_LINE['current']}"
        f" / 学習後 {TOTAL_LINE['after']}（差 {TOTAL_LINE['diff']:+d}）"
        + (
            ""
            if TOTAL_LINE["passed"] is None
            else f" → 線 {'通過' if TOTAL_LINE['passed'] else '届かない'}"
        )
    )
if EXPECT_RERANKER:
    print(
        f"候補を作ったリランカー: {EXPECT_RERANKER['model']}@{EXPECT_RERANKER['revision']}"
        "（提出用ノートの RERANKER_CONFIGS にも同じ revision を書くこと。選ぶ役とリランカーは組で使う）"
    )

# %% [markdown]
# ## 終わったらランタイムを解放する
#
# ここまで来たら、学習したモデルは HF に上がっている。出力が Drive のノートに保存されるのを待ってから、ランタイムを解放する（GPU の課金を止める）。
# 途中のセルがエラーで止まったときはここまで来ないので、解放しない（足し込みの確かめで止まったときに、作ったモデルを消さないため）。

# %%
# [bt7.1 release]
import sys  # noqa: E402

AUTO_RELEASE = True  # False: 解放しない（続けて同じランタイムを使うとき）
RELEASE_WAIT_S = 120  # 解放の前に待つ秒数（ノートの出力が Drive に保存されるのを待つ）
if AUTO_RELEASE and not SMOKE and "google.colab" in sys.modules:
    from google.colab import runtime

    print(
        f"BRIDGE_TRAIN の全部のセルが終わった。{RELEASE_WAIT_S} 秒後にランタイムを解放する（GPU の課金を止める）"
    )
    time.sleep(RELEASE_WAIT_S)
    runtime.unassign()
