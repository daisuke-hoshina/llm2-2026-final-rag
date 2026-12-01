# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: A100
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
# # 回答 LLM の DPO: SFT 済みの回答モデルを LoRA で DPO 学習し、マージして Hugging Face に置く
#
# `dpo_sample` ノートが作った組（同じ問いと資料 10 件に対する、正解の答えと不正解の答え）で学習する。
# 参照モデル = 元の回答モデル（LoRA を外した状態で計算する。メモリはモデル 1 つ分）。
# 損失 = DPO（β）+ RPO_ALPHA × 良い答えの 1 トークンあたりの負の対数尤度（答えの書式が崩れるのを防ぐ）。
# 最後に LoRA の差分を元の回答モデルの safetensors に直接足し込む（構造・config は元と同一。ルール 6.1）。
#
# ## 使い方
#
# 1. ランタイムのタイプ: **A100**、ランタイムのバージョン **2026.07**
# 2. Colab のシークレットに `HF_TOKEN`（書き込み権限）
# 3. **Ctrl+F9**。初回はインストール後に自動で再起動する → **もう一度 Ctrl+F9**
# 4. 最後に `DPO_TRAIN DONE` と、提出用ノートに書く `model` / `revision` が出たら終わり。
#    途中で切れても、もう一度 Ctrl+F9 で Drive のチェックポイントから続ける

# %%
# [dpo0.1 setup]
import glob
import importlib.metadata as md
import json
import math
import os
import random
import re
import shutil
import time
import unicodedata
import urllib.request
from collections import Counter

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


HF_TOKEN = take_secret("HF_TOKEN")  # HF に置くセルもこれを使う
os.environ["HF_TOKEN"] = HF_TOKEN
BASELINE_NOTEBOOK = (
    "/content/drive/MyDrive/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb"
)
# MANUAL のとき、このノート（いまの設定 = c2r）が使うもの。聞かれたときにまとめて上げれば、あとで聞かれない
MANUAL_NEEDS = [
    "マイドライブ/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb（ファイル）",
    "マイドライブ/LLM講座最終コンペ_work/dpo の c2-q2wr・m2r-dpo3r2・q2w-m2b（フォルダ）",
    "マイドライブ/LLM講座最終コンペ_work/sft の c2・m2r・q2w（フォルダ）",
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


import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("bf16 が使える GPU が無い。ランタイムのタイプで A100 を選ぶこと")
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

PEFT_VERSION = "0.21.2"  # sft_train と同じ
if (
    (installed("vllm") or "").startswith("0.26.0")
    and installed("peft") == PEFT_VERSION
    and not installed("torchao")
):
    print("インストール済み。続行する")
else:
    if not (installed("vllm") or "").startswith("0.26.0"):
        with capture_output() as cap:
            res = get_ipython().run_cell(
                cached_wheel_step(load_steps(BASELINE_NOTEBOOK)["step0.1"])
            )
        if not res.success or not (installed("vllm") or "").startswith("0.26.0"):
            print(cap.stdout[-3000:])
            raise RuntimeError("インストールに失敗した")
    get_ipython().system(f"pip install -q peft=={PEFT_VERSION} > /tmp/pip_peft.log 2>&1")
    get_ipython().system("pip uninstall -y -q torchao > /tmp/pip_torchao.log 2>&1")
    if installed("peft") != PEFT_VERSION or installed("torchao"):
        print(open("/tmp/pip_peft.log").read()[-3000:])
        raise RuntimeError("peft のインストールに失敗した")
    get_ipython().system("pip install -q flash-linear-attention > /tmp/pip_fla.log 2>&1")
    print("インストール完了。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

# %% [markdown]
# ## 設定

# %%
# [dpo1.1 config]
SAMPLE_TAG = "jn1-q2wprd"  # 2026-11-27 から既定は jn1-q2wprd（いまの回答モデル q2wprd の上に、はい・いいえの判断の組 jn1-q2wprd だけで 1 段学習する。下の jn1-q2wprd の説明。q2wprds-m2b に戻せば前の既定）。
# 2026-11-24 09:14〜2026-11-27 の既定は q2wprds-m2b（q2wprd-m2b に答えの切り出しの組 sp2-m2b を足したもの。09:48 に sp1-m2b から sp2-m2b に替えた。下の q2wprds-m2b の説明。q2wcrhd-m2b に戻せば前の既定）。
# 2026-11-23 07:20〜2026-11-24 09:14 の既定は q2wcrhd-m2b（C の並びで取り直した 2 段・1 段の組 + 年月日の組 + m2r。下の q2wcrhd-m2b の説明。q2wprd-m2b に戻せば前の既定）。
# 2026-11-22 14:23〜2026-11-23 07:20 の既定は q2wprd-m2b（q2wpr-m2b に年月日の組 dt1-m2b を足したもの。下の q2wprd-m2b の説明。q2wpr-m2b に戻せば前の既定）。
# 2026-11-22 12:40〜14:23 の既定は q2wpr-m2b（q2wr-m2b と同じ作り・同じ設定で、2 段の組だけ run048 の並びで取り直した q2wp-m2b。q23r-m2b に戻せば前の既定）。
# 2026-11-20 22:2x〜2026-11-22 の既定は q23r-m2b。q23rd-m2b = q23r-m2b に、q2w-m2b・q3x-m2b の保存から作る「資料の番号だけ違う組」（D、下の CITE_TAGS）を足したもの（2026-11-20 22:25 ユーザーの決定「いま用意して並べて学習」。リポジトリでは q23r-m2b のまま。D 用のノートは SAMPLE_TAG の行だけを替えた写し）。q23r-m2b = 下の SAMPLE_SETS（m2b から学習し直す A の 2 周目。前回の 2 段の組 q2w-m2b + q3x の問いを m2b に答えさせた組 q3x-m2b + 1 位が正しい 1 段の組 m2r-dpo3r2。2026-11-20 22:2x ユーザーの決定「前のモデルから学習し直す」）。q3xr-q2wr = 下の SAMPLE_SETS（書き手の 2 段の問い q3x の使える 1,503 問を、いまの検索の並び（run040）で q2wr に答えさせた組 q3x-q2wr + 1 位が正しい 1 段の組 m2r-dpo3r2 を同じ数まで。A の 2 周目。2026-11-20 合意）。c2r-q2wr = 下の SAMPLE_SETS（比較の問いの組を種類ごとに向きをそろえたもの + 1 段・2 段を守る組。2026-11-20 合意 = ダイアログ「種類ごとにそろえる」「1 段と 2 段の両方」）。q2wr-m2b = 下の SAMPLE_SETS（q2w-m2b の 219 組 + 1 位が正しい 1 段の問いの組。2026-11-19 合意 = ダイアログ「1 位が正しい組を足して学習し直す」）。q2w-m2b = 問いの書き手（qwen3.5-0.8b-rag-qgen）が書いた 2 段の問い（syn_q2v の q2w、train 927 問）を run040 の検索にかけ、192c538b に答えさせた組（219 組。2026-11-19 合意 = ダイアログ「219 組で学習」。m2f-m2b の 131 組は合わせない）。m2f-m2b = m2e-m2b と同じ問い・同じ作り方で、資料だけ新しい最高 run040 の検索のもの（2026-11-18 13:00 JST 合意。m2e-m2b は使わない）。m2e-m2b = run037 の検索で作り直した 2 段の問い（m2b + m2c の問い。落としていた問いも含む）を 192c538b に答えさせた組（2026-11-18 合意）。m2br = 下の SAMPLE_SETS（m2b の組 + 逆向きの組。2026-11-16 合意）。m2cd = 下の SAMPLE_SETS（m2c + 落としていた問い + 名前を答える問い。2026-11-16 合意）。m2c-m2b = m2c（m2b + 相方・師事・親会社・グループ、血液型・身長・没年。2026-11-15 合意）を 192c538b に答えさせた組。m2b-dpo3r2 = 「誰の事実か」を追う 2 段の問い（m2b、186 組。2026-11-15 合意）。c1-dpo3r2 = 比較の問いだけ（c1、組は正解から作る）。4 周目は "d5-dpo3r2"（d5 = d4 と同じ作り方、検索は run020 の HOP2Q tail）。dpo_sample の保存先 WORK_DIR/dpo/<SAMPLE_TAG>（= <DATA_ID>-<BASE_NAME>）
# 3 周目: d4-dpo1-r1 = 1 エポック（b87411b7、run018 0.45017）、d4-dpo1-r2 = 同じ組で 3 エポック（866bf9eb、run019 0.45515）
RUN_NAME = "r1"  # q2wpr-m2b-r1: 設定は q2wr-m2b-r1 と同じ（元 m2b・6 エポック・検証 60・間隔 23）。違いは 2 段の組（q2w-m2b → q2wp-m2b）だけ。q23r-m2b-r1: 設定は q2wr-m2b-r1 と同じ（元も同じ m2b）で、エポックだけ組の数で決める（下の EPOCHS の決め方）。q3xr-q2wr-r1: 設定は q2wr-m2b-r1 と同じで、エポックだけ組の数で決める（下の EPOCHS の決め方）。c2r-q2wr-r1: 2 エポック（約 180 更新。q2wr-m2b-r1 は 138 更新）。q2wr-m2b-r1: 設定は q2w-m2b-r2 と同じ（6 エポック）。違いは足した組だけ。q2w-m2b-r2（2026-11-19 合意 = ダイアログ「強めて学習し直す」）: 同じ 219 組でエポックだけ 3 → 6。r1（3 エポック = b190a522）は検証の margin 0.289 で線 0.5 に届かず、検証の loss が最後まで下がり続けていた。それまでの r1 = 設定は 3 周目の r2（866bf9eb）と同じ（3 エポック）。c1・m2b の元は 866bf9eb、m2c の元は 192c538b
# q23r-m2b は r2 = r1 と同じ組を 6 エポック（2026-11-21 13:00 ごろ、ユーザーの決定。経緯は下の EPOCHS のところ）。
# "r1" に戻すと r1（b55ab7ff）の設定（2 エポック）。ほかの SAMPLE_TAG は r1 のまま
Q23R_RUN = "r2"
RUN_NAME = {"q23r-m2b": Q23R_RUN}.get(SAMPLE_TAG, RUN_NAME)
# 複数の dpo_sample の保存先（WORK_DIR/dpo/<名前>）の組を合わせて学習する。ここに無い SAMPLE_TAG は、その名前の保存先 1 つ。
# m2cd-m2b（2026-11-16 合意）: m2c-m2b（89 組）だけでは決めた 150 に届かなかったので、同じ元のモデル 192c538b に答えさせた
# m2cx-m2b（sft_data が「同じ種類の別の値が資料に無い」ために外していた m2c の問い、31 組）と
# m2d-m2b（名前を答える 2 段の問い「『X』の監督の妻は誰ですか？」）を合わせる
# m2br-dpo3r2（2026-11-16 合意）: run028 のモデル（192c538b）を作った m2b の組（m2b-dpo3r2、186 組。答えの資料が 2 位のものが 85%）に、
# 逆向きの組（m2r-dpo3r2。同じ記事の人物にその人自身の値を問う 1 段の問いで、1 位の値が良い答え・2 位以下の別の値が悪い答え。
# sft_data が答えさせずに作る）を合わせ、m2b と同じ元のモデル 866bf9eb から同じ設定で学習する = run028 との違いは逆向きの組だけ
# q2wr-m2b（2026-11-19 合意）: q2w-m2b-r2（a84fee11）は 2 段の問いが伸びた（JEMHopQA の 2 段 24 → 27 / 53）が、1 段の 622 問で
# score_contains −0.031 ± 0.008（正解 327 → 306）= 線に当たった。根拠に 1 位の資料を選ぶ割合が 0.93 → 0.83 に下がり、正解が 1 位にある 492 問で正解が 343 → 320。
# 219 組のうち 147 組が「答えの資料が 2 位」の組で、1 位が正しい例を見せていなかった。そこで、逆向きの組（m2r-dpo3r2 = 1 段の問いで 1 位の値が良い答え・
# 2 位以下の別の人の同じ種類の値が悪い答え。446 組のうち q2w の組と同じ数まで）を足し、同じ元のモデル 192c538b から r2 と同じ設定で学習する = r2 との違いは足した組だけ。
# m2r の組は正解から作ったもの（モデルに答えさせていない）なので、組を作ったモデルの確かめは通さない（BASE_FREE_TAGS）。資料の並びは run026 の検索のもの
# r4-jn4（2026-11-29、ユーザーの決定 = リランカーを学習し直した r4 の並びで、回答モデルを学習し直す）: 元 = 参照 = jn4（6541dd6c。run056 の回答モデル）。
#   新しい組 r4s-jn4 = dpo_sample r4s（q2wp-m2b と同じ書き手の 2 段の問い = sft_data の q2wp を、r4 + 選ぶ役 67531783 + PAIR の検索（ほかは run056 と同じ）に
#   かけ直し、jn4 自身に答えさせて間違えた所から作った組。作り方は q2wp-m2b とまったく同じ）。ほかの組・数の決め方・設定は jn4-q2wprd と同じ。
#   混ぜ方は R4_MIX の 1 か所で決める:
#   "replace"（既定）= jn4 の作りの 2 段の組 q2wp-m2b を r4s-jn4 に替える。同じ種類の組（同じ問い）を新しい並びと jn4 自身の間違いで作り直したものなので、
#     q2wp-m2b が持っていた役（m2r・dt1-m2b の数の基準 = CAP_TAG・THIN_TAGS、線 = LINE_TAGS）もそのまま r4s-jn4 に移す。
#     q2wp-m2b は古い並び（run048）で m2b に答えさせた組で、jn4 はこの組ですでに 2 回学習している（q2wprd・jn4）
#   "add" = jn4 の作り（jn2-g1・q2wp-m2b・m2r-dpo3r2・dt1-m2b と、その数の決め方）はそのままに r4s-jn4 を足す
#     （r4s-jn4 は m2r の数の基準に数えない = CAP_NOT_COUNTED。dt1-m2b は q2wp-m2b の数まで）
R4_MIX = "replace"
if R4_MIX not in ("replace", "add"):
    raise RuntimeError(f"R4_MIX は replace か add: {R4_MIX!r}")
_R4_ADD = R4_MIX == "add"
SAMPLE_SETS = {
    "m2cd-m2b": ["m2c-m2b", "m2cx-m2b", "m2d-m2b"],
    "m2br-dpo3r2": ["m2b-dpo3r2", "m2r-dpo3r2"],
    "q2wr-m2b": ["q2w-m2b", "m2r-dpo3r2"],
    "c2r-q2wr": ["c2-q2wr", "m2r-dpo3r2", "q2w-m2b"],
    "q3xr-q2wr": ["q3x-q2wr", "m2r-dpo3r2"],
    "q23r-m2b": ["q2w-m2b", "q3x-m2b", "m2r-dpo3r2"],
    "q23rd-m2b": ["q2w-m2b", "q3x-m2b", "m2r-dpo3r2"],
    # 次の学習の候補（2026-11-21。どれを回すかは確かめと本番の点で決める。下の説明）
    "q23rh-m2b": ["q2w-m2b", "q3x-m2b", "m2r-dpo3r2", "q3h-m2b"],
    "q23rdh-m2b": ["q2w-m2b", "q3x-m2b", "m2r-dpo3r2", "q3h-m2b"],
    "q234r-m2b": ["q2w-m2b", "q3x-m2b", "q4x-m2b", "m2r-dpo3r2"],
    "q234rh-m2b": ["q2w-m2b", "q3x-m2b", "q4x-m2b", "m2r-dpo3r2", "q3h-m2b"],
    "q2rh-m2b": ["q2w-m2b", "m2r-dpo3r2", "q3h-m2b"],  # q2wr-m2b の項 + q3h-m2b
    # 2026-11-21 夕方の候補（q3x-m2b を抜いた作りに q4x-m2b を足す。下の説明）
    "q24r-m2b": ["q2w-m2b", "q4x-m2b", "m2r-dpo3r2"],  # q2wr-m2b の項 + q4x-m2b
    "q24rh-m2b": ["q2w-m2b", "q4x-m2b", "m2r-dpo3r2", "q3h-m2b"],  # q2rh-m2b の項 + q4x-m2b
    # 2026-11-22（根拠の学習 v2）: q24r-m2b と同じ保存先 + 根拠の組の v2（下の CITE_RULE・CITE_MIRROR の説明）
    "q24rc-m2b": ["q2w-m2b", "q4x-m2b", "m2r-dpo3r2"],
    # 2026-11-22 12:40（q2wr-m2b の 2 段の組を run048 の並びで取り直したもの。下の q2wpr-m2b の説明）
    "q2wpr-m2b": ["q2wp-m2b", "m2r-dpo3r2"],
    # 2026-11-22 14:23（q2wpr-m2b + 年月日の組。下の q2wprd-m2b の説明）
    "q2wprd-m2b": ["q2wp-m2b", "m2r-dpo3r2", "dt1-m2b"],
    # 2026-11-23 07:20（C の並びで学習し直す。下の q2wcrhd-m2b の説明）
    "q2wcrhd-m2b": ["q2wc-m2b", "q3hc-m2b", "dt1-m2b", "m2r-dpo3r2"],
    # 2026-11-24 09:14（q2wprd-m2b + 答えの切り出しの組。下の q2wprds-m2b の説明）
    "q2wprds-m2b": ["q2wp-m2b", "m2r-dpo3r2", "dt1-m2b", "sp2-m2b"],
    # 2026-11-27（回答モデルの作り直し rb の 1 回目。下の g1-v1 の説明）
    "g1-v1": ["d1-v1"],
    # 2026-11-27（rb の 2 回目。元 = 1 回目のモデル g1。下の t1-g1 の説明）
    "t1-g1": ["q2wp-g1", "m2b-g1", "dt1-g1", "m2r-dpo3r2", "jn2-g1"],
    # 2026-11-28（はい・いいえの組に q2wprd を作った 3 つの組を混ぜて、q2wprd に 1 段足す。下の jn3-q2wprd の説明）
    "jn3-q2wprd": ["jn1-q2wprd", "q2wp-m2b", "m2r-dpo3r2", "dt1-m2b"],
    # 2026-11-28（jn3-q2wprd のはい・いいえの組だけを jn2-g1 に替える。下の jn4-q2wprd の説明）
    "jn4-q2wprd": ["jn2-g1", "q2wp-m2b", "m2r-dpo3r2", "dt1-m2b"],
    # 2026-11-29（jn4 に、r4 の並びで jn4 自身に答えさせた 2 段の組 r4s-jn4 で 1 段足す。上の R4_MIX の説明）
    "r4-jn4": ["jn2-g1", "r4s-jn4", *(["q2wp-m2b"] if _R4_ADD else []), "m2r-dpo3r2", "dt1-m2b"],
}
# jn4-q2wprd（2026-11-28 16:2x、ユーザーの決定 = ダイアログ）: jn3-q2wprd-r1（441d86b3）は線 (T1) と合成の問いの線を通ったが、人の問いの線を 1 問
#   外した。そこで jn3 と同じ作りで、変えるのは 1 つだけ = はい・いいえの組を jn1-q2wprd から jn2-g1 に替える（yn_pairs が 11-27 に t1 用に作った 600 組 =
#   機械的なはい・いいえの組 + JEMHopQA の手元評価の問いを 2 つに分けた学習に回す半分の はい・いいえの組。dpo/jn2-g1・sft/jn2、manifest は
#   constructed = True・base_model None = どのモデルにもよらない組。名前の g1 は t1 用に作ったときの名前で、組の中身は元のモデルによらない）。
#   jn2-g1 は間引かない（600 組とも使う。THIN_KEEP は t1-g1 だけ）。ほかは jn3 と同じ: 元 = 参照 q2wprd（c6a33dba）、m2r は q2wp-m2b の数まで
#   （CAP_TAG。dt1-m2b・jn2-g1 は数えない）、dt1-m2b は q2wp-m2b の数まで（THIN_TAGS）、q2wp-m2b・dt1-m2b は OTHER_BASE_TAGS で m2b と照らす、
#   jn2-g1・m2r-dpo3r2 は BASE_FREE_TAGS。設定の値も同じ。見込み 600 + 207 × 3 = 1,221 → 学習 1,161 → 1 エポック 72 更新 → 2 エポック 144 更新。
#   表示: ABS_TAGS = jn2-g1（線 (T1) = 学習後に 0.65 以上。学習の前後、正解 はい / いいえ 別）/ LINE_TAGS = q2wp-m2b・dt1-m2b・jn2-g1
# jn3-q2wprd（2026-11-28、ユーザーの決定 = ダイアログ「混ぜた形で 1 本だけ作る」）: jn1-q2wprd-r1（q2wprd + はい・いいえの組 600 だけ）は
#   線 (T1) を通ったが、合成の問い（batch124）で 2 段の根拠が崩れた（chunk_exact −0.119 ± 0.021。正解のチャンクが 2 位の 2 段で根拠○ 66 → 31、
#   根拠に 1 位を選ぶ割合 0.79 → 0.88）。はい・いいえの組だけを見せたので「根拠は上位」に寄った、と読む。そこで同じ元 = 参照 q2wprd（c6a33dba）に、
#   はい・いいえの組 jn1-q2wprd（600 組。間引かない）と、q2wprd を作った 3 つの組（q2wp-m2b・m2r-dpo3r2・dt1-m2b）を混ぜて 1 段足す。
#   後ろの 3 つの数の決め方は q2wprd-m2b と同じ: m2r は q2wp-m2b の数まで（CAP_TAG。dt1-m2b・jn1-q2wprd は数えない）、dt1-m2b は q2wp-m2b の数まで
#   （THIN_TAGS）。見込み 600 + 207 × 3 = 1,221 → 学習 1,161 → 1 エポック 72 更新 → 2 エポック 144 更新（エポックの決め方は同じ = 138 にいちばん近い）。
#   組を作ったモデルの確かめ: jn1-q2wprd・m2r-dpo3r2 は正解から作った組（BASE_FREE_TAGS）、q2wp-m2b・dt1-m2b は m2b（192c538b）に答えさせた組 =
#   ここの元 q2wprd と違うと分かっていて使う（OTHER_BASE_TAGS で m2b と照らす。c2r-q2wr の前例と同じ）。
#   設定（β・RPO・LoRA・学習率・warmup・実効バッチ・長さ・検証 60・間隔 23・根拠の差し替え・DATE_TAGS）は q2wprd-m2b と同じ（変えるのは混ぜ方だけ）。
#   表示: ABS_TAGS = jn1-q2wprd（線 (T1) = 学習後に 0.65 以上。学習の前後、正解 はい / いいえ 別）/ LINE_TAGS = q2wp-m2b・dt1-m2b・jn1-q2wprd
#   （保存先ごとの margin 0.5。出すだけで止めない）
# t1-g1（2026-11-27、rb の 2 回目 = 的を絞る）: 1 回目のモデル g1（g1-v1-r1）を元 = 参照にして、g1 に答えさせた組（dpo_sample で sft の q2wp・m2b・dt1 を
#   元 g1 で 3 本 = q2wp-g1・m2b-g1・dt1-g1）+ 正解から作った 1 段の組 m2r-dpo3r2 + はい・いいえの判断の組 jn2-g1（yn_pairs の jn2 = 機械的な比較の問い
#   + JEMHopQA の手元評価の問いを 2 つに分けた train 半分の はい・いいえの問い）で学習する。g1 のリビジョンは下の G1_REVISION の 1 か所に書く
#   （未設定のまま回すと [dpo1.1] で止まる）。
#   数の決まり: どの組も q2wp-g1 の組の数まで（元の記事の確かめの後の数）。dt1-g1・m2b-g1 は THIN_TAGS（種類の割合を保って間引く）、
#   m2r-dpo3r2 は CAP_TAG（q2wp-g1 と同じ数まで = ほかは数えない）、jn2-g1 は THIN_KEEP（種類 jemhopqa の組を先に全部残し、残りを種類の割合と
#   はい・いいえの半々を保って減らす）。設定（β・RPO・LoRA・学習率・warmup・実効バッチ・長さ・検証 60・間隔 23・根拠の差し替え）は q2wprd-m2b と同じ。
#   エポックは組の数から 138 更新にいちばん近いもの。
#   線（結果を見る前に決めた。画面に出すだけで止めない）: (G3) 学習後の検証のうち q2wp-g1 の組の margin が 0.5 以上（LINE_TAGS）/
#   (G4) jn2-g1 の検証の組で、良い答えの方が悪い答えより対数確率が高い割合が 0.65 以上（ABS_TAGS。学習の前後、正解 はい・いいえ別）
# g1-v1（2026-11-27、ユーザーの決定「継ぎ足しをやめて作り直す」の 1 回目 = 広く）: 1 段目の SFT v1（qwen3.5-0.8b-rag-sft@257b8c83）を元 = 参照にして、
#   いま Drive にある組 dpo/d1-v1（2026-11-08 に v1 に d1 の問い = AutoWikiQA・JSQuAD・JEMHopQA を答えさせた組。d1-v1-r1 = cac084a8 を作った組）から、
#   source が jemhopqa の組を全部除いて（DROP_SOURCES）学習する。札の名前が保存先と違うので SAMPLE_SETS に書く（mk_dpt_tag.py で既定だけ替えた写しを作れる）。
#   元のモデルは SFT のリポジトリ（MODEL_ID を札ごとに上書き。push 先は HF_REPO_NAME = rag-dpo のまま = d1-v1-r1 と同じ）。
#   組を作ったモデルの確かめは外さない（d1-v1 の manifest の base_model = rag-sft@257b8c83 と、ここの元が合うことを確かめて通す）。
#   設定（β・RPO・LoRA・学習率・warmup・実効バッチ・長さ・検証 60）は q2wprd-m2b と同じ。エポックは組の数から 138 更新にいちばん近いもの
#   （見込み: 絞り込み後 902 − jemhopqa 203 = 699 → 学習 639 → 1 エポック 39 更新 × 4 = 156 更新。数は実行で決まる）。
#   d1-v1 の組は古い形（chosen_from・chosen_chunk が無い）= 根拠の差し替え（FIX_CHOSEN_CHUNK）は効かない（OLD_PAIR_TAGS で 1 行出す）。
#   線 (G1)（結果を見る前に決めた。画面に出すだけで止めない）: 学習後の検証（全部）の acc が 0.70 以上（ACC_MIN）
# jn1-q2wprd（2026-11-27、ユーザーの決定「判断の学習だけ続ける。書き方は日本語のまま」）: SAMPLE_SETS に無い = 保存先 dpo/jn1-q2wprd の 1 つだけ。
#   いまの回答モデル q2wprd（run050・run051 の回答モデル、c6a33dba）は、はい・いいえで答える問いに「はい」とばかり答える（dpo_sample c2 で「いいえ」0 回）。
#   そこで yn_pairs ノートが作る判断の組 jn1-q2wprd だけで、**元のモデル q2wprd（c6a33dba）の上に 1 段足す**（これまでの段の足し方と同じ形。
#   前の段の組 q2wp-m2b・m2r-dpo3r2・dt1-m2b は混ぜない = 同じ組を重ねて押さない）。
#   jn1-q2wprd = 学習側の合成の比較の問い（sft_data の c2 = syn_cmp の m3 の train を run040 + PAIR の並びで検索）で正解が はい・いいえ のものを、
#     種類ごとに はい・いいえ 半々（最大 600）。良い答え = 正解（はい / いいえ）+ 根拠、悪い答え = 逆の答え + 同じ根拠（書き方は同じ、判断だけ違う）。
#     モデルに答えさせずに作った組（manifest の constructed = True）= 組を作ったモデルの確かめを通さない（BASE_FREE_TAGS）。
#   設定（β・RPO・LoRA・学習率・warmup・実効バッチ・長さ・検証 60・間隔 23・根拠の差し替え）は q2wprd-m2b と同じ。エポックは組の数から 138 更新に
#   いちばん近いもの（600 組なら 学習 540 → 1 エポック 33 更新 × 4 = 132 更新の見込み）。
#   学習の前後の表示に足す（ABS_TAGS）: 検証の組のうち「良い答えの方が悪い答えより対数確率が高い」割合（参照との差でなく、そのモデルでの絶対の比べ方）を、
#   全部・正解ごと（はい / いいえ）に出す。margin は β が掛かった参照との差なので、実際の出力が替わるかはこちらで見る。
#   線（結果を見る前に決めた。画面に出すだけで止めない）: 学習後にこの割合が ABS_MIN_RATE（0.65）以上。margin の線（LINE_TAGS、0.5）もこれまでどおり出す
# q2wprds-m2b（2026-11-24、ユーザーの了承）: いまの回答モデル q2wprd（run050・run051、c6a33dba）を作った q2wprd-m2b の組に、答えの切り出しの組 sp2-m2b を足す。
#   sp2-m2b = sp_pairs ノートが作る組（モデルに答えさせない）。学習側の合成の問い（sft_data の q2wp = 2 段・q3h = 1 段）で、良い答え = 正解の字 + 答えの資料、
#   悪い答え = 同じ資料で、答えの字だけ少し短い（区切りの手前・短い呼び名）もの。
#   （2026-11-24 09:48: 初めの sp1-m2b は少し長い形も悪い答えにしていたが、例で誤りと言い切れないもの・不自然な形が多かったので、短い形だけの sp2-m2b に替えた。学習の前）
#   ねらい = 数え上げ an_bundle [3] の「答えは近いのに文字列が合わない」外し方（どの物差しでも問いの 8〜12%）。元のモデル m2b（192c538b）。
#   決め方は q2wprd-m2b と同じ（設定・検証 60・間隔 23・エポックは組の数から 138 更新にいちばん近いもの）。違いは次の 3 つ:
#   (1) sp2-m2b の組も dt1-m2b と同じく q2wp-m2b の組の数まで（多ければ決まった乱数で間引く。種類 × 記事名か × 段のまとまりの割合は保つ。THIN_TAGS）
#   (2) m2r の組は q2wp-m2b と同じ数まで（dt1-m2b・sp2-m2b は数えない = CAP_NOT_COUNTED）。sp2-m2b は正解から作った組なので、組を作ったモデルの確かめを通さない
#   (3) 学習後の線: 検証の margin が q2wp-m2b・dt1-m2b・sp2-m2b の組のどれも M2E_MIN_MARGIN（0.5）以上（別々に出す。LINE_TAGS）
# q2wcrhd-m2b（2026-11-23、ユーザーの決定 = NEXT_SESSION の「案 3」）: C の並び（選んだ 2 つ目の記事の、点が 2 番目に高いチャンクも 3 位に置く =
#   BRIDGE_SECOND。検索は run050 の検索 + BRIDGE_SECOND = sft_data の _RUN050C）で回答モデルを学習し直す。C は人の 2 段で −6（前の 3 位を
#   4 位に押し下げ、回答モデルが 4 位より下を読まない）だったので、2 段の組に加えて 1 段の組も C の並びで取り直し、4 位に答えがある例を入れる。
#   組 = q2wc-m2b（q2w の train を C の並びで m2b に答えさせた 2 段の組）+ q3hc-m2b（書き手の 1 段の問い q3h を C の並びで m2b に答えさせた組）+
#   年月日の組 dt1-m2b（前の並び run048 のまま）+ m2r-dpo3r2（前のまま）。元のモデル m2b（192c538b）。決め方は q2wprd-m2b と同じ規則:
#   (1) dt1-m2b と q3hc-m2b の組は、それぞれ 2 段の組 q2wc-m2b の数まで（多ければ決まった乱数で間引く。m2 の kind（と date_style）の割合は保つ。下の THIN_TAGS）
#   (2) m2r の組は q2wc-m2b の組と同じ数まで（dt1-m2b・q3hc-m2b は数えない = CAP_NOT_COUNTED。q2rh-m2b の q3h-m2b と同じ扱い）
#   (3) エポックは組の数から、更新の数が 138 にいちばん近くなるエポック（6 を超えたら学習の前に相談する、と画面に出す = EPOCHS_ASK_ABOVE）
#   (4) 学習後の線: 検証の margin が q2wc-m2b・q3hc-m2b・dt1-m2b の組のどれも M2E_MIN_MARGIN（0.5）以上（別々に出す。LINE_TAGS）。
#   設定（β・RPO・LoRA・学習率・実効バッチ・長さ・検証 60・間隔 23・根拠の差し替え）は q2wprd-m2b と同じ。学習の札は q2wcrhd-m2b-r1
# q2wprd-m2b（2026-11-22、ユーザーの決定）: q2wpr-m2b（元 m2b・2 段の組 q2wp-m2b・1 段の組 m2r-dpo3r2 を q2wp-m2b と同じ数まで）に、
#   年月日の組 dt1-m2b を足す。dt1-m2b = syn_date が作った年月日の問い（syn/d1 の train）を sft_data dt1 が run048 の並びで検索にかけ、
#   dpo_sample で m2b（192c538b）に答えさせた組（正誤は judge_date = 元号の括弧つき・別の日付は誤り、年だけ・年月だけは使わない）。
#   教えたいのは「本文の年月日の元号の括弧を外して答える」こと。設定（β・RPO・LoRA・学習率・実効バッチ・長さ・検証 60・間隔 23・根拠の差し替え）は
#   q2wpr-m2b-r1 と同じ。違いは次の 4 つ:
#   (1) dt1-m2b の組は q2wp-m2b の組の数まで（多ければ決まった乱数で間引く。種類 × 書き方の割合は保つ。下の THIN_TAGS）
#   (2) m2r の組は q2wpr-m2b と同じく q2wp-m2b の組と同じ数まで（dt1-m2b は数えない = CAP_NOT_COUNTED）
#   (3) エポックは 6 に固定しない。組の数から、更新の数が 138 にいちばん近くなるエポックにする（下の EPOCHS。[dpo2.1] で決めて出す）
#   (4) 学習後の線: 検証の margin が q2wp-m2b の組・dt1-m2b の組のどちらも M2E_MIN_MARGIN（0.5）以上（別々に出す。下の LINE_TAGS）。
#   dt1-m2b の組の「元の記事が資料にあるか」の確かめは、正解の字（括弧なし）が資料にそのまま無いので、sft_data dt1 と同じ探す字で見る（DATE_TAGS）
# q2wpr-m2b（2026-11-22 12:40 ごろ、ユーザーの決定「同じ作り方を、並びだけ run048 に替えてやり直す」）: いまの最高 run048（410 / 602）は、
#   検索の 2 つ目の記事を選ぶ役を b34-t1（qwen3.5-0.8b-rag-bridge@1813098a）に替えたもの。回答モデルは q2wr（1a96d2e0）のまま =
#   q2wr の 2 段の組 q2w-m2b は、前の並び（run040 = 選ぶ役 b3-t1）の 10 件で m2b に答えさせた組。そこで q2wr-m2b と同じ作りを、
#   2 段の組だけ run048 の並びで取り直してやり直す: 2 段の組 = q2wp-m2b（sft_data q2wp = q2w と同じ問い・同じ残す条件で検索だけ run048、
#   それを dpo_sample で m2b（192c538b）に答えさせて間違えた所から作った組。作り方は q2w-m2b とまったく同じ）+ 1 段の組 m2r-dpo3r2 を
#   q2wp-m2b の組と同じ数まで（CAP_TAG）。元のモデル m2b・設定（β・RPO・LoRA・学習率・実効バッチ・長さ・6 エポック・検証 60・間隔 23）・
#   根拠の差し替え（FIX_CHOSEN_CHUNK）・確かめの扱いは q2wr-m2b-r1 とまったく同じ。根拠の組（CITE_TAGS・CITE_RULE・CITE_MIRROR）は使わない。
#   線を見る組は q2wp-m2b（LINE_TAG。q2wr-m2b の q2w-m2b に当たる組）。_NEXT_TAGS には入れない（エポック・線の組の決め方が違うため）
# 次の学習の候補（2026-11-21、設定を替えるだけで回せるように用意。どれも元 m2b・q23r-m2b と同じ作りで、組を足しただけ）:
# q23rh-m2b = q23r-m2b + q3h-m2b（書き手の 1 段の問い q3h を、いまの検索の並び（run040）で m2b に答えさせ、間違いから作った組。
#   1 位が正しい 1 段の組 m2r-dpo3r2 は残す = 足す形）/ q23rdh-m2b = q23rd-m2b（D あり。D の材料は q23rd-m2b と同じ）+ q3h-m2b /
# q234r-m2b = q23r-m2b + q4x-m2b（答えの種類を足した 2 段の問い q4x を m2b に答えさせた組）/ q234rh-m2b = q234r-m2b + q3h-m2b。
# 線は q23r-m2b と同じ q3x-m2b の組で見る（候補どうしで比べられるように）。q3h-m2b・q4x-m2b の組の margin は「保存先ごとの検証」に出る
# q2rh-m2b（2026-11-21 12:2x、ユーザーの決定「A（q23r-m2b-r1 = run045）の点を待って学習する。上がらなければ、今回足した 2 段の組 q3x-m2b を
#   抜いた作り + q3h」）= q2wr-m2b（run043 の回答モデル q2wr 1a96d2e0 を作った組。q2w-m2b + m2r-dpo3r2 を q2w-m2b と同じ数まで）+ q3h-m2b。
#   元は m2b（q2wr と同じ）。q2wr からの違いは q3h-m2b の組を足したことだけにするため、m2r の上限は q2w-m2b の組の数で数える（q3h-m2b は数えない =
#   下の CAP_NOT_COUNTED）。線は q2wr-m2b と同じ q2w-m2b の組で見る（下の LINE_TAG）。q3h-m2b の margin は「保存先ごとの検証」に出る
# q24r-m2b・q24rh-m2b（2026-11-21 夕方、ユーザーの了承で用意。どちらを回すか・エポックは、run046 の点と q4x-m2b の組の数で決める）:
#   q4x-m2b（答えの種類を足した 2 段の問い q4x を m2b に答えさせた組）を足せる作りは q234r-m2b・q234rh-m2b だけで、どちらも本番で伸びなかった
#   2 段の組 q3x-m2b 入りなので、q3x-m2b を抜いた作りを足した。q24r-m2b = q2wr-m2b（run043 の回答モデル q2wr 1a96d2e0 を作った組）+ q4x-m2b /
#   q24rh-m2b = q2rh-m2b（run046 の回答モデル q2rh 289f045a を作った組）+ q4x-m2b。元はどちらも m2b（192c538b。q2wr-m2b・q23r-m2b と同じ）。
#   1 段の組 m2r-dpo3r2 は、2 段の組の合計（q2w-m2b + q4x-m2b）と同じ数まで・446 が上限（q23r-m2b と同じ決め方。下の CAP_TAG）。
#   q24rh-m2b では q3h-m2b を「ほかの組の数」に数えない（q2rh-m2b と同じ考え。下の CAP_NOT_COUNTED）。D（CITE_TAGS）は付けない。
#   線は q2wr-m2b・q2rh-m2b と比べられるよう q2w-m2b の組で見る（下の LINE_TAG）。q4x-m2b・q3h-m2b の margin は「保存先ごとの検証」に出る
#   → 決めた（2026-11-21 21:54 ごろ、ユーザーの決定。ダイアログ）: 次の学習は q24r-m2b を 2 エポック（下の EPOCHS の決め方どおり）。
#   経緯: run046（q2rh = q2rh-m2b-r1 289f045a）が本番 408 / 602 で最高（run043）から −1 だったので採らなかった。土台は run043 の回答モデル
#   q2wr のまま → q2wr の組に q4x-m2b を足すだけの q24r-m2b を回す（q24rh-m2b は回さない。値は同じ決め方で直して残す）。
#   学習後の線と本番に出す線は、下の「元の回答モデル」の説明の q24r のところ
_NEXT_TAGS = {
    "q23rh-m2b",
    "q23rdh-m2b",
    "q234r-m2b",
    "q234rh-m2b",
    "q2rh-m2b",
    "q24r-m2b",
    "q24rh-m2b",
    "q24rc-m2b",
}
# c2r-q2wr（2026-11-20 合意。N1 = 比較の問い）: いまの最高の回答モデル q2wr（1a96d2e0）は、2 人の記事のチャンクを 1〜2 位に置いても比較の問いを
# 半分しか当てない（dpo_sample c2-q2wr: 1,395 問で温度 0 の正解率 0.473。はい・いいえは 0.324 で「いいえ」と 1 回も言わない）。
# その間違いから作った組（c2-q2wr、1,029 組）を、問いの種類ごとに良い答えの向きをそろえて使う（BALANCE_TAGS。836 組になるはず）。
# 一緒に、比較でない問いの読み方を守る組を入れる: 1 段 = m2r-dpo3r2（1 位の資料が正しい 1 段の問い。正解から作った組）、
# 2 段 = q2w-m2b（書き手の 2 段の問い。前の回答モデル m2b の間違いから作った組 = q2wr の学習に使った組）。
# 2 段の組だけで学習した q2w-m2b-r2 は 1 段が −0.031 落ち、1 段の組を足した q2wr-m2b-r1 で −0.018 に戻った（本番 +41）ため。
# 元のモデルは q2wr。q2w-m2b の組は q2wr に答えさせたものではないので、組を作ったモデルの確かめは OTHER_BASE_TAGS で別に通す
# q3xr-q2wr（2026-11-20 合意。A の 2 周目）: q2wr-m2b-r1（run043 の回答モデル q2wr を作った回）と同じ形で、2 段の組だけが新しい。
# 2 段の組 = 書き手の 2 段の問いを 3 倍に増やして規則 9〜13 でふるった q3x（sft_data の q3x、使える 1,503 問）を、いまの検索の並び（run040）で
# いまの回答モデル q2wr に答えさせた組（dpo_sample q3x-q2wr。作り方は q2w-m2b と同じ）。1 段の組 m2r-dpo3r2 は q3x-q2wr の組と同じ数まで（CAP_TAG）。
# 元のモデルも q2wr = 2 段の組を作ったモデルと同じ（OTHER_BASE_TAGS は要らない）
# q23r-m2b（2026-11-20 22:2x、ユーザーの決定「前のモデルから学習し直す」）: q3x-q2wr は組 196 で線 300 に届かなかった（q2wr はこの種類の問いを
# ほとんど解ける。残った間違いには崩れた問いも混じる）。q2wr の上に重ねるのをやめ、q2wr の元の m2b（192c538b）から学習し直す。
# = +41 を出した q2wr-m2b-r1 を、2 段の組を増やしてやり直す形。2 段の組 = q2w-m2b（219、前回と同じ）+ q3x-m2b（同じ q3x の 1,503 問を m2b に
# 答えさせた組）。1 段の組 m2r-dpo3r2 は 2 段の組の合計と同じ数まで（446 が上限）。どちらの 2 段の組も m2b に答えさせた組 = 元のモデルと同じなので、
# ふつうの確かめ（組を作ったモデル = 元のモデル）を通る
# q23rd-m2b（2026-11-20 22:25、ユーザーの決定。D = 根拠の資料の選び方を教える組）: q23r-m2b と同じ 3 つの保存先・同じ元 m2b に、
# q2w-m2b・q3x-m2b の保存（全部の問いの温度 0 と 8 通りの答え）から機械的に作る「答えは同じで、資料の番号だけ違う組」を足す（CITE_TAGS）。
# 本番は資料の番号の一致が半分の点で、手元では「答えは正しいのに資料が違う」が 2 段の dev 278 問で 61・1 段の s2 622 問で 60 あった。
# 規則（下の cite_rows）: 答えの資料 = contexts[gold_rank]。悪い答え = モデルの答えのうち、答えの文字列が正解と（norm で）一致し、
# 根拠の chunk_id が 10 件の資料のどれかで答えの資料でない最初のもの（温度 0、次に 8 通りを保存の順に）。
# 規則 3（2026-11-21 に文の単位へ変えた。1 回目は「悪い側の資料に正解の文字列があれば使わない」で 195 → 60 = 線 100 に届かず止めた）:
# 悪い側の資料を文に分け（記事名を 1 文、本文は「。」と改行で区切る）、正解の文字列と Y の名前（括弧書きを除く）が同じ文にあれば使わない
# （どちらも正しい根拠）。悪い側が Y の記事の別のチャンクで正解の文字列があるものも使わない。正解の文字列が Y の名前と別の文にしか無いものは
# 偶然の一致とみなして使う。Y の記事名（META の src_title）が引けない問いは使わない。良い答え = 悪い答えと同じ答えの文字列 + 答えの資料（違いは chunk_id だけ）。
# 2026-11-21 から、q3x-q2wr（同じ q3x の問いを q2wr に答えさせた保存）も D だけの材料にする（CITE_ONLY_TAGS。同じ問いは m2b の方を残す）
SAMPLE_TAGS = SAMPLE_SETS.get(SAMPLE_TAG, [SAMPLE_TAG])
# 組の作り方が保存先によって違ってよい集まり（m2b = モデルに答えさせた組 / m2r = 正解から作った組）
MIXED_HOW = {
    "m2br-dpo3r2",
    "q2wr-m2b",
    "q2wpr-m2b",
    "q2wprd-m2b",
    "q2wcrhd-m2b",
    "q2wprds-m2b",
    "t1-g1",  # g1 に答えさせた組 + 正解から作った組（m2r・jn2）
    "jn3-q2wprd",  # 正解から作った組（jn1・m2r）+ m2b に答えさせた組（q2wp・dt1）
    "jn4-q2wprd",  # 正解から作った組（jn2・m2r）+ m2b に答えさせた組（q2wp・dt1）
    "r4-jn4",  # 正解から作った組（jn2・m2r）+ jn4 の組（r4s）+ m2b の組（dt1 ほか）
    "c2r-q2wr",
    "q3xr-q2wr",
    "q23r-m2b",
    "q23rd-m2b",
} | _NEXT_TAGS
# この保存先の組は、ほかの保存先の組の合計と同じ数まで使う（SEED の乱数で選ぶ）。逆向きの組が m2b の組より多くならないようにする
CAP_TAG = {
    "m2br-dpo3r2": "m2r-dpo3r2",
    "q2wr-m2b": "m2r-dpo3r2",
    "q2wpr-m2b": "m2r-dpo3r2",  # q2wr-m2b と同じ（m2r は q2wp-m2b の組と同じ数まで）
    "q2wprd-m2b": "m2r-dpo3r2",  # q2wpr-m2b と同じ数（dt1-m2b は数えない = 下の CAP_NOT_COUNTED）
    "q2wcrhd-m2b": "m2r-dpo3r2",  # q2wc-m2b と同じ数（dt1-m2b・q3hc-m2b は数えない）
    "q2wprds-m2b": "m2r-dpo3r2",  # q2wprd-m2b と同じ数（dt1-m2b・sp2-m2b は数えない）
    "t1-g1": "m2r-dpo3r2",  # q2wp-g1 の組と同じ数まで（m2b-g1・dt1-g1・jn2-g1 は数えない）
    "jn3-q2wprd": "m2r-dpo3r2",  # q2wprd-m2b と同じ = q2wp-m2b の組と同じ数まで（dt1-m2b・jn1-q2wprd は数えない）
    "jn4-q2wprd": "m2r-dpo3r2",  # jn3-q2wprd と同じ（dt1-m2b・jn2-g1 は数えない）
    "r4-jn4": "m2r-dpo3r2",  # jn4-q2wprd と同じ（replace: r4s-jn4 の数まで / add: q2wp-m2b の数まで）
    "q3xr-q2wr": "m2r-dpo3r2",
    "q23r-m2b": "m2r-dpo3r2",
    "q23rd-m2b": "m2r-dpo3r2",
    # 次の学習の候補: ほかの組の合計が 446 より多いので、m2r は 446 組とも使う（足す形）
    **dict.fromkeys(_NEXT_TAGS, "m2r-dpo3r2"),
    # q24r-m2b・q24rh-m2b（上の行と同じ値。説明のために書く）: m2r は 2 段の組の合計（q2w-m2b + q4x-m2b）と同じ数まで・446 が上限
    # （q23r-m2b と同じ決め方。q4x-m2b の組が 227 より少なければ、m2r は 446 より少なくなる）。
    # 実数（2026-11-21 21:51）: q4x-m2b の組 516 → 2 段の組 735 なので、m2r は 446 組とも使う
    "q24r-m2b": "m2r-dpo3r2",
    "q24rh-m2b": "m2r-dpo3r2",
    "q24rc-m2b": "m2r-dpo3r2",  # q24r-m2b と同じ（根拠の組は数えない = 下の CAP_NOT_COUNTED）
}.get(SAMPLE_TAG)
# 上の上限で「ほかの組の数」に数えない保存先（q2rh-m2b: m2r を q2wr-m2b と同じ q2w-m2b の数までにする。
# q24rh-m2b: m2r を q24r-m2b と同じ q2w-m2b + q4x-m2b の数までにする。
# q24rc-m2b: 根拠の組（前向き <保存先>#cite・逆向き <保存先>#cite1）を数えず、m2r を q24r-m2b と同じ数にする）。空なら全部数える（これまでと同じ）
CAP_NOT_COUNTED = {
    "q2wprd-m2b": {"dt1-m2b"},  # m2r を q2wpr-m2b と同じ q2wp-m2b の数までにする
    "q2wcrhd-m2b": {"dt1-m2b", "q3hc-m2b"},  # m2r を 2 段の組 q2wc-m2b の数までにする
    "q2wprds-m2b": {"dt1-m2b", "sp2-m2b"},  # m2r を q2wprd-m2b と同じ q2wp-m2b の数までにする
    "t1-g1": {"m2b-g1", "dt1-g1", "jn2-g1"},  # m2r を q2wp-g1 の数までにする
    "jn3-q2wprd": {"dt1-m2b", "jn1-q2wprd"},  # m2r を q2wprd-m2b と同じ q2wp-m2b の数までにする
    "jn4-q2wprd": {"dt1-m2b", "jn2-g1"},  # jn3-q2wprd と同じ（はい・いいえの組だけ jn2-g1）
    # r4-jn4: jn4-q2wprd と同じ。add のときは r4s-jn4 も数えない（m2r を jn4 と同じ q2wp-m2b の数までにする）
    "r4-jn4": {"dt1-m2b", "jn2-g1"} | ({"r4s-jn4"} if _R4_ADD else set()),
    "q2rh-m2b": {"q3h-m2b"},
    "q24rh-m2b": {"q3h-m2b"},
    "q24rc-m2b": {
        f"{t}#{k}" for t in ("q2w-m2b", "q4x-m2b", "q3x-m2b", "q3x-q2wr") for k in ("cite", "cite1")
    },
}.get(SAMPLE_TAG, set())
# 組を作ったモデルが、ここの元のモデルと違ってよい保存先（モデルに答えさせずに正解から作った組だけ。manifest の constructed で確かめる）
BASE_FREE_TAGS = {
    "q2wr-m2b": {"m2r-dpo3r2"},
    "q2wpr-m2b": {"m2r-dpo3r2"},
    "q2wprd-m2b": {"m2r-dpo3r2"},
    "q2wcrhd-m2b": {"m2r-dpo3r2"},
    "q2wprds-m2b": {
        "m2r-dpo3r2",
        "sp2-m2b",
    },  # sp2-m2b も正解から作った組（manifest の constructed = True）
    "jn1-q2wprd": {"jn1-q2wprd"},  # yn_pairs が正解から作った組（manifest の constructed = True）
    "t1-g1": {"m2r-dpo3r2", "jn2-g1"},  # どちらも正解から作った組（manifest の constructed = True）
    "jn3-q2wprd": {
        "jn1-q2wprd",
        "m2r-dpo3r2",
    },  # どちらも正解から作った組（manifest の constructed = True）
    "jn4-q2wprd": {
        "jn2-g1",
        "m2r-dpo3r2",
    },  # どちらも正解から作った組（manifest の constructed = True。jn2-g1 の base_model は None）
    "r4-jn4": {
        "jn2-g1",
        "m2r-dpo3r2",
    },  # jn4-q2wprd と同じ（r4s-jn4 は元 jn4 に答えさせた組 = ふつうの確かめを通る）
    "c2r-q2wr": {"m2r-dpo3r2"},
    "q3xr-q2wr": {"m2r-dpo3r2"},
    "q23r-m2b": {"m2r-dpo3r2"},
    "q23rd-m2b": {"m2r-dpo3r2"},
    **{t: {"m2r-dpo3r2"} for t in _NEXT_TAGS},
}.get(SAMPLE_TAG, set())
# 組を作ったモデルが、ここの元のモデルと違うと分かっていて使う保存先 → その組を作ったモデル（manifest と合わなければ止まる）。
# 読み方を守るために入れる、前の回の学習の組だけ。c2r-q2wr: q2w-m2b の組は m2b（192c538b）に答えさせたもの
OTHER_BASE_TAGS = {
    "c2r-q2wr": {
        "q2w-m2b": {
            "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
            "revision": "192c538bfde7423e9637b82e34de5399c425395d",
        }
    },
    # jn3-q2wprd（元 q2wprd）: q2wp-m2b・dt1-m2b は q2wprd を作った組 = m2b（192c538b）に答えさせたもの（c2r-q2wr の q2w-m2b と同じ扱い）
    "jn3-q2wprd": {
        t: {
            "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
            "revision": "192c538bfde7423e9637b82e34de5399c425395d",
        }
        for t in ("q2wp-m2b", "dt1-m2b")
    },
    # jn4-q2wprd: jn3-q2wprd と同じ（q2wp-m2b・dt1-m2b = m2b に答えさせた組）
    "jn4-q2wprd": {
        t: {
            "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
            "revision": "192c538bfde7423e9637b82e34de5399c425395d",
        }
        for t in ("q2wp-m2b", "dt1-m2b")
    },
    # r4-jn4: dt1-m2b（add のときは q2wp-m2b も）= m2b に答えさせた組（jn4-q2wprd と同じ扱い）
    "r4-jn4": {
        t: {
            "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
            "revision": "192c538bfde7423e9637b82e34de5399c425395d",
        }
        for t in (("q2wp-m2b", "dt1-m2b") if _R4_ADD else ("dt1-m2b",))
    },
}.get(SAMPLE_TAG, {})
# この保存先の組は、良い答えを全部「正解 + sft_data が付けた根拠の資料」にする（モデルが出した良い答えも差し替える）。
# c2-q2wr: モデルの良い答えに、先頭に空白のある「 いいえ」があった（dpo_sample の例）。表記の揺れや別の資料を根拠にした答えを教えない。
# 良い答えは 1,029 組とも正解と一致している（表記の揺れを除く）ので、答えの中身は変わらない
GOLD_CHOSEN_TAGS = {"c2r-q2wr": {"c2-q2wr"}}.get(SAMPLE_TAG, set())
# この保存先の組は、問いの種類（cmp.kind）ごとに、良い答えの向き（はい・いいえの問いは正解、名前の問いは答えの人が 1 人目か 2 人目か）を
# 少ない方の数にそろえる（多い方を SEED の乱数で減らす）。「この種類の問いなら いいえ」という近道を教えないため
BALANCE_TAGS = {"c2r-q2wr": {"c2-q2wr"}}.get(SAMPLE_TAG, set())
# True: 良い答えがモデルの答えで、根拠に答えの資料（sft_data が付けた資料）以外を選んでいる組は、良い答えを
# 「正解 + 答えの資料」に差し替える（一度も正しく答えない問いと同じ形）。m2c・m2cx ではモデルの良い答え 73 のうち 9（12.3%）が
# 別の記事を根拠にしていた（本番は資料の番号の一致が半分の点。先に決めた「1 割以上なら相談」→ 2026-11-16 合意）
# q2w-m2b: モデルの良い答え 119 のうち 10（8.4%）が別の記事を根拠にしていた。m2e・m2f と同じ作り（差し替える）にそろえる
# c2r-q2wr: q2w-m2b の組は q2wr-m2b のときと同じに差し替える（c2-q2wr の組は GOLD_CHOSEN_TAGS が先に全部差し替える）
# q3xr-q2wr: q3x-q2wr の組も q2wr-m2b の q2w-m2b の組と同じに差し替える（作り方が同じ組）。q23r-m2b も同じ（q2w-m2b・q3x-m2b の両方）
FIX_CHOSEN_CHUNK = (
    SAMPLE_TAG
    in {
        "m2cd-m2b",
        "m2e-m2b",
        "m2f-m2b",
        "q2w-m2b",
        "q2wr-m2b",
        "q2wpr-m2b",
        "q2wprd-m2b",
        "q2wcrhd-m2b",
        "q2wprds-m2b",
        "jn1-q2wprd",  # q2wprd-m2b と同じ値にする（jn1 は正解から作った組 = 差し替えの対象になる組は無い）
        "g1-v1",  # q2wprd-m2b と同じ値にする（d1-v1 の組は古い形で chosen_from が無い = 差し替えは起きない。OLD_PAIR_TAGS）
        "t1-g1",  # q2wprd-m2b と同じ（g1 に答えさせた組の、答えの資料以外を根拠にした良い答えを差し替える）
        "jn3-q2wprd",  # q2wprd-m2b と同じ（q2wp-m2b・dt1-m2b の組を q2wprd のときと同じに差し替える）
        "jn4-q2wprd",  # jn3-q2wprd と同じ
        "r4-jn4",  # jn4-q2wprd と同じ（r4s-jn4 の組も q2wp-m2b と同じに差し替える）
        "c2r-q2wr",
        "q3xr-q2wr",
        "q23r-m2b",
        "q23rd-m2b",
    }
    | _NEXT_TAGS
)
# source がこの集合の組を、読み込みの中で除く（g1-v1: JEMHopQA の組を使わない。2026-11-27）。空 = 除かない（これまでと同じ）
DROP_SOURCES = {"g1-v1": {"jemhopqa"}}.get(SAMPLE_TAG, set())
# 古い形の組（chosen_from・chosen_chunk が無い = 2026-11-08 の dpo_sample の組）の保存先。根拠の差し替えが効かないことを 1 行出す。空 = 出さない
OLD_PAIR_TAGS = {"g1-v1": {"d1-v1"}}.get(SAMPLE_TAG, set())
# 「資料の番号だけ違う組」（D）も作る保存先（ふつうの組に加えて、全部の行から作る。規則は上の q23rd-m2b の説明と cite_rows）。
# 空なら、組の読み方・数・表示はこれまでと 1 バイトも変わらない
CITE_TAGS = {
    "q23rd-m2b": {"q2w-m2b", "q3x-m2b"},
    "q23rdh-m2b": {"q2w-m2b", "q3x-m2b"},  # q23rdh-m2b の D は q23rd-m2b と同じ材料
    "q24rc-m2b": {"q2w-m2b", "q4x-m2b"},  # 土台の 2 段の保存先（全部の行。組の無い問いも）
}.get(SAMPLE_TAG, set())
# D の材料だけにする保存先 → その組を作ったモデル（manifest と合わなければ止まる。OTHER_BASE_TAGS と同じ考え）。ここからはふつうの組を入れず、
# D の組だけを作る。同じ問いに CITE_TAGS の保存先（元のモデルの実例）からも D の組ができたら、そちらを残す（先に見る保存先を残す。
# 見る順 = SAMPLE_TAGS のうち CITE_TAGS にあるもの、次にここに書いた順）
CITE_ONLY_TAGS = {
    **{
        t: {
            "q3x-q2wr": {
                "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
                "revision": "1a96d2e04e8b40e55fb786eaf8efafd8fd6a1685",
            }
        }
        for t in ("q23rd-m2b", "q23rdh-m2b")
    },
    # q24rc-m2b: q3x-m2b は土台に入っていないので D だけの材料にする（元のモデル m2b の答え）。q3x-q2wr は前回と同じ（同じ問いは q3x-m2b を残す）
    "q24rc-m2b": {
        "q3x-m2b": {
            "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
            "revision": "192c538bfde7423e9637b82e34de5399c425395d",
        },
        "q3x-q2wr": {
            "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
            "revision": "1a96d2e04e8b40e55fb786eaf8efafd8fd6a1685",
        },
    },
}.get(SAMPLE_TAG, {})
# D の線（結果を見る前に決めた、2026-11-20 22:25）: 確かめの後に残る D の組がこの数に届かなければ、学習の前に止まる。
# q24rc-m2b では前向きの組（<保存先>#cite）の数に当てる（逆向きの組は数えない）
CITE_MIN_PAIRS = 100
# 根拠の学習 v2 = q24rc-m2b（2026-11-22 05:10 ごろ、ユーザーの了承 = ダイアログ「実装する」）。土台の組は q24r-m2b と同じ（q2w-m2b 219 + q4x-m2b 516 +
#   m2r-dpo3r2 446、元 m2b 192c538b、設定も同じ）で、比べる相手は q24r（35d904f9）。q24r との違いは、下の 2 種類の根拠の組を足したことだけ。
#   なぜ: 前回の D（q23rd-m2b: 根拠の番号だけ違う 209 組）は、手元の 2 段 dev で「根拠に正解のチャンクを選べた数」が、正解のチャンクが 1 位の問い
#   108 → 89（−19）・2 位の問い 59 → 64（+5）・3 位より下 3 → 3 だった（1 段でも 1 位 367 → 326）。読み: (1) 209 組が全部「1 位（など）を選んだのが
#   間違いで、正しいのは別の資料」という向きだけだったので「1 位を避ける」を覚えた (2) 209 組の約 6 割は、モデルが選んだ資料にも正解の文字列がある組
#   （規則 3 で「偶然の一致として使う」とした組）で、どちらが正しい根拠か紛らわしかった。
#   1. 前向きの組（CITE_RULE "strict"）: 作りは cite_rows と同じ。ただし使うのは「悪い側の資料に正解の文字列が無い」組だけ。規則 3 で偶然の一致として
#      使っていた組（正解の文字列が Y の名前と別の文にしか無い）は使わない（数だけ数える）。
#   2. 逆向きの組（CITE_MIRROR）: 同じ材料の行のうち、答えの資料が 1 位（gold_rank 0）で、温度 0 の答えが正解と一致し、根拠に 1 位を選んでいる行から作る。
#      良い = その答え + 1 位の資料、悪い = 同じ答え + 2 位の資料（2 位の資料に正解の文字列がある行は使わない）。数は前向きの組と同じ数まで
#      （元の記事の確かめの後で数える。取る順 = SFT_DATA_ID:q_id の sha1 の小さい順。候補が足りなければあるだけ使う）。
#   m2r は q24r と同じ 446（根拠の組は CAP_NOT_COUNTED）。EPOCHS 2（q24r と同じ = 1 組を 2 回）。N_VAL と検証・保存の間隔は組の実数から計算する
#   （下の N_VAL の説明）。線を見る組は q24r と同じ q2w-m2b（LINE_TAG）。
#   線（結果を見る前に決めた。2026-11-22）: 学習後の検証で q2w-m2b の組の margin 0.5 以上（M2E_MIN_MARGIN）。確かめ（比べる相手 q24r）で、
#   (1) 2 段 dev の「正解のチャンクが 1 位」の行の根拠○が 3 問以上落ちない (2) 「正解のチャンクが 2 位」の行の根拠○が 6 問以上増える
#   (3) 1 段（s2 622 問）の score_contains が標準誤差の 2 倍を超えて悪くない (4) 2 段 dev の score_contains が標準誤差の 2 倍以上良い
#   (5) JEMHopQA の全体 em が 4 問以上下がらない。
#   足した線（2026-11-22 05:25 ごろ、ユーザーの決定 = ダイアログ「足す」。q24r の 1 段・2 段 dev の結果 batch100 が出る前に決めた）:
#   (6) いまの回答モデル q2wr（1a96d2e0）に対しても、1 段が標準誤差の 2 倍を超えて悪くない・JEMHopQA の全体 em が 4 問以上下がらない
#       （q24r 自体が q2wr より悪いと、q24r に勝っても q2wr に負けることがあるため。確かめの設定には q2wr・q24r・q24rc の 3 つを並べる）。
#   全部通ったときだけ提出を相談する
# ここに無いタグは前回の規則（"rule3" = 規則 3 で偶然の一致も使う・逆向きの組なし）。q23rd-m2b・q23rdh-m2b の組はこれまでと同じ
CITE_RULE = {"q24rc-m2b": "strict"}.get(SAMPLE_TAG, "rule3")
CITE_MIRROR = {"q24rc-m2b": True}.get(SAMPLE_TAG, False)
# 正解が別の人の値になっている疑いのある問い（syn_m2 の m2d が出す一覧。家族のたどり方が「弟は A、甥に B がいる」の B を
# 取っていた）。この問いの組は使わない。WORK_DIR からの相対パス
DOUBT_FILES = {
    "m2cd-m2b": ["syn/m2d/m2c_doubt.json"],
    "m2e-m2b": ["syn/m2d/m2c_doubt.json"],  # m2e には m2c の問いが入っている
    "m2f-m2b": ["syn/m2d/m2c_doubt.json"],  # m2f も同じ問い
}.get(SAMPLE_TAG, [])
# 悪い答えが間違いと言い切れない組（dpo_sample m2d の 6 組を見て 2026-11-16 に合意）。この問いの組は使わない。
# 1 つ目の悪い答え「光希」は正解 Kōki, と同じ人の本名、2 つ目の悪い答え「SET隊」は同じ人が入っていた別のユニット
# （どちらも資料ではなく知識での判断）。組に無い問いを書くと止まる（字の違いに気づくため）
DOUBT_QUESTIONS = {
    "m2cd-m2b": [
        "「深紅の花」を発表した歌手の次女は誰ですか？",
        "『神様のいたずら』の主演俳優がメンバーのユニットは何ですか？",
    ]
}.get(SAMPLE_TAG, [])
SMOKE = False  # True: 数ステップだけ（HF には -smoke で置く）

# 元の回答モデル（= 参照モデル）。dpo_sample の BASE と同じものにする（manifest で確かめる）
# 2・3 周目: 1 周目の DPO（d1-v1-r1 = cac084a8、run016）が元。d1-v1-r1 は SFT v1（qwen3.5-0.8b-rag-sft@257b8c83）が元
# 4 周目: 3 周目の d4-dpo1-r2（866bf9eb、run019 / run020 の回答モデル）が元
# m2c: m2b-dpo3r2-r1（192c538b、run028 の回答モデル）が元
# m2br: m2b と同じ 866bf9eb が元（192c538b に重ねない。重ねた学習は 2 回続けて本番で上がらなかった）
# m2e・m2f: いまの回答モデル 192c538b（run037・run040 = 最高 の回答モデル）が元。組は、いまの検索の資料の並びで 192c538b に答えさせたもの。
#   設定は m2b（+13 刻み）のときと同じ（β・RPO・LoRA・学習率・エポック・実効バッチ）。
#   線（結果を見る前に決めた）: 学習後の検証の margin が M2E_MIN_MARGIN 以上（m2b は 1.10、m2cd は 0.091）。届かなければ本番の前に相談する
# q2w: m2e・m2f と同じ（元 192c538b、設定は m2b のときと同じ、線も同じ）。違うのは問い = 書き手が書いた 2 段の問い。
#   組 219 → 検証 30 / 学習 189 → 1 エポック 11 更新 × 3 = 33 更新（検証・保存は 9・18・27・33 更新）
# q2wr: q2w と同じ元 192c538b・同じ設定（6 エポック）。組 219 + 219 = 438 → 検証 60 / 学習 378 → 1 エポック 23 更新 × 6 = 138 更新（検証・保存は 23 更新ごと）。
#   線（結果を見る前に決めた）: 学習後の検証のうち q2w-m2b の組の margin が M2E_MIN_MARGIN 以上（r2 は 0.633）。届かなければ確かめの前に相談する
# c2r: いまの最高 q2wr-m2b-r1（1a96d2e0、run043 の回答モデル）が元。設定は q2wr と同じで、エポックだけ 2（組が 1,500 前後あるので、更新の数を q2wr の 138 に近づける）。
#   組 836 + 446 + 219 = 1,501 → 検証 90 / 学習 1,411 → 1 エポック 88 更新 × 2 = 176 更新（検証・保存は 44 更新ごと）。
#   線（結果を見る前に決めた。N1）: 学習後の検証のうち c2-q2wr の組の margin が M2E_MIN_MARGIN 以上。届かなければ確かめの前に相談する
# q3xr: 元 = q2wr（1a96d2e0、run043 の回答モデル。run044 = B が本番で下がったので確定）。設定は q2wr と同じ（β・RPO・LoRA・学習率・実効バッチ・長さ）で、
#   エポックと検証の間隔だけ組の数で決める（下の EPOCHS）。線（結果を見る前に決めた）: 学習後の検証のうち q3x-q2wr の組の margin が
#   M2E_MIN_MARGIN 以上。届かなければ確かめの前に相談する
# q23r: 元 = m2b（192c538b）= q2wr-m2b-r1 と同じ元（q2wr に重ねない）。設定は q2wr と同じ（β・RPO・LoRA・学習率・実効バッチ・長さ）で、
#   エポックと検証の間隔だけ組の数で決める（下の EPOCHS）。線（結果を見る前に決めた）: 学習後の検証のうち q3x-m2b の組の margin が
#   M2E_MIN_MARGIN 以上。届かなければ確かめの前に相談する
# q24r: 元 = m2b（192c538b）= q2wr-m2b-r1 と同じ元。設定は q2wr と同じ（β・RPO・LoRA・学習率・実効バッチ・長さ）で、エポックと検証の間隔だけ
#   組の数で決める（下の EPOCHS）。学習後の線（これまでと同じ）: 検証のうち q2w-m2b の組の margin が M2E_MIN_MARGIN（0.5）以上。
#   届かなければ確かめの前に相談する。
#   本番に出す線（結果を見る前に決めた。2026-11-21 21:54 ごろ、ユーザーの決定「2 段が良いときだけ」）: 確かめ 2 本で
#   (1) 1 段（s2 622 問）の score_contains が、対照 r40_q2wr より標準誤差の 2 倍を超えて悪くない
#   (2) JEMHopQA の全体の em が 4 問以上下がらない
#   (3) 書き手の 2 段の dev 278 問の score_contains が、対照より標準誤差の 2 倍以上良い
#   3 つとも通ったときだけ本番に出す。理由: run043 の後、回答モデルを替えた提出は 3 回続けて上がらなかった（run044 −6 = PAIR も一緒に変えた / run045 −1 = 1 段の線にちょうど当たったのを賭けで出した / run046 −1 = (1)(2) とも通過）。(3) の線は run045（+0.011 ± 0.009）・run046（+0.009 ± 0.008）とも届いていなかった
# q2wpr（2026-11-22）: 元 = m2b（192c538b）= q2wr-m2b-r1 と同じ元。設定も q2wr-m2b-r1 と同じ（β・RPO・LoRA・学習率・実効バッチ・長さ・
#   6 エポック・検証 60・検証と保存の間隔 23）。学習後の線（結果を見る前に決めた。q2wr の q2w-m2b の線と同じ）: 検証のうち q2wp-m2b の組の
#   margin が M2E_MIN_MARGIN（0.5）以上。届かなければ確かめの前に相談する
# REVISION はこのファイルに 1 つだけ: c2r-q2wr・q3xr-q2wr（元 = q2wr 1a96d2e0）を使うときは、REVISION も 1a96d2e0 に戻す
#   （戻さないと「組を作ったモデルと、ここの元のモデルが違う」で止まる）
MODEL_ID = "daisuke-hoshina/qwen3.5-0.8b-rag-dpo"
REVISION = "192c538bfde7423e9637b82e34de5399c425395d"
# jn1-q2wprd（2026-11-27）だけは、元 = 参照 = いまの回答モデル q2wprd（q2wprd-m2b-r1、run050・run051 の回答モデル）。
# ほかのタグは上の 1 行のまま（m2b）
REVISION = {"jn1-q2wprd": "c6a33dba919722399efee16a6e381150793b8e98"}.get(SAMPLE_TAG, REVISION)
# jn3-q2wprd（2026-11-28）も jn1-q2wprd と同じ元 = 参照 q2wprd
REVISION = {"jn3-q2wprd": "c6a33dba919722399efee16a6e381150793b8e98"}.get(SAMPLE_TAG, REVISION)
# jn4-q2wprd（2026-11-28）も同じ元 = 参照 q2wprd
REVISION = {"jn4-q2wprd": "c6a33dba919722399efee16a6e381150793b8e98"}.get(SAMPLE_TAG, REVISION)
# r4-jn4（2026-11-29）: 元 = 参照 = jn4（jn4-q2wprd-r1 を rag-dpo に置いたリビジョン。run056 の回答モデル）
REVISION = {"r4-jn4": "6541dd6cd93f4f2329b1090e012ed1d165b217c1"}.get(SAMPLE_TAG, REVISION)
# g1-v1（2026-11-27）: 元 = 参照 = 1 段目の SFT v1（SFT のリポジトリ）。ほかのタグは上の値のまま。push 先は HF_REPO_NAME（rag-dpo）のまま
MODEL_ID = {"g1-v1": "daisuke-hoshina/qwen3.5-0.8b-rag-sft"}.get(SAMPLE_TAG, MODEL_ID)
REVISION = {"g1-v1": "257b8c83f5c0b4d21a5ee65535e7d5a6687fb643"}.get(SAMPLE_TAG, REVISION)
# t1-g1（2026-11-27）: 元 = 参照 = 1 回目のモデル g1（g1-v1-r1 を rag-dpo に置いたリビジョン）。決まったら、ここの 1 行だけに 40 桁で書く。
# None のまま t1-g1 で回すと、すぐ下で止まる（ほかのタグには関係しない）
G1_REVISION = "47ffa34a084bf9aeb76512338af42e735c2b7bd6"
REVISION = {"t1-g1": G1_REVISION}.get(SAMPLE_TAG, REVISION)
if SAMPLE_TAG == "t1-g1" and not re.fullmatch(r"[0-9a-f]{40}", REVISION or ""):
    raise RuntimeError(
        "g1 のリビジョンが未設定（G1_REVISION に g1-v1-r1 の sha を 40 桁で書いてから回す）"
    )
M2E_MIN_MARGIN = 0.5
# 線 (G1)（g1-v1。結果を見る前に決めた。画面に出すだけで止めない）: 学習後の検証（全部）の acc がこれ以上。None = 出さない（これまでと同じ）
ACC_MIN = {"g1-v1": 0.70}.get(SAMPLE_TAG)
HF_REPO_NAME = "qwen3.5-0.8b-rag-dpo"  # 自分のアカウントの下に作る（非公開）
# True: 問いの元の記事のチャンクが資料 10 件にあり、そのチャンクが正解を含む組だけ使う（JEMHopQA はそのまま）。
# 元の記事が資料に無い問いで「正解と一致した答え」は当て推量なので、良い答えとして教えない（analysis_v5）
FILTER_SOURCE_IN_CONTEXT = True
SQUAD_URLS = {  # 元の記事名を引く（sft_data の SOURCES と同じ URL・コミット）
    "jsquad": [
        "https://raw.githubusercontent.com/yahoojapan/JGLUE/"
        "6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jsquad-v1.3/train-v1.3.json"
    ],
}

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.0  # DPO は参照との差を見るので dropout は使わない
LORA_TARGET = (  # sft_train と同じ層
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)"
)
BETA = 0.1
RPO_ALPHA = 1.0  # 良い答えの負の対数尤度（1 トークンあたり）の重み。0 で標準の DPO
# q3xr-q2wr-r1 のエポックと検証の間隔は、dpo_sample q3x-q2wr の組の数 N が分かってから決める。決め方（2026-11-20）:
#   組 N（q3x-q2wr）+ min(N, 446)（m2r）= 合計 T → 検証 60 → 学習 T − 60 → 1 エポックの更新 U = (T − 60) // 16
#   （下の TOTAL_STEPS と同じ切り捨て。長すぎて除く組があれば学習の組はその分減る）→ EPOCHS = max(1, round(138 / U))
#   （更新の数を q2wr-m2b-r1 の 138 に近づける）→ EVAL_EVERY = SAVE_EVERY = U。
#   いまの EPOCHS 4・検証 60・(34, 34) は仮の値（N = 300 とした値）。dpo_sample の組の数で直す
# q23rd-m2b-r1（D 用）は q23r-m2b-r1 と同じ EPOCHS を使う（1 組を見る回数をそろえる。違いは D の組があることだけ）。検証は 120。
#   EVAL_EVERY = SAVE_EVERY = D 用の 1 エポックの更新の数 = (D 用の組の合計 − 120) // 16。いまの (69, 69) は見込みの値
#   （2026-11-21。N = 419・D の組 150 とした値: 2 段 638 + D 150 + 1 段 446 = 1,234、学習 1,114、U = 69。D の組の数はこのノートが数えるので、
#   エポックの切れ目と数更新ずれることがある。最後の更新では必ず検証・保存する）
# q23r-m2b-r1 も同じく組の数で決める。決め方（2026-11-20 22:2x）: 2 段の組 S = 219（q2w-m2b）+ N（q3x-m2b）、1 段の組 = min(S, 446)（m2r）、
#   合計 T → 検証 90 → 学習 T − 90 → 1 エポックの更新 U = (T − 90) // 16（下の TOTAL_STEPS と同じ切り捨て）→ EPOCHS = max(1, round(138 / U))
#   → EVAL_EVERY = SAVE_EVERY = U。決めた値（2026-11-21。dpo_sample q3x-m2b = 組 419 → N = 419）:
#   T = 638 + 446 = 1,084、学習 994、U = 62 → EPOCHS = round(138 / 62) = 2（124 更新）・検証 90・(62, 62)
LR, WARMUP_RATIO, EPOCHS = (
    1e-5,
    0.05,
    2,
)  # q23r-m2b-r1・q23rd-m2b-r1: 2（N = 419 → 994 組 ÷ 16 = 1 エポック 62 更新 × 2 = 124 更新）。q3xr-q2wr-r1: 4（仮。使わなかった）。c2r-q2wr-r1: 2（1,411 組 ÷ 16 = 1 エポック 88 更新 × 2 = 176 更新）。q2wr-m2b-r1 は 6（r2 と同じ。378 組 ÷ 16 = 1 エポック 23 更新 × 6 = 138 更新）。3 周目の r2: 1 → 3。q2w-m2b-r2: 3 → 6（189 組 ÷ 16 = 1 エポック 11 更新 × 6 = 66 更新）。 LoRA なので全体学習の DPO（5e-7〜1e-6）より大きくする
# 次の学習の候補（_NEXT_TAGS）のエポックと検証・保存の間隔は仮の値（組の数が分かってから決める）。決め方は q23r-m2b と同じ:
#   合計 T → 学習 T − N_VAL → 1 エポックの更新 U = 学習 // 16（切り捨て）→ EPOCHS = max(1, round(138 / U))、EVAL_EVERY = SAVE_EVERY = U。
#   H = q3h-m2b の組 110（dpo_sample q3h-m2b の実数、2026-11-21 12:16）、F = q4x-m2b の組 340（見込み = q4x の train 1,200 問 × q3x-m2b の割合 0.28）、
#   D = 209 = q23rd-m2b-r1 の実数。2 段の q2w-m2b 219 + q3x-m2b 419 = 638、1 段 m2r 446（q2rh は q2w-m2b と同じ 219）:
#   q23rh = 638 + 446 + H = 1,194 → 学習 1,074 → U 67 → 2（134 更新）/ q23rdh = 638 + D + 446 + H = 1,403 → 学習 1,253 → U 78 → 2 /
#   q234r = 638 + F + 446 = 1,424 → 学習 1,304 → U 81 → 2（仮）/ q234rh = q234r + H = 1,534 → 学習 1,384 → U 86 → 2（仮。172 更新）/
#   q2rh = 219 + 219 + H = 548 → 学習 473 → U 29 → round(4.76) = 5（145 更新。q2wr-m2b-r1 は 23 × 6 = 138）
# q24r-m2b・q24rh-m2b（2026-11-21 夕方）も同じ決め方。N4 = q4x-m2b の組の数（dpo_sample q4x-m2b の線は 300 以上）:
#   2 段の組 S = 219（q2w-m2b）+ N4、1 段の組 = min(S, 446)（m2r。q24rh も q3h-m2b は数えない）、H = 110（q3h-m2b）。
#   q24r の合計 T = S + min(S, 446)、q24rh の合計 T = S + min(S, 446) + H → 学習 T − N_VAL → U = (T − N_VAL) // 16 →
#   EPOCHS = max(1, round(138 / U))、EVAL_EVERY = SAVE_EVERY = U。N_VAL は、線を見る q2w-m2b の組が検証に 30 前後
#   （q2wr-m2b・q2rh-m2b と同じ）になるよう、T × 30 / 219 を 15 の倍数に丸めた数（下の N_VAL）。
#   はじめは仮の値だった（N4 = 340 = 上の F と同じ見込みでの値）: q24r = 559 + 446 = 1,005、N_VAL 135 → 学習 870 → U 54 → round(2.56) = 3
#   （162 更新）/ q24rh = 1,005 + H = 1,115、N_VAL 150 → 学習 965 → U 60 → round(2.30) = 2（120 更新）。
#   決めた値（2026-11-21 21:51 JST、dpo_sample q4x-m2b の実数 = 組 516 で線 300 以上を通過 → N4 = 516。答えの資料の順位ごとの組は
#   1 位 106 / 2 位 317 / 3〜5 位 54 / 6〜10 位 39）:
#   q24r = 2 段 735 + 1 段 min(735, 446) = 446 → T 1,181、N_VAL = 1,181 × 30 / 219 = 161.8 → 165 → 学習 1,016 → U 63 →
#   round(138 / 63 = 2.19) = 2（126 更新）・(63, 63) / q24rh = 1,181 + H = 1,291、N_VAL = 176.8 → 180 → 学習 1,111 → U 69 →
#   round(138 / 69 = 2.00) = 2（138 更新）・(69, 69)。2026-11-21 21:54 ごろ、ユーザーの決定（ダイアログ）: 次の学習は q24r-m2b を
#   2 エポック（この決め方どおり）。q24rh-m2b は回さないが、仮の値を残さないよう同じ式で直した
EPOCHS = {
    **dict.fromkeys(_NEXT_TAGS, 2),
    "q2rh-m2b": 5,
    "q24r-m2b": 2,  # N4 = 516 で決めた値（U 63 × 2 = 126 更新）。仮の値（N4 = 340）は 3 だった
    "q24rh-m2b": 2,  # N4 = 516 で決めた値（U 69 × 2 = 138 更新。回さない）。仮の値（N4 = 340）も 2 だった
    # q24rc-m2b（2026-11-22）: q24r-m2b と同じ 2（1 組を 2 回）。見込み: 前向き 150〜200 + 逆向き同数 → T 1,481〜1,581 → U 79〜85 → 158〜170 更新
    "q24rc-m2b": 2,
    # q2wpr-m2b（2026-11-22）: q2wr-m2b-r1 と同じ 6 に固定（組の数では決めない。ユーザーの決定）。q2wp-m2b の組 N（446 以下）→ 合計 2N →
    # 学習 2N − 60 → 1 エポック (2N − 60) // 16 更新 × 6（N = 219 なら 23 × 6 = 138 更新、N = 150 なら 15 × 6 = 90 更新）。
    # 更新の数は [dpo2.1] の「更新ステップ数」に出る。
    # （このファイルの q2wr-m2b は、2026-11-20 に上の既定（LR, WARMUP_RATIO, EPOCHS の 3 つ目）が 2 になってから 2 のまま =
    #   q2wr-m2b-r1 を回した版 a1709a3 の 6 とは違う。
    #   q2wpr-m2b は a1709a3 の q2wr-m2b と同じ 6）
    "q2wpr-m2b": 6,
    # q2wprd-m2b（2026-11-22）: None = 組の実数から決める（[dpo2.1] の検証の分け方の前）。組の合計 T（元の記事・長さの確かめの後）→
    # 学習 T − N_VAL → 1 エポックの更新 U = (T − N_VAL) // 16（下の TOTAL_STEPS と同じ切り捨て）→
    # EPOCHS = 更新の数 U × エポックが TARGET_STEPS（138）にいちばん近いエポック（同じ近さなら少ない方）。
    # 見込み: q2wp-m2b の組 N・m2r も N・dt1-m2b も N（間引いた後）なら T = 3N。N = 219 なら T 657 → U 37 → 4 エポック 148 更新
    # （6 のままだと 222 更新 = 学習しすぎの前例 r2 に近い）
    "q2wprd-m2b": None,
    "q2wcrhd-m2b": None,  # q2wprd-m2b と同じ決め方（6 を超えたら相談の表示 = 下の EPOCHS_ASK_ABOVE）
    "q2wprds-m2b": None,  # q2wprd-m2b と同じ決め方
    # jn1-q2wprd（2026-11-27）: q2wprd-m2b と同じ決め方（138 更新にいちばん近いエポック）。見込み: 600 組 → 学習 540 → U 33 → 4 エポック 132 更新
    "jn1-q2wprd": None,
    # g1-v1（2026-11-27）: 同じ決め方。見込み: 699 組 → 学習 639 → U 39 → 4 エポック 156 更新
    "g1-v1": None,
    "t1-g1": None,  # 同じ決め方（組の実数から）
    # jn3-q2wprd（2026-11-28）: 同じ決め方。見込み: 1,221 組 → 学習 1,161 → U 72 → 2 エポック 144 更新
    "jn3-q2wprd": None,
    "jn4-q2wprd": None,  # jn3-q2wprd と同じ決め方（見込み 1,221 組 → 2 エポック 144 更新）
    # r4-jn4（2026-11-29）: jn4-q2wprd と同じ決め方（138 更新にいちばん近いエポック）。
    # 見込み（replace）: 600 + r4s-jn4 の組 N × 3 → N = 207 なら 1,221 組 → 2 エポック 144 更新、N = 120 なら 960 組 → 学習 900 → 56 × 2 = 112 更新
    "r4-jn4": None,
}.get(SAMPLE_TAG, EPOCHS)
TARGET_STEPS = 138  # 組の数からエポックを決めるときに近づける更新の数（q2wr-m2b-r1 = 23 × 6）
# 組の数から決めたエポックがこれを超えたら、「学習の前に相談する」と画面に出す（止めない。q2wcrhd-m2b = 6。None = 出さない）
EPOCHS_ASK_ABOVE = {"q2wcrhd-m2b": 6}.get(SAMPLE_TAG)
# q23r-m2b-r2（2026-11-21 13:00 ごろ、ユーザーの決定「A の組のまま 6 エポックで学習し直す」）: run045（A = q23r-m2b-r1 b55ab7ff）は本番 408 / 602 で
#   最高 409 から −1。A は組 1,084 を 2 エポック 124 更新（1 組 2 回）、最高の q2wr-m2b-r1 は組 438 を 6 エポック 138 更新（1 組 6 回）。検証の margin は
#   q2w-m2b の組で q2wr 1.472（36 組）対 A 1.172（18 組）、A の q3x-m2b の組は 0.926・acc 0.829。更新の数を 138 にそろえる決め方で 1 組あたりが薄くなったと
#   読み、同じ組（N_VAL 90・間隔 62 も r1 と同じ）を 6 エポック（1 エポック 62 更新 × 6 = 372 更新）で回す。前例: run019 は同じ組でエポックを増やして +3 刻み
EPOCHS = {("q23r-m2b", "r2"): 6}.get((SAMPLE_TAG, RUN_NAME), EPOCHS)
# 学習後に、線を見る組（LINE_TAG）の検証の margin を前の回と比べて表示する（止めない）: (SAMPLE_TAG, RUN_NAME) → (前の回, その margin)
PREV_RUN_MARGIN = {("q23r-m2b", "r2"): ("r1", 0.926)}.get((SAMPLE_TAG, RUN_NAME))
GRAD_ACCUM = 16  # 1 組ずつ流して 16 組で 1 更新
MAX_LEN = 6144
# m2b: 組 186 なので検証は 30（壊れていないかを見るだけ。採るかどうかは JEMHopQA・s2・本番で決める）。
# 学習 156 組 ÷ 16 = 1 エポック 9 更新 → エポックごとに検証・保存。それまでは 150 / 25 / 25
# m2c も同じ値（検証・保存は 9 更新ごとと最後の更新）。m2cd は組が 130 前後なので検証を 20 に（足し込みの確かめが使う数と同じ）
# q2wr は 2 つの保存先の組が半分ずつなので、検証を 60 に（q2w の組が 30 前後入る）。検証・保存は 1 エポック（23 更新）ごと
# c2r は 3 つの保存先を合わせるので、検証を 90 に（c2-q2wr の組が 50 前後入る）。検証・保存は半エポック（44 更新）ごと
# q3xr は q2wr と同じく 2 つの保存先の組を合わせるので検証を 60 に。検証・保存の間隔は仮（組の数で直す。上の EPOCHS の決め方）
# q23r は 3 つの保存先を合わせるので検証を 90 に（c2r と同じ）。検証・保存の間隔は仮（同じく組の数で直す）
N_VAL = {
    "m2cd-m2b": 20,
    "q2wr-m2b": 60,
    "c2r-q2wr": 90,
    "q3xr-q2wr": 60,
    "q23r-m2b": 90,
    "q23rd-m2b": 120,
    # 次の学習の候補: 検証の q3x-m2b の組（線を見る組）が q23r と同じく 35 前後以上になるよう、組の合計の 1 割弱
    "q23rh-m2b": 120,
    "q23rdh-m2b": 150,
    "q234r-m2b": 120,
    "q234rh-m2b": 150,
    "q2rh-m2b": 75,  # 線を見る q2w-m2b の組が検証に 30 前後（q2wr-m2b の 60 組のときと同じ）
    # q24r-m2b・q24rh-m2b（N4 = 516 で決めた値。上の EPOCHS の決め方。仮の値（N4 = 340）は 135・150 だった）:
    # 線を見る q2w-m2b の組が検証に 30 前後
    "q24r-m2b": 165,
    "q24rh-m2b": 180,
    # q24rc-m2b（2026-11-22）: 組の合計 T（根拠の組の数）は実行するまで分からないので、組を合わせた後の実数から計算する（[dpo2.1] の検証の分け方の前。
    # None = 計算する）: N_VAL = 15 × round(T × 30 / 219 / 15)（q24r と同じ決め方）、EVAL_EVERY = SAVE_EVERY = (T − N_VAL) // 16。
    # T = 元の記事・長さの確かめの後の組の数（同じ組からは同じ値 = チェックポイントから再開しても同じ）。SMOKE のときは下の SMOKE の値
    "q24rc-m2b": None,
    "q2wpr-m2b": 60,  # q2wr-m2b と同じ（組の数が変わっても 60）
    "q2wprd-m2b": 60,  # q2wpr-m2b と同じ（ユーザーの決定）
    "q2wcrhd-m2b": 60,  # q2wprd-m2b と同じ
    "q2wprds-m2b": 60,  # q2wprd-m2b と同じ
    "jn1-q2wprd": 60,  # q2wprd-m2b と同じ
    "g1-v1": 60,  # q2wprd-m2b と同じ（d1-v1-r1 は 150 だった）
    "t1-g1": 60,  # q2wprd-m2b と同じ
    "jn3-q2wprd": 60,  # q2wprd-m2b と同じ
    "jn4-q2wprd": 60,  # jn3-q2wprd と同じ
    "r4-jn4": 60,  # jn4-q2wprd と同じ
}.get(SAMPLE_TAG, 30)
EVAL_EVERY, SAVE_EVERY = {
    "q2wr-m2b": (23, 23),
    # q2wpr-m2b: q2wr-m2b と同じ 23（組の数が 219 から変わると 1 エポックの切れ目とはずれる。最後の更新では必ず検証・保存する。
    # 検証と保存は学習の重みを変えない）
    "q2wpr-m2b": (23, 23),
    "q2wprd-m2b": (23, 23),  # q2wpr-m2b と同じ（最後の更新では必ず検証・保存する）
    "q2wcrhd-m2b": (23, 23),  # q2wprd-m2b と同じ
    "q2wprds-m2b": (23, 23),  # q2wprd-m2b と同じ
    "jn1-q2wprd": (23, 23),  # q2wprd-m2b と同じ
    "g1-v1": (23, 23),  # q2wprd-m2b と同じ（最後の更新では必ず検証・保存する）
    "t1-g1": (23, 23),  # q2wprd-m2b と同じ
    "jn3-q2wprd": (23, 23),  # q2wprd-m2b と同じ
    "jn4-q2wprd": (23, 23),  # jn3-q2wprd と同じ
    "r4-jn4": (23, 23),  # jn4-q2wprd と同じ
    "c2r-q2wr": (44, 44),
    "q3xr-q2wr": (34, 34),
    "q23r-m2b": (62, 62),
    "q23rd-m2b": (69, 69),
    # 次の学習の候補（仮。上の EPOCHS の決め方で、組の数が分かってから直す）
    "q23rh-m2b": (67, 67),
    "q23rdh-m2b": (78, 78),
    "q234r-m2b": (81, 81),
    "q234rh-m2b": (86, 86),
    "q2rh-m2b": (29, 29),
    # q24r-m2b・q24rh-m2b（N4 = 516 で決めた値 = 1 エポックの更新 63・69。仮の値（N4 = 340）は (54, 54)・(60, 60) だった）
    "q24r-m2b": (63, 63),
    "q24rh-m2b": (69, 69),
    "q24rc-m2b": (None, None),  # 組の実数から計算する（上の N_VAL の説明）
}.get(SAMPLE_TAG, (9, 9))
# 決めた線（M2E_MIN_MARGIN）を見る検証の組の保存先（モデルに答えさせた、この回の的の組）。None = 検証の全部
LINE_TAG = {
    "q2wr-m2b": "q2w-m2b",
    "c2r-q2wr": "c2-q2wr",
    "q3xr-q2wr": "q3x-q2wr",
    "q23r-m2b": "q3x-m2b",
    "q23rd-m2b": "q3x-m2b",
    **dict.fromkeys(_NEXT_TAGS, "q3x-m2b"),  # 候補どうしで比べられるよう q23r と同じ組で見る
    "q2rh-m2b": "q2w-m2b",  # q2wr-m2b と同じ組で見る（q3x-m2b の組は入れない）
    # q24r-m2b・q24rh-m2b: q2wr-m2b・q2rh-m2b と同じ組で見る（上の _NEXT_TAGS の q3x-m2b を上書きする。q3x-m2b の組は入っていない）
    "q24r-m2b": "q2w-m2b",
    "q24rh-m2b": "q2w-m2b",
    "q24rc-m2b": "q2w-m2b",  # q24r-m2b と同じ組で見る（根拠の組の margin は「保存先ごとの検証」に前向き・逆向き別に出る）
    "q2wpr-m2b": "q2wp-m2b",  # q2wr-m2b の q2w-m2b に当たる組（run048 の並びで取り直した 2 段の組）
}.get(SAMPLE_TAG)
# 決めた線（M2E_MIN_MARGIN）を、保存先ごとに別々に見る組（q2wprd-m2b: 2 段の組と年月日の組のどちらも線以上。2026-11-22）。
# ここにある SAMPLE_TAG は上の LINE_TAG の行の代わりに、保存先ごとに 1 行ずつ出し、届かない方に注意を出す。空 = これまでと同じ
LINE_TAGS = {
    "q2wprd-m2b": ["q2wp-m2b", "dt1-m2b"],
    # q2wcrhd-m2b: モデルに答えさせた 3 つの組（m2r-dpo3r2 は正解から作った組なので線を置かない = q2wprd-m2b と同じ）
    "q2wcrhd-m2b": ["q2wc-m2b", "q3hc-m2b", "dt1-m2b"],
    # q2wprds-m2b: q2wprd-m2b の 2 つ + 答えの切り出しの組（sp2-m2b の組だけの検証も、ここで線と一緒に出る）
    "q2wprds-m2b": ["q2wp-m2b", "dt1-m2b", "sp2-m2b"],
    "jn1-q2wprd": ["jn1-q2wprd"],  # 足した組の margin の線（これまでと同じ表示）
    "t1-g1": [
        "q2wp-g1"
    ],  # 線 (G3): g1 に答えさせた 2 段の組の margin 0.5 以上（ほかの組は「保存先ごとの検証」に出る）
    # jn3-q2wprd: 保存先ごとの margin（出すだけで止めない。m2r には線を置かない = q2wprd-m2b と同じ考え）
    "jn3-q2wprd": ["q2wp-m2b", "dt1-m2b", "jn1-q2wprd"],
    # jn4-q2wprd: jn3-q2wprd と同じ考え（はい・いいえの組だけ jn2-g1）
    "jn4-q2wprd": ["q2wp-m2b", "dt1-m2b", "jn2-g1"],
    # r4-jn4: jn4-q2wprd と同じ考え（2 段の組 q2wp-m2b の行が r4s-jn4 に替わる。add のときは q2wp-m2b も残る）
    "r4-jn4": ["r4s-jn4", *(["q2wp-m2b"] if _R4_ADD else []), "dt1-m2b", "jn2-g1"],
}.get(SAMPLE_TAG, [])
# 2026-11-27（jn1-q2wprd）: 学習の前と後に、検証の組のうち「良い答えの方が悪い答えより対数確率が高い」割合（参照との差でなく、そのモデルでの
# 絶対の比べ方）を、保存先ごと・正解ごとに出す保存先（学習前 = 参照モデルの値、学習後 = 学習したモデルで計算）。空 = 何も出さない（これまでと同じ）
ABS_TAGS = {"jn1-q2wprd": {"jn1-q2wprd"}, "t1-g1": {"jn2-g1"}}.get(SAMPLE_TAG, set())
# jn3-q2wprd（2026-11-28）: はい・いいえの組 jn1-q2wprd で同じ表示（線 (T1)。t1-g1 の jn2-g1 と同じ出し方）
ABS_TAGS = {"jn3-q2wprd": {"jn1-q2wprd"}}.get(SAMPLE_TAG, ABS_TAGS)
# jn4-q2wprd（2026-11-28）: はい・いいえの組 jn2-g1 で同じ表示（線 (T1)）
ABS_TAGS = {"jn4-q2wprd": {"jn2-g1"}}.get(SAMPLE_TAG, ABS_TAGS)
# r4-jn4（2026-11-29）: jn2-g1（jn4 と同じ線 (T1)）に加えて、新しい組 r4s-jn4 でも同じ表示（学習前 = jn4 の値）
ABS_TAGS = {"r4-jn4": {"jn2-g1", "r4s-jn4"}}.get(SAMPLE_TAG, ABS_TAGS)
ABS_MIN_RATE = 0.65  # 線（結果を見る前に決めた。画面に出すだけで止めない）: 学習後の割合がこれ以上
# 保存先ごとに線を替える（ここに無い保存先は ABS_MIN_RATE）。値が None = 線を置かない（割合を出すだけ）。空 = これまでと同じ
# r4-jn4: r4s-jn4 の線は R4S_ABS_LINE の 1 行で決める（結果を見る前に main が書く。None のままなら線なし）
R4S_ABS_LINE = 0.6  # 2026-11-29 08:0x に main が決めた（線 r4 の (R2)。結果の前）
ABS_LINE_BY_TAG = {"r4-jn4": {"r4s-jn4": R4S_ABS_LINE}}.get(SAMPLE_TAG, {})
# 正解ごとでなく、答えの資料の順位ごと（1 位・2 位・3 位以下）に分けて出す保存先（正解が問いごとに違う組）。空 = これまでと同じ（正解ごと）
ABS_BY_RANK = {"r4-jn4": {"r4s-jn4"}}.get(SAMPLE_TAG, set())
# 年月日の組の保存先（dt1-m2b）。「元の記事が資料にあるか」の確かめで、正解の字（括弧なし）の代わりに sft_data dt1 と同じ探す字
# （date1・date2 = 本文での元の字 raw_date、year1 = 正解）で見る
DATE_TAGS = {
    "q2wprd-m2b": {"dt1-m2b"},
    "q2wcrhd-m2b": {"dt1-m2b"},
    "q2wprds-m2b": {"dt1-m2b"},
    "t1-g1": {"dt1-g1"},
    "jn3-q2wprd": {"dt1-m2b"},  # q2wprd-m2b と同じ
    "jn4-q2wprd": {"dt1-m2b"},  # jn3-q2wprd と同じ
    "r4-jn4": {"dt1-m2b"},  # jn4-q2wprd と同じ
}.get(SAMPLE_TAG, set())
# [(間引く保存先, 数の上限にする保存先), …]: 間引く保存先の組を、上限にする保存先の組の数まで使う（元の記事の確かめの後の数。書いた順に）。
# 種類（m2 の kind）× 書き方（date_style。無い組は kind だけ）のまとまりの割合を保つ（数を割合どおりに割り振り、端数は大きい順に 1 ずつ足す。
# まとまりの中は q_id の順に並べてから SEED のまとまりごとの乱数で混ぜ、先頭から取る）。空 = 間引かない
THIN_TAGS = {
    "q2wprd-m2b": [("dt1-m2b", "q2wp-m2b")],
    "q2wcrhd-m2b": [("dt1-m2b", "q2wc-m2b"), ("q3hc-m2b", "q2wc-m2b")],
    "q2wprds-m2b": [("dt1-m2b", "q2wp-m2b"), ("sp2-m2b", "q2wp-m2b")],
    # t1-g1: どれも q2wp-g1 の組の数まで（jn2-g1 は下の THIN_KEEP の決め方）
    "t1-g1": [("dt1-g1", "q2wp-g1"), ("m2b-g1", "q2wp-g1"), ("jn2-g1", "q2wp-g1")],
    # jn3-q2wprd: dt1-m2b は q2wprd-m2b と同じく q2wp-m2b の数まで。jn1-q2wprd（600）は間引かない
    "jn3-q2wprd": [("dt1-m2b", "q2wp-m2b")],
    # jn4-q2wprd: jn3-q2wprd と同じ。jn2-g1（600）は間引かない（THIN_KEEP は t1-g1 だけ）
    "jn4-q2wprd": [("dt1-m2b", "q2wp-m2b")],
    # r4-jn4: jn4-q2wprd と同じ決め方で、数の基準は 2 段の組（replace: r4s-jn4 / add: jn4 と同じ q2wp-m2b）
    "r4-jn4": [("dt1-m2b", "q2wp-m2b" if _R4_ADD else "r4s-jn4")],
}.get(SAMPLE_TAG, [])
# THIN_TAGS のうち、はい・いいえの組の間引き方を替える保存先 → 先に全部残す種類（jn の kind）。2026-11-27（t1-g1 の jn2-g1）:
# その種類の組を先に全部残し、残りの枠を、ほかの種類に はい・いいえ 同じ数ずつ・種類の割合どおりに分ける（thin_keep）。空 = これまでと同じ
THIN_KEEP = {"t1-g1": {"jn2-g1": {"jemhopqa"}}}.get(SAMPLE_TAG, {})
SEED = 0

if SMOKE:
    N_VAL, EVAL_EVERY, SAVE_EVERY, MAX_STEPS, GRAD_ACCUM = 16, 5, 5, 10, 4
else:
    MAX_STEPS = None

TAG = f"{SAMPLE_TAG}-{RUN_NAME}" + ("-smoke" if SMOKE else "")
WORK_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_work"
SAMPLE_DIRS = [f"{WORK_DIR}/dpo/{t}" for t in SAMPLE_TAGS]
CKPT_DIR = f"{WORK_DIR}/dpo/train/{TAG}"
os.makedirs(CKPT_DIR, exist_ok=True)
MANIFESTS = []
for _t, _d in zip(SAMPLE_TAGS, SAMPLE_DIRS, strict=True):
    need_path(_d, "dir", "組の保存先", expect=("manifest.json", "pairs_*.jsonl"))
    with open(os.path.join(_d, "manifest.json"), encoding="utf-8") as f:
        MANIFESTS.append(json.load(f))
    if _t in BASE_FREE_TAGS:
        if not MANIFESTS[-1].get("constructed"):
            raise RuntimeError(
                f"{_d} は正解から作った組ではない（組を作ったモデルの確かめを外せない）"
            )
    elif _t in OTHER_BASE_TAGS:
        if MANIFESTS[-1]["base_model"] != OTHER_BASE_TAGS[_t]:
            raise RuntimeError(
                f"{_d} の組を作ったモデル {MANIFESTS[-1]['base_model']} が、決めたもの {OTHER_BASE_TAGS[_t]} と違う"
            )
    elif MANIFESTS[-1]["base_model"] != {"model": MODEL_ID, "revision": REVISION}:
        raise RuntimeError(
            f"組を作ったモデル {MANIFESTS[-1]['base_model']}（{_d}）と、ここの元のモデルが違う"
        )
SAMPLE_MANIFEST = MANIFESTS[
    0
]  # 組の作り方（モデルカードに書く）。保存先が複数でも同じでなければ止める
_HOW = ("constructed", "gold_fallback", "judge_contains", "n_samples", "temperature")
if SAMPLE_TAG not in MIXED_HOW and any(
    m.get(k) != SAMPLE_MANIFEST.get(k) for m in MANIFESTS for k in _HOW
):
    raise RuntimeError("保存先によって組の作り方が違う")
if CITE_TAGS and not FILTER_SOURCE_IN_CONTEXT:
    raise RuntimeError(
        "D の組は問いの元データの記録（META の src_title）を使う。FILTER_SOURCE_IN_CONTEXT = True で回すこと"
    )
# D だけを作る保存先（CITE_ONLY_TAGS）: 組を作ったモデルを、決めたものと照らす
CITE_ONLY_DIRS = [f"{WORK_DIR}/dpo/{t}" for t in CITE_ONLY_TAGS]
CITE_ONLY_MANIFESTS = []
for _t, _d in zip(CITE_ONLY_TAGS, CITE_ONLY_DIRS, strict=True):
    need_path(_d, "dir", "D だけを作る組の保存先", expect=("manifest.json", "pairs_*.jsonl"))
    with open(os.path.join(_d, "manifest.json"), encoding="utf-8") as f:
        CITE_ONLY_MANIFESTS.append(json.load(f))
    if CITE_ONLY_MANIFESTS[-1]["base_model"] != CITE_ONLY_TAGS[_t]:
        raise RuntimeError(
            f"{_d} の組を作ったモデル {CITE_ONLY_MANIFESTS[-1]['base_model']} が、決めたもの {CITE_ONLY_TAGS[_t]} と違う"
        )
print("学習:", TAG, "/ 組:", SAMPLE_DIRS, "/ 元のモデル:", MODEL_ID, REVISION)

# %% [markdown]
# ## 組を読み、トークン列にする（プロンプトは提出用ノートの answer_prompt と chat template）

# %%
# [dpo2.1 pairs]
from transformers import AutoTokenizer

_ns = {}
exec(load_steps(BASELINE_NOTEBOOK)["step7.1"], _ns)
answer_prompt = _ns["answer_prompt"]
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
END = "<|im_end|>"


def load_rows():
    # 保存先ごとの組を読む。data_id = その組の問いの sft_data の SFT_DATA_ID（q_id は SFT_DATA_ID ごとに振り直されるので一緒に持つ）
    out = []
    for tag, d, man in zip(SAMPLE_TAGS, SAMPLE_DIRS, MANIFESTS, strict=True):
        for p in sorted(glob.glob(os.path.join(d, "pairs_*.jsonl"))):
            with open(p, encoding="utf-8") as f:
                out += [
                    dict(r, sample_tag=tag, data_id=man["data_id"])
                    for r in map(json.loads, f)
                    if r["chosen"]
                ]
    print("保存先ごとの組:", dict(Counter(r["sample_tag"] for r in out)))
    if DROP_SOURCES:
        # g1-v1（2026-11-27）: source が DROP_SOURCES の組を除く（JEMHopQA の組を使わない）。除いた後に 1 組でも残っていたら止める
        n_before = Counter(r["source"] for r in out)
        out = [r for r in out if r["source"] not in DROP_SOURCES]
        n_after = Counter(r["source"] for r in out)
        print(
            f"source {sorted(DROP_SOURCES)} の組を除く（source ごとに 前 → 後）:",
            {s: f"{n_before[s]} → {n_after[s]}" for s in sorted(n_before)},
        )
        if any(r["source"] in DROP_SOURCES for r in out):
            raise RuntimeError(f"除くと決めた source {sorted(DROP_SOURCES)} の組が残っている")
    doubt = set()
    for rel in DOUBT_FILES:
        need_path(os.path.join(WORK_DIR, rel), "file", "正解が疑わしい問いの一覧")
        with open(os.path.join(WORK_DIR, rel), encoding="utf-8") as f:
            doubt |= {x["question"] for x in json.load(f)}
    if DOUBT_FILES:
        n = len(out)
        out = [r for r in out if r["question"] not in doubt]
        print(f"正解が疑わしい問い（{DOUBT_FILES}、{len(doubt)} 問）の組を除く: {n} → {len(out)}")
    if DOUBT_QUESTIONS:
        have = {r["question"] for r in out}
        miss = [q for q in DOUBT_QUESTIONS if q not in have]
        if miss:
            raise RuntimeError(f"除くと決めた問いが組に無い（字が違う？）: {miss}")
        n = len(out)
        out = [r for r in out if r["question"] not in DOUBT_QUESTIONS]
        print(
            f"悪い答えが間違いと言い切れない問い（{len(DOUBT_QUESTIONS)} 問）の組を除く: {n} → {len(out)}"
        )
    if GOLD_CHOSEN_TAGS:
        n_gold, n_text, n_same = 0, 0, 0
        for r in out:
            if r["sample_tag"] not in GOLD_CHOSEN_TAGS:
                continue
            if int(r["contexts"][r["gold_rank"]]["chunk_id"]) != int(r["chunk_id"]):
                raise RuntimeError(f"根拠の資料が gold_rank の資料と違う: {r['q_id']}")
            new = json.dumps({"answer": r["gold"], "chunk_id": r["chunk_id"]}, ensure_ascii=False)
            n_gold += 1
            n_text += new != r["chosen"]
            if r.get("chosen_from") == "model":
                r["chosen_from"] = "gold_form"
            r["chosen"] = new
            n_same += new == r["rejected"]
        if n_same:
            raise RuntimeError(f"良い答えを正解に差し替えたら、悪い答えと同じになった組が {n_same}")
        print(
            f"{sorted(GOLD_CHOSEN_TAGS)} の組 {n_gold} は、良い答えを「正解 + sft_data の根拠の資料」にした（文字列が変わった組 {n_text}）"
        )
    if FIX_CHOSEN_CHUNK:
        n_fix = 0
        for r in out:
            if r.get("chosen_from") == "model" and r.get("chosen_chunk") != "same":
                r["chosen"] = json.dumps(
                    {"answer": r["gold"], "chunk_id": r["contexts"][r["gold_rank"]]["chunk_id"]},
                    ensure_ascii=False,
                )
                r["chosen_from"] = "gold_chunk"
                n_fix += 1
        print(
            f"良い答えが答えの資料以外を根拠にしていた組 {n_fix} は、良い答えを「正解 + 答えの資料」に差し替えた /"
            " 良い答えの出どころ:",
            dict(Counter(r.get("chosen_from") for r in out)),
        )
    if OLD_PAIR_TAGS:
        # g1-v1: 古い形の組（2026-11-08 の dpo_sample。chosen_from・chosen_chunk が無い）は、根拠の差し替えの対象にならない
        _old = [r for r in out if r["sample_tag"] in OLD_PAIR_TAGS]
        print(
            f"古い形の組 {sorted(OLD_PAIR_TAGS)}: {len(_old)} 組（chosen_from の無い組 {sum('chosen_from' not in r for r in _old)}・"
            f"chosen_chunk の無い組 {sum('chosen_chunk' not in r for r in _old)}）= 根拠の差し替えは効かない（良い答えはモデルの答えのまま）"
        )
    return out


# D（資料の番号だけ違う組）: dpo_sample の正誤の判定と同じ正規化（NFKC・小文字・空白と記号を除く）
_CITE_PUNCT = re.compile(r"[\s「」『』（）()\[\]【】、。，．,.・:：;；!！?？\"'“”‘’〜~ー-]")


def cite_norm(s):
    return _CITE_PUNCT.sub("", unicodedata.normalize("NFKC", s or "").lower())


def cite_answer(raw):
    # モデルの答え（JSON）→（答えの文字列, chunk_id）。JSON として読めない・項目が足りないときは (None, None)
    try:
        d = json.loads(raw)
        return str(d["answer"]), int(d["chunk_id"])
    except (TypeError, ValueError, KeyError):
        return None, None


def cite_core(title):
    # 末尾の括弧書きを除いた記事名（「リーン (映画監督)」→「リーン」。syn_q2 の core_title と同じ）
    t = title or ""
    return re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", t).strip() or t


def cite_sentences(c):
    # 資料を文に分ける: 記事名を 1 つの文、本文は「。」と改行で区切る
    return [c["title"]] + [x for x in re.split(r"[。\n]", c["text"]) if x.strip()]


def cite_rule3(data_id, q_id, bad_c, gold):
    # 規則 3（2026-11-21、文の単位）。→（使うか, 数える枝の名前）
    m = META.get((data_id, q_id)) or {}
    if not m.get("src_title"):
        return False, "Y の記事名（META）が引けない（使わない）"
    if gold not in cite_norm(bad_c["title"] + "\n" + bad_c["text"]):
        return True, "悪い側の資料に正解の文字列が無い（使う）"
    if norm_match(bad_c["title"]) == norm_match(m["src_title"]):
        return False, "Y の記事の別のチャンクに正解の文字列がある（使わない）"
    y = cite_norm(cite_core(m["src_title"]))
    if y and any(gold in cite_norm(x) and y in cite_norm(x) for x in cite_sentences(bad_c)):
        return False, "正解の文字列と Y の名前が同じ文にある（使わない）"
    return True, "正解の文字列が Y の名前と別の文にしか無い（偶然の一致として使う）"


def cite_rule_strict(data_id, q_id, bad_c, gold):
    # 根拠の学習 v2 の前向きの組（CITE_RULE "strict"、2026-11-22）: 悪い側の資料に正解の文字列が無い組だけ使う。
    # 規則 3 で偶然の一致として使っていた組も使わない（数だけ数える）。ほかの枝は規則 3 と同じ
    use, why = cite_rule3(data_id, q_id, bad_c, gold)
    if why == "正解の文字列が Y の名前と別の文にしか無い（偶然の一致として使う）":
        return False, "正解の文字列が Y の名前と別の文にしか無い（偶然の一致。v2 では使わない）"
    return use, why


def cite_mirror(r, n):
    # 逆向きの組の候補（CITE_MIRROR、2026-11-22）。→（答えの文字列, 1 位の資料, 2 位の資料）か None。n に枝ごとの数を足す
    # 答えの資料が 1 位（gold_rank 0）で、温度 0 の答えが正解と（cite_norm で）一致し、根拠に 1 位を選んだ行だけ。
    # 2 位の資料に正解の文字列がある行は使わない（どちらが正しい根拠か紛らわしい）
    if r["gold_rank"] != 0:
        n["答えの資料が 1 位でない"] += 1
        return None
    ctx, gold = r["contexts"], cite_norm(r["gold"])
    a, cid = cite_answer(r.get("greedy"))
    if a is None or not gold or cite_norm(a) != gold:
        n["温度 0 の答えが正解と一致しない"] += 1
        return None
    if cid != int(ctx[0]["chunk_id"]):
        n["温度 0 が 1 位以外を根拠にした"] += 1
        return None
    if len(ctx) < 2:
        n["2 位の資料が無い"] += 1
        return None
    if gold in cite_norm(ctx[1]["title"] + "\n" + ctx[1]["text"]):
        n["2 位の資料に正解の文字列がある（使わない）"] += 1
        return None
    n["候補"] += 1
    return a, ctx[0], ctx[1]


def cite_rows():
    # CITE_TAGS の保存先と CITE_ONLY_TAGS の保存先の全部の行（組の無い問いも）から、資料の番号だけ違う組（D）を作る。規則:
    # 1. 答えの資料 = contexts[gold_rank]（gold_rank が無い行は作らない）
    # 2. 悪い答え = 温度 0、次に 8 通りを保存の順に見て、最初に「JSON として読める・答えの文字列が正解と norm で一致・
    #    chunk_id が 10 件の資料のどれかで答えの資料でない」ものを採る
    # 3. cite_rule3（文の単位。使わない組は数だけ数える）
    # 4. 良い答え = 悪い答えと同じ答えの文字列 + 答えの資料。どちらも json.dumps の形にそろえる（違いは chunk_id だけ）
    # 5. 組の名前 = <q_id>#cite:<保存先>、保存先の名前 = <保存先>#cite（ふつうの組・参照モデルの控えと重ならない。同じ問いに両方あってよい）
    # 6. CITE_ONLY_TAGS の保存先は、同じ問いに CITE_TAGS の保存先（先に見る）から D の組ができていれば使わない
    # 7. CITE_RULE "strict"（q24rc-m2b）: 3 の代わりに cite_rule_strict（悪い側の資料に正解の文字列が無い組だけ使う）
    # 8. CITE_MIRROR（q24rc-m2b）: 同じ行から逆向きの組の候補も作る（cite_mirror）。組の名前 = <q_id>#cite1:<保存先>、保存先の名前 = <保存先>#cite1。
    #    同じ問いは先の保存先の候補を残す（6 と同じ）。数を前向きの組にそろえるのは、元の記事の確かめの後（下の CITE_MIRROR のところ）
    out, made, made1 = [], set(), set()
    rule = cite_rule_strict if CITE_RULE == "strict" else cite_rule3
    srcs = [
        (t, d, m)
        for t, d, m in zip(SAMPLE_TAGS, SAMPLE_DIRS, MANIFESTS, strict=True)
        if t in CITE_TAGS
    ]
    srcs += list(zip(CITE_ONLY_TAGS, CITE_ONLY_DIRS, CITE_ONLY_MANIFESTS, strict=True))
    print(
        "D の組（資料の番号だけ違う組）:"
        + (
            "（v2: 前向きは悪い側の資料に正解の文字列が無い組だけ / 逆向きの候補も作る）"
            if CITE_MIRROR
            else ""
        )
    )
    for tag, d, man in srcs:
        n, n1 = Counter(), Counter()
        for p in sorted(glob.glob(os.path.join(d, "pairs_*.jsonl"))):
            with open(p, encoding="utf-8") as f:
                for r in map(json.loads, f):
                    n["行"] += 1
                    if r.get("gold_rank") is None:
                        n["gold_rank が無い"] += 1
                        continue
                    if CITE_MIRROR and (m1 := cite_mirror(r, n1)):
                        if (man["data_id"], r["q_id"]) in made1:
                            n1["同じ問いの逆向きの候補が先の保存先にある（使わない）"] += 1
                        else:
                            made1.add((man["data_id"], r["q_id"]))
                            a1, c1, c2 = m1
                            out.append(
                                {
                                    "q_id": f"{r['q_id']}#cite1:{tag}",
                                    "cite_of": r["q_id"],
                                    "source": r["source"],
                                    "question": r["question"],
                                    "gold": r["gold"],
                                    "contexts": r["contexts"],
                                    "gold_rank": r["gold_rank"],
                                    "chosen": json.dumps(
                                        {"answer": a1, "chunk_id": c1["chunk_id"]},
                                        ensure_ascii=False,
                                    ),
                                    "rejected": json.dumps(
                                        {"answer": a1, "chunk_id": c2["chunk_id"]},
                                        ensure_ascii=False,
                                    ),
                                    "chosen_from": "cite1",
                                    "cite_from": "温度 0",
                                    "cite_why": "逆向き（良い = 1 位、悪い = 2 位）",
                                    "cite_rank": 1,
                                    "cite_title": c2["title"],
                                    "sample_tag": f"{tag}#cite1",
                                    "data_id": man["data_id"],
                                }
                            )
                    ctx = r["contexts"]
                    good_c = ctx[r["gold_rank"]]
                    pos = {int(c["chunk_id"]): i for i, c in enumerate(ctx)}
                    gold = cite_norm(r["gold"])
                    pick = None
                    for src, raw in [("温度 0", r.get("greedy"))] + [
                        ("8 通り", x) for x in r.get("samples") or []
                    ]:
                        a, cid = cite_answer(raw)
                        if (
                            a is not None
                            and gold
                            and cite_norm(a) == gold
                            and cid in pos
                            and cid != int(good_c["chunk_id"])
                        ):
                            pick = (src, a, ctx[pos[cid]])
                            break
                    if pick is None:
                        n["正しい答えで別の資料を選んだ答えが無い"] += 1
                        continue
                    src, a, bad_c = pick
                    n["候補"] += 1
                    use, why = rule(man["data_id"], r["q_id"], bad_c, gold)
                    n[why] += 1
                    if not use:
                        continue
                    if (man["data_id"], r["q_id"]) in made:
                        n["同じ問いの D の組が先の保存先にある（使わない）"] += 1
                        continue
                    made.add((man["data_id"], r["q_id"]))
                    out.append(
                        {
                            "q_id": f"{r['q_id']}#cite:{tag}",
                            "cite_of": r["q_id"],
                            "source": r["source"],
                            "question": r["question"],
                            "gold": r["gold"],
                            "contexts": ctx,
                            "gold_rank": r["gold_rank"],
                            "chosen": json.dumps(
                                {"answer": a, "chunk_id": good_c["chunk_id"]}, ensure_ascii=False
                            ),
                            "rejected": json.dumps(
                                {"answer": a, "chunk_id": bad_c["chunk_id"]}, ensure_ascii=False
                            ),
                            "chosen_from": "cite",
                            "cite_from": src,
                            "cite_why": why,
                            "cite_rank": pos[int(bad_c["chunk_id"])],
                            "cite_title": bad_c["title"],
                            "sample_tag": f"{tag}#cite",
                            "data_id": man["data_id"],
                        }
                    )
        print(f"  {tag}: {dict(n)} → 作った {sum(r['sample_tag'] == f'{tag}#cite' for r in out)}")
        if CITE_MIRROR:
            print(
                f"  {tag}（逆向き）: {dict(n1)} → 候補 {sum(r['sample_tag'] == f'{tag}#cite1' for r in out)}"
            )
    print(f"  合計 {len(out)} / 保存先ごと {dict(Counter(r['sample_tag'] for r in out))}")
    return out


rows = load_rows()


def norm_match(s):  # sft_data と同じ（NFKC と空白の除去）
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


if FILTER_SOURCE_IN_CONTEXT:
    META = {}  # (SFT_DATA_ID, q_id) → 問いの元データの記録（src_id・src_title）
    for _did in sorted({m["data_id"] for m in MANIFESTS + CITE_ONLY_MANIFESTS}):
        need_path(
            f"{WORK_DIR}/sft/{_did}", "dir", "問いの元データの記録", expect=("shard_*.jsonl",)
        )
        for p in sorted(glob.glob(f"{WORK_DIR}/sft/{_did}/shard_*.jsonl")):
            with open(p, encoding="utf-8") as f:
                for r in map(json.loads, f):
                    META[(_did, r["q_id"])] = r
    TITLES = {}
    for src, urls in SQUAD_URLS.items():
        for url in urls:
            with urllib.request.urlopen(url) as resp:
                for art in json.load(resp)["data"]:
                    for para in art["paragraphs"]:
                        for qa in para["qas"]:
                            TITLES[(src, str(qa["id"]))] = art["title"]

    # D の組は Y の記事名（META の src_title）を使うので、ここで作る（元の記事の確かめは、ふつうの組と同じく下で掛ける）
    if CITE_TAGS:
        rows += cite_rows()

    def answerable(r):
        # 比較の問い（syn_cmp）は sft_data が「2 人の先頭チャンクが両方資料にある」問いだけを残している
        if r["source"] in ("jemhopqa", "syn_cmp"):
            return True
        if r["sample_tag"] in DATE_TAGS:
            # 年月日の組（dt1-m2b）: 正解の字（括弧なし「1992年8月20日」）は本文にそのまま無い。sft_data dt1 と同じ探す字
            # （date1・date2 = 本文での元の字 raw_date、year1 = 正解「1992年」）が、答えの記事の資料にあるかで見る
            m = META[(r["data_id"], r["q_id"])]
            title = norm_match(m.get("src_title"))
            want = norm_match(r["gold"] if r["m2"]["kind"] == "year1" else r["m2"]["raw_date"])
            return bool(title) and any(
                norm_match(c["title"]) == title and want in norm_match(c["text"])
                for c in r["contexts"]
            )
        m = META[(r["data_id"], r.get("cite_of", r["q_id"]))]  # D の組は元の問いの記録で見る
        title = norm_match(m.get("src_title") or TITLES.get((r["source"], str(m["src_id"]))))
        gold = norm_match(r["gold"])
        return bool(title) and any(
            norm_match(c["title"]) == title and gold in norm_match(c["text"]) for c in r["contexts"]
        )

    before = Counter(r["source"] for r in rows)
    rows = [r for r in rows if answerable(r)]
    after = Counter(r["source"] for r in rows)
    print(
        "元の記事が資料にある組だけ使う（前 → 後）:",
        {s: f"{before[s]} → {after[s]}" for s in before},
    )

if CITE_MIRROR:
    # 逆向きの組を、前向きの組（<保存先>#cite）と同じ数まで使う（どちらも元の記事の確かめの後の数。2026-11-22）。
    # 取る順 = SFT_DATA_ID:q_id（元の問い）の sha1 の小さい順（乱数は使わない = 実行のたびに同じ）。候補が足りなければあるだけ使う
    import hashlib

    _n_fw = sum(r.get("chosen_from") == "cite" for r in rows)
    _mc = [r for r in rows if r.get("chosen_from") == "cite1"]
    _take = {
        (r["data_id"], r["q_id"])
        for r in sorted(
            _mc,
            key=lambda r: hashlib.sha1(f"{r['data_id']}:{r['cite_of']}".encode()).hexdigest(),
        )[:_n_fw]
    }
    rows = [
        r for r in rows if r.get("chosen_from") != "cite1" or (r["data_id"], r["q_id"]) in _take
    ]
    _mu = [r for r in rows if r.get("chosen_from") == "cite1"]
    print(
        f"逆向きの組（元の記事の確かめの後）: 候補 {len(_mc)} → 前向きの組の数 {_n_fw} まで → 使う {len(_mu)}"
        + ("（候補が前向きの数に足りない。あるだけ使う）" if len(_mc) < _n_fw else ""),
        "/ 保存先ごと（候補 → 使う）:",
        {
            t: f"{c} → {sum(r['sample_tag'] == t for r in _mu)}"
            for t, c in Counter(r["sample_tag"] for r in _mc).items()
        },
    )
    for r in random.Random(SEED).sample(_mu, min(3, len(_mu))):
        print(
            f"  - [{r['sample_tag']}] {r['question']} 正解 {r['gold']!r} / 良い側 1 位「{r['contexts'][0]['title']}」"
            f" / 悪い側 2 位「{r['cite_title']}」"
        )

if CITE_TAGS:
    # D の組のまとめ（元の記事の確かめの後）: 悪い側の資料の種類・順位、答えの資料の順位、悪い答えの出どころ、正解と字面が違った数、例
    _cr = [r for r in rows if r.get("chosen_from") == "cite"]
    _meta = globals().get("META", {})

    def cite_kind(r):
        bad, ans = norm_match(r["cite_title"]), norm_match(r["contexts"][r["gold_rank"]]["title"])
        if bad == ans:
            return "同じ記事の別のチャンク"
        m = _meta.get((r["data_id"], r["cite_of"])) or {}
        if bad == norm_match(m.get("bridge_title") or ""):
            return "別の記事（たどる側の記事 X）"
        return "別の記事（X でない）" if m else "別の記事（X か分からない）"

    print(
        f"D の組（元の記事の確かめの後）: {len(_cr)}",
        dict(Counter(r["sample_tag"] for r in _cr)),
        "/ 悪い側の資料:",
        dict(Counter(cite_kind(r) for r in _cr)),
    )
    print(
        "  答えの資料の順位（1 = 1 位）:",
        dict(sorted(Counter(r["gold_rank"] + 1 for r in _cr).items())),
        "/ 悪い側の資料の順位:",
        dict(sorted(Counter(r["cite_rank"] + 1 for r in _cr).items())),
    )
    print(
        "  悪い答えの出どころ:",
        dict(Counter(r["cite_from"] for r in _cr)),
        "/ 答えの文字列が正解と字面が違う（norm では一致）:",
        sum(json.loads(r["chosen"])["answer"] != r["gold"] for r in _cr),
    )
    for r in random.Random(SEED).sample(_cr, min(5, len(_cr))):
        print(
            f"  - [{r['sample_tag']}] {r['question']} 正解 {r['gold']!r} / 良い側 {r['gold_rank'] + 1} 位"
            f" / 悪い側 {r['cite_rank'] + 1} 位「{r['cite_title']}」（{cite_kind(r)}）"
        )


def balance_side(r):
    # 良い答えの向き: はい・いいえの問いは正解そのもの、名前の問いは答えの人が問いに出てくる何番目か
    c = r["cmp"]
    return r["gold"] if c["form"] == "yn" else f"{c['answer_idx'] + 1} 人目"


if BALANCE_TAGS:
    _keep = [r for r in rows if r["sample_tag"] not in BALANCE_TAGS]
    _groups = {}
    for r in sorted((r for r in rows if r["sample_tag"] in BALANCE_TAGS), key=lambda r: r["q_id"]):
        _groups.setdefault(r["cmp"]["kind"], {}).setdefault(balance_side(r), []).append(r)
    _bal = []
    print("種類ごとに良い答えの向きをそろえる（前 → 後）:")
    for _kind in sorted(_groups):
        _sides = _groups[_kind]
        # 向きが 1 つしか無い種類はそろえられないので使わない
        _n = min(len(v) for v in _sides.values()) if len(_sides) >= 2 else 0
        for _side in sorted(_sides):
            _xs = list(_sides[_side])
            random.Random(f"{SEED}:{_kind}:{_side}").shuffle(_xs)
            _bal += _xs[:_n]
        print(f"  {_kind}: { {k: len(v) for k, v in sorted(_sides.items())} } → 各 {_n}")
    print(
        f"{sorted(BALANCE_TAGS)} の組 {sum(len(v) for g in _groups.values() for v in g.values())} → {len(_bal)}"
        f"（向き {dict(Counter(balance_side(r) for r in _bal))}）"
    )
    rows = _keep + _bal
    print("保存先ごとの組（そろえた後）:", dict(Counter(r["sample_tag"] for r in rows)))


def thin_quota(sizes, n):
    # まとまりごとの数 sizes（{名前: 数}）を、合計 n まで割合どおりに減らした数（端数は大きい順に 1 ずつ足す。同じ大きさなら名前の順）
    total = sum(sizes.values())
    if total <= n:
        return dict(sizes)
    exact = {k: v * n / total for k, v in sizes.items()}
    quota = {k: int(x) for k, x in exact.items()}
    for k in sorted(sizes, key=lambda k: (-(exact[k] - quota[k]), k))[: n - sum(quota.values())]:
        quota[k] += 1
    return quota


def thin_keep(rows, thin, ref, keep_kinds):
    # THIN_KEEP（2026-11-27、t1-g1 の jn2-g1）: はい・いいえの組（jn の kind・side がある組）を、ref の組の数まで使う。
    # 種類が keep_kinds の組を先に全部残し（それだけで枠を超えるなら、その中も向きごとに同じ数・割合どおり）、残りの枠を、
    # ほかの種類に はい・いいえ 同じ数ずつ、種類ごとのそろえた数の割合で割り振る（端数は大きい順。中は q_id の順に並べてから決まった乱数で混ぜる）
    n_ref = sum(r["sample_tag"] == ref for r in rows)
    by = {}
    for r in sorted((r for r in rows if r["sample_tag"] == thin), key=lambda r: r["q_id"]):
        by.setdefault(r["jn"]["kind"], {}).setdefault(r["jn"]["side"], []).append(r)
    for k, sides in by.items():
        for s, xs in sides.items():
            random.Random(f"{SEED}:{thin}:{k}:{s}").shuffle(xs)
    even = {k: min(len(v.get(s, [])) for s in ("はい", "いいえ")) for k, v in by.items()}
    q_keep = thin_quota({k: v for k, v in even.items() if k in keep_kinds}, n_ref // 2)
    q_rest = thin_quota(
        {k: v for k, v in even.items() if k not in keep_kinds},
        max(0, n_ref // 2 - sum(q_keep.values())),
    )
    quota = {**q_keep, **q_rest}
    kept = {
        r["q_id"]
        for k, v in by.items()
        for s in ("はい", "いいえ")
        for r in v.get(s, [])[: quota.get(k, 0)]
    }
    print(
        f"{thin} の組 {sum(len(x) for v in by.values() for x in v.values())} → {ref} の組の数 {n_ref} まで使う → {len(kept)}"
        f"（種類 {sorted(keep_kinds)} を先に全部残し、残りは はい・いいえ 同じ数ずつ）/ 種類ごとの、そろえた数 → 使う数（各向き）:",
        {k: f"{even[k]} → {quota.get(k, 0)}" for k in sorted(by)},
    )
    return [r for r in rows if r["sample_tag"] != thin or r["q_id"] in kept]


for _thin, _ref in THIN_TAGS:
    if _thin in THIN_KEEP:  # t1-g1 の jn2-g1（2026-11-27）。ほかのタグは下のこれまでの決め方
        rows = thin_keep(rows, _thin, _ref, THIN_KEEP[_thin])
        continue
    # q2wprd-m2b: 年月日の組（dt1-m2b）を、2 段の組（q2wp-m2b）の数まで使う（どちらも元の記事の確かめの後の数）。
    # q2wcrhd-m2b: 年月日の組（dt1-m2b）と 1 段の組（q3hc-m2b）を、それぞれ 2 段の組（q2wc-m2b）の数まで使う。
    # 種類 × 書き方のまとまりの割合を保つ（上の THIN_TAGS の説明。書き方の無い組は種類だけ）
    _n_ref = sum(r["sample_tag"] == _ref for r in rows)
    _groups = {}
    for r in sorted((r for r in rows if r["sample_tag"] == _thin), key=lambda r: r["q_id"]):
        _groups.setdefault((r["m2"]["kind"], r["m2"].get("date_style")), []).append(r)
    _quota = thin_quota({k: len(v) for k, v in _groups.items()}, _n_ref)
    _kept = set()
    for _k in sorted(_groups, key=lambda k: (k[0], k[1] or "")):
        _xs = list(_groups[_k])
        random.Random(f"{SEED}:{_k[0]}:{_k[1]}").shuffle(_xs)
        _kept |= {r["q_id"] for r in _xs[: _quota[_k]]}
    rows = [r for r in rows if r["sample_tag"] != _thin or r["q_id"] in _kept]
    print(
        f"{_thin} の組 {sum(len(v) for v in _groups.values())} → {_ref} の組の数 {_n_ref} まで使う → {len(_kept)}"
        " / 種類・書き方ごと（前 → 後）:",
        {
            "・".join(x for x in k if x is not None): f"{len(_groups[k])} → {_quota[k]}"
            for k in sorted(_groups, key=lambda k: (k[0], k[1] or ""))
        },
    )

if CAP_TAG:
    _other = [r for r in rows if r["sample_tag"] != CAP_TAG]
    _cap = sorted((r for r in rows if r["sample_tag"] == CAP_TAG), key=lambda r: r["q_id"])
    random.Random(SEED).shuffle(_cap)
    _n_other = sum(r["sample_tag"] not in CAP_NOT_COUNTED for r in _other)
    print(
        f"{CAP_TAG} の組 {len(_cap)} → ほかの組の数 {_n_other} まで使う"
        + (f"（{sorted(CAP_NOT_COUNTED)} の組は数えない）" if CAP_NOT_COUNTED else "")
    )
    rows = _other + _cap[:_n_other]
    print("保存先ごとの組（上限の後）:", dict(Counter(r["sample_tag"] for r in rows)))


def build(r):
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": answer_prompt(r["question"], r["contexts"])}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    c_ids = tok(r["chosen"] + END, add_special_tokens=False)["input_ids"]
    r_ids = tok(r["rejected"] + END, add_special_tokens=False)["input_ids"]
    return {
        # q_id は sft_data の SFT_DATA_ID ごとに 0 から振り直される → 保存先を合わせるときは SFT_DATA_ID を付けて区別する
        # （参照モデルの対数尤度 REF をこの名前で持つ。2026-11-16 までは q_id だけで、別の保存先の同じ番号の組が上書きしえた）
        "q_id": f"{r['data_id']}:{r['q_id']}",
        "tag": r["sample_tag"],
        "source": r["source"],
        "prompt": p_ids,
        "chosen": c_ids,
        "rejected": r_ids,
    }


t0 = time.time()
if DROP_SOURCES and any(
    r["source"] in DROP_SOURCES for r in rows
):  # g1-v1: 念のため学習の組にする直前にもう一度
    raise RuntimeError(f"除くと決めた source {sorted(DROP_SOURCES)} の組が残っている")
PAIRS = [build(r) for r in rows]
if len({e["q_id"] for e in PAIRS}) != len(PAIRS):
    raise RuntimeError("組の名前（SFT_DATA_ID:q_id）が重なっている")
n_long = sum(len(e["prompt"]) + max(len(e["chosen"]), len(e["rejected"])) > MAX_LEN for e in PAIRS)
PAIRS = [
    e for e in PAIRS if len(e["prompt"]) + max(len(e["chosen"]), len(e["rejected"])) <= MAX_LEN
]
if CITE_TAGS:  # D の線（結果を見る前に決めた）: 確かめ（元の記事・長さ）の後に残る D の組が CITE_MIN_PAIRS に届かなければ止まる
    # q24rc-m2b: 線は前向きの組（#cite）の数に当てる。逆向きの組（#cite1）は数を表示するだけ
    _n_cite = sum(e["tag"].endswith("#cite") for e in PAIRS)
    print(
        f"D の組（長さの確かめの後）: {_n_cite}（決めた線 {CITE_MIN_PAIRS} 以上）"
        + (
            f" / 逆向きの組 {sum(e['tag'].endswith('#cite1') for e in PAIRS)}"
            if CITE_MIRROR
            else ""
        )
    )
    if _n_cite < CITE_MIN_PAIRS:
        raise RuntimeError(f"D の組が {_n_cite} で線 {CITE_MIN_PAIRS} に届かない。相談する")
if N_VAL is None:
    # q24rc-m2b: 検証の数と検証・保存の間隔を、組の実数 T（元の記事・長さの確かめの後）から決める（上の N_VAL の説明。q24r-m2b と同じ決め方）。
    # 混ぜる前の数だけで決まるので、同じ組からは同じ値（チェックポイントから再開しても同じ）
    _T = len(PAIRS)
    N_VAL = 15 * round(_T * 30 / 219 / 15)
    EVAL_EVERY = SAVE_EVERY = (_T - N_VAL) // GRAD_ACCUM
    print(
        f"検証の数と間隔（組の実数から計算）: 組 {_T} → N_VAL = 15 × round({_T} × 30 / 219 / 15) = {N_VAL}"
        f" / 学習 {_T - N_VAL} → 1 エポック {EVAL_EVERY} 更新 × {EPOCHS} エポック = {EVAL_EVERY * EPOCHS} 更新"
        f" / 検証・保存は {EVAL_EVERY} 更新ごと（と最後の更新）"
    )
if EPOCHS is None:
    # q2wprd-m2b: エポックを組の実数 T（元の記事・長さの確かめの後）から決める（上の EPOCHS の説明）。同じ組からは同じ値
    _U = (len(PAIRS) - N_VAL) // GRAD_ACCUM
    EPOCHS = min(range(1, 100), key=lambda e: (abs(e * _U - TARGET_STEPS), e))
    print(
        f"エポック（組の実数から決めた）: 組 {len(PAIRS)} → 学習 {len(PAIRS) - N_VAL} → 1 エポック {_U} 更新"
        f" → 更新の数が {TARGET_STEPS} にいちばん近いのは {EPOCHS} エポック（{_U * EPOCHS} 更新の見込み）"
    )
    if EPOCHS_ASK_ABOVE is not None and EPOCHS > EPOCHS_ASK_ABOVE:
        print(
            f"  注意: エポック {EPOCHS} が {EPOCHS_ASK_ABOVE} を超える（1 組を見る回数が多い）。学習の前に相談する"
            "（このまま進めると、この値で学習する）"
        )
random.Random(SEED).shuffle(PAIRS)
VAL, TRAIN = PAIRS[:N_VAL], PAIRS[N_VAL:]
from collections import Counter

print(
    f"組 {len(rows)} → 長すぎて除く {n_long} → 学習 {len(TRAIN)} / 検証 {len(VAL)}（{time.time() - t0:.0f} s）",
    dict(Counter(e["source"] for e in TRAIN)),
)
TOTAL_STEPS = MAX_STEPS or (len(TRAIN) // GRAD_ACCUM) * EPOCHS
print("更新ステップ数:", TOTAL_STEPS)

# %% [markdown]
# ## モデルを読み、LoRA を付け、参照モデルの対数尤度を先に計算する

# %%
# [dpo3.1 model]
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
model = get_peft_model(
    base,
    LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET,
        bias="none",
    ),
)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()
LORA_MODULES = sorted(
    {n.split(".lora_A")[0] for n, _ in model.named_parameters() if ".lora_A." in n}
)


def seq_logp(m, prompt, target):
    # 答え部分（target）のトークンの対数尤度の和。語彙が大きいので末尾の位置だけロジットを作る
    ids = torch.tensor([prompt + target], device=DEV)
    T = len(target)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = m(input_ids=ids, logits_to_keep=T + 1).logits[0, :-1].float()
    return torch.log_softmax(logits, -1).gather(1, ids[0, -T:, None]).sum()


REF_PATH = os.path.join(CKPT_DIR, "ref_logps.json")
REF = json.load(open(REF_PATH)) if os.path.isfile(REF_PATH) else {}
todo = [e for e in PAIRS if e["q_id"] not in REF]
if todo:
    t0 = time.time()
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for i, e in enumerate(todo):
            REF[e["q_id"]] = [
                seq_logp(model, e["prompt"], e["chosen"]).item(),
                seq_logp(model, e["prompt"], e["rejected"]).item(),
            ]
            if (i + 1) % 500 == 0:
                json.dump(REF, open(REF_PATH, "w"))
                print(f"参照モデル: {i + 1}/{len(todo)}（{time.time() - t0:.0f} s）", flush=True)
    json.dump(REF, open(REF_PATH, "w"))
    model.train()
print("参照モデルの対数尤度:", len(REF), "組")
# 学習前のモデルが、良い答えの方に高い確率を付けている組の割合（保存先ごと。記録だけ）。根拠の組は前向き（#cite）、次に逆向き（#cite1。q24rc-m2b だけ）
for _tag in SAMPLE_TAGS + [
    f"{t}#{k}" for k in ("cite", "cite1") for t in sorted(CITE_TAGS) + list(CITE_ONLY_TAGS)
]:
    _d = [REF[e["q_id"]][0] - REF[e["q_id"]][1] for e in PAIRS if e["tag"] == _tag]
    if _d:
        print(
            f"  学習前 {_tag}: 良い答えの方が確率が高い {sum(x > 0 for x in _d)} / {len(_d)}"
            f"（対数尤度の差の平均 {sum(_d) / len(_d):+.2f}）"
        )


def abs_table(when, logp, line=None):
    # ABS_TAGS（2026-11-27、jn1-q2wprd）: 検証の組のうち、良い答えの方が悪い答えより対数確率が高い組の割合（logp = SFT_DATA_ID:q_id → (良い, 悪い)。
    # 参照との差でなく、そのモデルでの絶対の比べ方）を、保存先ごとに、全部と正解ごとに出す。line があれば、全部の割合が line に届かないときに注意を出す（止めない）
    gold = {f"{r['data_id']}:{r['q_id']}": r["gold"] for r in rows if r["sample_tag"] in ABS_TAGS}
    # ABS_BY_RANK（r4-jn4 の r4s-jn4）: 答えの資料の順位（0 = 1 位）
    grank = {
        f"{r['data_id']}:{r['q_id']}": r.get("gold_rank")
        for r in rows
        if r["sample_tag"] in ABS_BY_RANK
    }
    for tag in sorted(ABS_TAGS):
        # 保存先ごとの線（ABS_LINE_BY_TAG。無い保存先は line のまま = これまでと同じ）。学習前（line = None）は線を出さない
        t_line = ABS_LINE_BY_TAG.get(tag, line) if line is not None else None
        v = [e for e in VAL if e["tag"] == tag and e["q_id"] in logp]

        def rate(xs):
            return sum(logp[e["q_id"]][0] > logp[e["q_id"]][1] for e in xs), len(xs)

        k, n = rate(v)
        by = []
        if tag in ABS_BY_RANK:
            for lab, lo, hi in (("答えの資料 1 位", 0, 0), ("2 位", 1, 1), ("3 位以下", 2, 99)):
                kg, ng = rate([e for e in v if lo <= (grank.get(e["q_id"]) or 0) <= hi])
                by.append(f"{lab} {kg} / {ng}（{kg / max(ng, 1):.3f}）")
        else:
            for g in sorted({gold.get(e["q_id"]) for e in v}, key=str):
                kg, ng = rate([e for e in v if gold.get(e["q_id"]) == g])
                by.append(f"正解 {g} {kg} / {ng}（{kg / max(ng, 1):.3f}）")
        print(
            f"{when}の検証・絶対の比べ方（{n} 組、{tag} の組だけ）: 良い答えの方が悪い答えより対数確率が高い {k} / {n}（{k / max(n, 1):.3f}）"
            + (" / " + "・".join(by) if by else "")
            + (f" / 決めた線 {t_line} 以上" if t_line is not None else "")
        )
        if t_line is not None and (not n or k / n < t_line):
            print(
                f"  注意: {tag} の組で、良い答えの方が対数確率が高い割合が決めた線 {t_line} に届かない（検証に組が無いときも）。本番に出す前に相談する"
            )


if ABS_TAGS:  # 学習前 = 参照モデル（= 元のモデル）の値
    abs_table("学習前", {e["q_id"]: REF[e["q_id"]] for e in VAL if e["tag"] in ABS_TAGS})


def pair_loss(m, e):
    pc = seq_logp(m, e["prompt"], e["chosen"])
    pr = seq_logp(m, e["prompt"], e["rejected"])
    rc, rr = REF[e["q_id"]]
    margin = BETA * ((pc - rc) - (pr - rr))
    loss = -F.logsigmoid(margin) + RPO_ALPHA * (-pc / len(e["chosen"]))
    return loss, margin.item(), (pc - rc).item(), (pr - rr).item()


@torch.no_grad()
def evaluate(m, examples):
    m.eval()
    out = [pair_loss(m, e) for e in examples]
    m.train()
    return {
        "loss": sum(o[0].item() for o in out) / len(out),
        "acc": sum(o[1] > 0 for o in out)
        / len(out),  # 良い答えの方が（参照より）確率が上がった割合
        "margin": sum(o[1] for o in out) / len(out),
        "chosen_shift": sum(o[2] for o in out)
        / len(out),  # 良い答えの対数尤度の変化（下がり続けるなら注意）
        "rejected_shift": sum(o[3] for o in out) / len(out),
    }


@torch.no_grad()
def abs_logps(m, examples):
    # ABS_TAGS の表示用: 組ごとの (良い答えの対数尤度, 悪い答えの対数尤度)（そのモデルでの絶対の値）
    m.eval()
    out = {
        e["q_id"]: (
            seq_logp(m, e["prompt"], e["chosen"]).item(),
            seq_logp(m, e["prompt"], e["rejected"]).item(),
        )
        for e in examples
    }
    m.train()
    return out


# %% [markdown]
# ## 学習

# %%
# [dpo4.1 train]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, math.ceil(TOTAL_STEPS * WARMUP_RATIO), TOTAL_STEPS)
LOG_PATH = os.path.join(CKPT_DIR, "log.jsonl")
STATE_PATH = os.path.join(CKPT_DIR, "state.pt")

step = 0
if os.path.isfile(STATE_PATH):
    st = torch.load(STATE_PATH, map_location=DEV, weights_only=False)
    set_peft_model_state_dict(model, st["lora"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    step = st["step"]
    print(f"チェックポイントから再開: step {step}")
else:
    v0 = evaluate(model, VAL)
    print("学習前の検証:", {k: round(v, 4) for k, v in v0.items()})
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps({"step": 0, "val": v0}) + "\n")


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
t0, START = time.time(), step
while step < TOTAL_STEPS:
    batch = [TRAIN[(step * GRAD_ACCUM + i) % len(TRAIN)] for i in range(GRAD_ACCUM)]
    losses, margins = [], []
    for e in batch:
        loss, margin, _, _ = pair_loss(model, e)
        (loss / GRAD_ACCUM).backward()
        losses.append(loss.item())
        margins.append(margin)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    rec = {
        "step": step,
        "train_loss": sum(losses) / len(losses),
        "train_acc": sum(m > 0 for m in margins) / len(margins),
        "lr": sched.get_last_lr()[0],
    }
    if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
        rec["val"] = evaluate(model, VAL)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if step % SAVE_EVERY == 0 or step == TOTAL_STEPS:
        save_state()
    if step % 5 == 0 or "val" in rec:
        el = time.time() - t0
        print(
            f"step {step}/{TOTAL_STEPS} loss {rec['train_loss']:.4f} acc {rec['train_acc']:.2f}"
            + (
                f" / 検証 { ({k: round(v, 3) for k, v in rec['val'].items()}) }"
                if "val" in rec
                else ""
            )
            + f" / 残り約 {el / max(1, step - START) * (TOTAL_STEPS - step) / 60:.0f} 分",
            flush=True,
        )
print("学習終了")
if (
    SAMPLE_TAG
    in {
        "m2e-m2b",
        "m2f-m2b",
        "q2w-m2b",
        "q2wr-m2b",
        "q2wpr-m2b",
        "c2r-q2wr",
        "q3xr-q2wr",
        "q23r-m2b",
        "q23rd-m2b",
    }
    | _NEXT_TAGS
):  # 決めた線（結果を見る前）
    # q2wr・c2r・q3xr・q23r は、モデルに答えさせたこの回の的の組（LINE_TAG）だけで線を見る（正解から作った組・守る組は margin の出方が違う）
    _lv = [e for e in VAL if e["tag"] == LINE_TAG] if LINE_TAG else VAL
    _fv = evaluate(model, _lv)
    print(
        f"学習後の検証（{len(_lv)} 組{f'、{LINE_TAG} の組だけ' if LINE_TAG else ''}）:",
        {k: round(v, 3) for k, v in _fv.items()},
        f"/ margin の決めた線 {M2E_MIN_MARGIN} 以上",
    )
    if _fv["margin"] < M2E_MIN_MARGIN:
        print(
            "  注意: 検証の margin が決めた線に届かない（学習の動きが小さい）。本番に出す前に相談する"
        )
    if PREV_RUN_MARGIN:  # q23r-m2b-r2: r1 の q3x-m2b の検証の margin 0.926 より上か（表示だけ）
        _pr, _pm = PREV_RUN_MARGIN
        print(
            f"  {LINE_TAG} の検証の margin {_fv['margin']:.3f} が {_pr} の {_pm} より上か: {'はい' if _fv['margin'] > _pm else 'いいえ'}"
        )
# 決めた線（結果を見る前）を保存先ごとに別々に見る（q2wprd-m2b: q2wp-m2b の組と dt1-m2b の組のどちらも M2E_MIN_MARGIN 以上。上の LINE_TAGS）
for _lt in LINE_TAGS:
    _lv = [e for e in VAL if e["tag"] == _lt]
    _fv = evaluate(model, _lv) if _lv else None
    print(
        f"学習後の検証（{len(_lv)} 組、{_lt} の組だけ）:",
        {k: round(v, 3) for k, v in _fv.items()} if _fv else "-",
        f"/ margin の決めた線 {M2E_MIN_MARGIN} 以上",
    )
    if not _fv or _fv["margin"] < M2E_MIN_MARGIN:
        print(
            f"  注意: {_lt} の組の検証の margin が決めた線に届かない（検証に組が無いときも）。本番に出す前に相談する"
        )
# 学習後の、良い答えの方が悪い答えより対数確率が高い割合（ABS_TAGS。jn1-q2wprd: 決めた線 ABS_MIN_RATE 以上。止めない）
if ABS_TAGS:
    abs_table(
        "学習後",
        abs_logps(model, [e for e in VAL if e["tag"] in ABS_TAGS]),
        line=ABS_MIN_RATE,
    )
# 線 (G1)（g1-v1）: 学習後の検証（全部）の acc（良い答えの方が参照より確率が上がった組の割合）が ACC_MIN 以上（止めない）
if ACC_MIN is not None:
    _av = evaluate(model, VAL)
    print(
        f"学習後の検証（{len(VAL)} 組、全部）:",
        {k: round(v, 3) for k, v in _av.items()},
        f"/ 線 (G1) acc {ACC_MIN} 以上",
    )
    if _av["acc"] < ACC_MIN:
        print(f"  注意: 検証の acc が線 (G1) {ACC_MIN} に届かない。次に進む前に相談する")
# D の線（結果を見る前に決めた）: 検証のうち D の組だけで margin を見る（q23rd-m2b・q23rdh-m2b）
if CITE_TAGS and not CITE_MIRROR:
    _cv = [e for e in VAL if e["tag"].endswith("#cite")]
    _fc = evaluate(model, _cv) if _cv else None
    print(
        f"学習後の検証（{len(_cv)} 組、D の組だけ）:",
        {k: round(v, 3) for k, v in _fc.items()} if _fc else "-",
        f"/ margin の決めた線 {M2E_MIN_MARGIN} 以上",
    )
    if not _fc or _fc["margin"] < M2E_MIN_MARGIN:
        print("  注意: D の組の margin が決めた線に届かない。本番に出す前に相談する")
if CITE_TAGS and CITE_MIRROR:
    # q24rc-m2b: 根拠の組には線を置かない（学習後の線は上の q2w-m2b の組だけ。2026-11-22）。前向き・逆向きを保存先をまとめて出す（記録だけ）
    for _k, _lab in (("#cite", "前向き"), ("#cite1", "逆向き")):
        _cv = [e for e in VAL if e["tag"].endswith(_k)]
        print(
            f"学習後の検証（{len(_cv)} 組、根拠の組の{_lab}だけ。記録だけ）:",
            {k: round(v, 3) for k, v in evaluate(model, _cv).items()} if _cv else "-",
        )
# 保存先ごとの検証（記録だけ）。D があるときは 保存先 × ふつう / D で分ける（q24rc-m2b は D を前向き・逆向きに分ける）
if len(SAMPLE_TAGS) > 1:
    for _tag in SAMPLE_TAGS + [
        f"{t}#{k}" for k in ("cite", "cite1") for t in sorted(CITE_TAGS) + list(CITE_ONLY_TAGS)
    ]:
        _v = [e for e in VAL if e["tag"] == _tag]
        if _v:
            _lab = (
                _tag.replace("#cite1", "・D 逆向き").replace(
                    "#cite", "・D 前向き" if CITE_MIRROR else "・D"
                )
                if "#cite" in _tag
                else _tag + ("・ふつう" if CITE_TAGS else "")
            )
            print(
                f"  検証 {_lab}（{len(_v)} 組）:",
                {k: round(v, 3) for k, v in evaluate(model, _v).items()},
            )

# %% [markdown]
# ## 元の回答モデルに足し込んで保存する（sft_train と同じ手順）

# %%
# [dpo5.1 merge]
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
    DELTAS[mod.removeprefix("base_model.model.") + ".weight"] = (B @ A) * scale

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
    raise RuntimeError(f"足し込めた重みが {n_merged} / {len(DELTAS)}")
for p in glob.glob(os.path.join(BASE_DIR, "*")):
    name = os.path.basename(p)
    if os.path.isfile(p) and not name.endswith(".safetensors") and name != "README.md":
        shutil.copy(p, os.path.join(OUT_DIR, name))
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

check = VAL[:20]
lora_eval = evaluate(model, check)
opt = None
model = base = None  # 学習したモデルを解放する
torch.cuda.empty_cache()
merged = AutoModelForImageTextToText.from_pretrained(OUT_DIR, dtype=torch.bfloat16).to(DEV)
merged_eval = evaluate(merged, check)
print("検証（20 組）: LoRA 付き", lora_eval, "/ 足し込み後", merged_eval)
# 足し込み後 = 本番で使う重み（bf16 に丸めて保存したもの）。LoRA 付きの margin との差が 1 割を超えたら止める。
# 2026-11-20 に 5% → 10% に広げた: c2r-q2wr-r1 で 2.441 → 2.288（6.3%）になって止まった。良い答えを上げる側は 4.16 → 4.23 で同じ、
# ずれは悪い答えを下げる側（−20.2 → −18.6）だけ = 学習で足した小さい値を bf16 に丸めた誤差が、強く下げた答えの確率に出る
# （前回 q2wr は −13.3 で 5% に収まった）。倍率の間違いや層の抜けなら margin は半分や 0 近くまで変わるので、1 割で見分けられる
#
# 2026-11-28 に確かめの形を替えた（ユーザーの決定。ダイアログ「確かめを直してやり直す」）: jn1-q2wprd-r1 で margin が 2.290 → 2.016（11.9%）
# になって止まった。良い答えを上げる側は 10.506 → 10.494 で同じ、acc は 1.0 のまま、ずれは悪い答えを下げる側（−12.39 → −9.67）だけ =
# 上と同じ丸めの誤差が、はい・いいえを強く下げた分だけ大きく出た。倍率の間違いや層の抜けなら、良い答えを上げる側も acc も一緒に
# 変わり、margin は半分近くまで変わる。そこで 3 つに分けて見て、どれか 1 つでも外れたら止める:
#   (1) margin の差が LoRA 付きの 25% 以内  (2) 良い答えを上げる側（chosen_shift）の差が LoRA 付きの 1 割以内  (3) acc が同じ
# 足し込み後のモデルの良し悪しは、このあとの評価の線（人の問い・合成の問い）でそのまま見る
# --- merge check begin ---
MERGE_MAX_MARGIN, MERGE_MAX_CHOSEN = 0.25, 0.10


def merge_check(lora_eval, merged_eval):
    # 返り値 = (止める理由のリスト, 表示の文)。割合の分母は LoRA 付きの値の大きさ（1.0 より小さいときは 1.0）
    gap_m = abs(merged_eval["margin"] - lora_eval["margin"])
    rel_m = gap_m / max(1.0, abs(lora_eval["margin"]))
    gap_c = abs(merged_eval["chosen_shift"] - lora_eval["chosen_shift"])
    rel_c = gap_c / max(1.0, abs(lora_eval["chosen_shift"]))
    gap_a = abs(merged_eval["acc"] - lora_eval["acc"])
    why = []
    if rel_m > MERGE_MAX_MARGIN:
        why.append("margin")
    if rel_c > MERGE_MAX_CHOSEN:
        why.append("良い答えを上げる側")
    if gap_a > 1e-9:
        why.append("acc")
    msg = (
        f"足し込みのずれ: margin の差 {gap_m:.3f}（LoRA 付きの {rel_m:.1%}。{MERGE_MAX_MARGIN:.0%} を超えたら止まる）"
        f" / 良い答えを上げる側の差 {gap_c:.3f}（{rel_c:.1%}。{MERGE_MAX_CHOSEN:.0%} を超えたら止まる）"
        f" / acc の差 {gap_a:.3f}（同じでなければ止まる）"
    )
    return why, msg


# --- merge check end ---
_merge_why, _merge_msg = merge_check(lora_eval, merged_eval)
print(_merge_msg)
if _merge_why:
    raise RuntimeError(
        f"足し込み後の値がずれている（{'・'.join(_merge_why)}）。マージの手順を確認すること"
    )

# %% [markdown]
# ## Hugging Face に置く

# %%
# [dpo6.1 push]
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
if SAMPLE_TAG == "c2r-q2wr":
    _n_tag = Counter(e["tag"] for e in PAIRS)
    DATA_CARD = (
        "- 学習データ: (1) 運営配布の日本語 Wikipedia チャンクの記事の書き出し（人物の生年・没年・出身の都道府県・血液型・身長・職業）から機械的に作った比較の問い"
        "（「A と B では、どちらが先に生まれましたか」「A は B より身長が高いですか」など 14 種類）に配布チャンクからの検索結果を付け、"
        f"元のモデルに 1 問 {SAMPLE_MANIFEST['n_samples']} 通り\n  （温度 {SAMPLE_MANIFEST['temperature']}）と温度 0 で答えさせ、"
        "正解と合うかで機械的に良い答え・悪い答えに分けた組（良い答えは正解と根拠の資料に統一し、問いの種類ごとに良い答えの向きが同じ数になるよう乱数で減らした）"
        f" {_n_tag['c2-q2wr']} 組。"
        "(2) 配布チャンクの記事の書き出しから機械的に作った 1 段の問い「X は何年生まれですか」で、検索結果の 1 位にある正解と答えの資料を良い答え、"
        f"2 位以下にある別の人の同じ種類の値を悪い答えにした組（モデルに答えさせずに作った）{_n_tag['m2r-dpo3r2']} 組。"
        "(3) 配布チャンクから、記事 X の本文に記事 Y の名前が出てくる組を機械的に選び、問いの書き手（Qwen/Qwen3.5-0.8B を JSQuAD・JaQuAD の問いで追加学習した自作のモデル）に"
        "1 段の問いを書かせて機械的につないだ 2 段の問い（機械的な規則と回答モデルの答えでふるったもの）を、元のモデルの 1 つ前のモデルに答えさせて"
        f"同じやり方で分けた組 {_n_tag['q2w-m2b']} 組。合わせて {len(PAIRS)} 組"
    )
    ATTRIBUTION = """- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換と、自作の問いの書き手による問いの生成）
- 問いの書き手の学習データ: JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0 / JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD , CC BY-SA 3.0 Unported"""
elif SAMPLE_TAG == "jn1-q2wprd":
    # jn1-q2wprd（2026-11-27）: はい・いいえの判断の組だけ（数と、正解ごとの数で書く）
    _ids = {e["q_id"] for e in PAIRS}
    _gold_n = Counter(r["gold"] for r in rows if f"{r['data_id']}:{r['q_id']}" in _ids)
    DATA_CARD = (
        "- 学習データ: 運営配布の日本語 Wikipedia チャンクの人物の記事の書き出し（生年・没年・出身の都道府県・血液型・身長・職業）から機械的に作った"
        "比較の問いのうち、はい・いいえ で答える問い（「A は B より身長が高いですか」「A と B は同じ年に生まれましたか」など）に、"
        "配布チャンクからの検索結果（問いに出てくる 2 人の記事が見つかれば、そのチャンクを 1・2 位に置く並び）を付け、"
        "比べる 2 人の先頭チャンクが両方検索結果にある問いを使った。良い答え = 正解（はい / いいえ）+ 根拠の資料（2 人の先頭チャンクのうち上位のもの）、"
        "悪い答え = 逆の答え + 同じ資料（判断だけが違う組）。モデルにも LLM にも答えさせず、規則で作った。"
        f"比較の種類ごとに はい と いいえ を同じ数にそろえた組 {len(PAIRS)} 組（正解 はい {_gold_n['はい']}・いいえ {_gold_n['いいえ']}）"
    )
    ATTRIBUTION = "- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換）"
elif SAMPLE_TAG == "jn3-q2wprd":
    # jn3-q2wprd（2026-11-28）: はい・いいえの判断の組 + 元のモデル q2wprd を作った 3 つの組（どれも数で書く。はい・いいえは正解ごとの数も）
    _n_tag = Counter(e["tag"] for e in PAIRS)
    _ids = {e["q_id"] for e in PAIRS}
    _gold_n = Counter(
        r["gold"]
        for r in rows
        if r["sample_tag"] == "jn1-q2wprd" and f"{r['data_id']}:{r['q_id']}" in _ids
    )
    _prev = OTHER_BASE_TAGS["q2wp-m2b"]
    DATA_CARD = (
        "- 学習データ（どれも機械的に作った組）:\n"
        f"  (1) はい・いいえの判断の組 {_n_tag['jn1-q2wprd']} 組（正解 はい {_gold_n['はい']}・いいえ {_gold_n['いいえ']}）: 運営配布の日本語 Wikipedia チャンクの"
        "人物の記事の書き出し（生年・没年・出身の都道府県・血液型・身長・職業）から機械的に作った比較の問いのうち、はい・いいえ で答える問いに、"
        "配布チャンクからの検索結果（問いに出てくる 2 人の記事が見つかれば、そのチャンクを 1・2 位に置く並び）を付け、比べる 2 人の先頭チャンクが"
        "両方検索結果にある問いを使った。良い答え = 正解（はい / いいえ）+ 根拠の資料（2 人の先頭チャンクのうち上位のもの）、悪い答え = 逆の答え + 同じ資料"
        "（モデルにも LLM にも答えさせず、規則で作った。比較の種類ごとに はい と いいえ を同じ数にそろえた）\n"
        f"  (2) 書き手の 2 段の問いの組 {_n_tag['q2wp-m2b']} 組: 配布チャンクから、記事 X の本文に記事 Y の名前が出てくる組を機械的に選び、"
        "問いの書き手（Qwen/Qwen3.5-0.8B を JSQuAD・JaQuAD の問いで追加学習した自作のモデル）に 1 段の問いを書かせて機械的につないだ 2 段の問い"
        "（機械的な規則と回答モデルの答えでふるったもの）に配布チャンクからの検索結果（2 つ目の記事を選ぶ役に自作のモデル daisuke-hoshina/qwen3.5-0.8b-rag-bridge"
        "（revision 1813098a8facfc7b7d9ef86884929ec64a17a600）を使った検索 run048 の並び）を付け、途中の記事と答えの資料が検索結果にある問いを使った。"
        f"元のモデルの 1 つ前のモデル（`{_prev['model']}` revision `{_prev['revision']}`）に 1 問 8 通り（温度 1.0）と温度 0 で答えさせ、"
        "正解を含むか（名前の答えは一致するか）で良い答え・悪い答えに分けた組（一度も正しくない問いと、正しい答えが答えの資料以外を根拠にした問いは、"
        "良い答え = 正解と答えの資料）\n"
        f"  (3) 年月日の組 {_n_tag['dt1-m2b']} 組: 配布チャンクの人物の記事の書き出しから機械的に作った年月日の問いで、正解 = 本文の年月日から"
        "元号の括弧を除いた年月日（年を問う問いは年だけ）とし、同じ検索（run048）の結果を付けて (2) と同じモデルに同じやり方で答えさせ、"
        "正解と一致するかで分けた組（年月日を問う問いで年だけ・年月だけの答えは使わない。一度も正しくない問いは良い答え = 正解と答えの資料。"
        "(2) の組の数まで、種類の割合を保って乱数で減らした）\n"
        f"  (4) 1 段の組 {_n_tag['m2r-dpo3r2']} 組: 配布チャンクの記事の書き出しから機械的に作った 1 段の問い「X は何年生まれですか」で、"
        "検索結果の 1 位にある正解と答えの資料を良い答え、2 位以下にある別の人の同じ種類の値を悪い答えにした組（モデルに答えさせずに作った。(2) の組の数まで）\n"
        f"  合わせて {len(PAIRS)} 組"
    )
    ATTRIBUTION = """- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換と、自作の問いの書き手による問いの生成）
- 問いの書き手の学習データ: JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0 / JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD , CC BY-SA 3.0 Unported"""
elif SAMPLE_TAG == "jn4-q2wprd":
    # jn4-q2wprd（2026-11-28）: jn3-q2wprd のカードと同じで、(1) のはい・いいえの組が jn2-g1（JEMHopQA の組を含む。数は t1-g1 と同じ数え方）
    _n_tag = Counter(e["tag"] for e in PAIRS)
    _ids = {e["q_id"] for e in PAIRS}
    _jn = [r for r in rows if r["sample_tag"] == "jn2-g1" and f"{r['data_id']}:{r['q_id']}" in _ids]
    _n_jem = sum(r["source"] == "jemhopqa" for r in _jn)
    _gold_n = Counter(r["gold"] for r in _jn)
    _prev = OTHER_BASE_TAGS["q2wp-m2b"]
    DATA_CARD = (
        "- 学習データ（どれも機械的に作った組）:\n"
        f"  (1) はい・いいえの判断の組 {_n_tag['jn2-g1']} 組（うち JEMHopQA {_n_jem} 組。正解 はい {_gold_n['はい']}・いいえ {_gold_n['いいえ']}）:"
        " 運営配布の日本語 Wikipedia チャンクの人物の記事の書き出し（生年・没年・出身の都道府県・血液型・身長・職業）から機械的に作った比較の問いのうち"
        " はい・いいえ で答える問いと、JEMHopQA の手元評価の問いを 2 つに分けた片方（学習に回す半分）の はい・いいえ の問いに、"
        "配布チャンクからの検索結果（問いに出てくる 2 人の記事が見つかれば、そのチャンクを 1・2 位に置く並び）を付けた。"
        "良い答え = 正解（はい / いいえ）+ 根拠の資料、悪い答え = 逆の答え + 同じ資料"
        "（モデルにも LLM にも答えさせず、規則で作った。種類ごとに はい と いいえ を同じ数にそろえた）\n"
        f"  (2) 書き手の 2 段の問いの組 {_n_tag['q2wp-m2b']} 組: 配布チャンクから、記事 X の本文に記事 Y の名前が出てくる組を機械的に選び、"
        "問いの書き手（Qwen/Qwen3.5-0.8B を JSQuAD・JaQuAD の問いで追加学習した自作のモデル）に 1 段の問いを書かせて機械的につないだ 2 段の問い"
        "（機械的な規則と回答モデルの答えでふるったもの）に配布チャンクからの検索結果（2 つ目の記事を選ぶ役に自作のモデル daisuke-hoshina/qwen3.5-0.8b-rag-bridge"
        "（revision 1813098a8facfc7b7d9ef86884929ec64a17a600）を使った検索 run048 の並び）を付け、途中の記事と答えの資料が検索結果にある問いを使った。"
        f"元のモデルの 1 つ前のモデル（`{_prev['model']}` revision `{_prev['revision']}`）に 1 問 8 通り（温度 1.0）と温度 0 で答えさせ、"
        "正解を含むか（名前の答えは一致するか）で良い答え・悪い答えに分けた組（一度も正しくない問いと、正しい答えが答えの資料以外を根拠にした問いは、"
        "良い答え = 正解と答えの資料）\n"
        f"  (3) 年月日の組 {_n_tag['dt1-m2b']} 組: 配布チャンクの人物の記事の書き出しから機械的に作った年月日の問いで、正解 = 本文の年月日から"
        "元号の括弧を除いた年月日（年を問う問いは年だけ）とし、同じ検索（run048）の結果を付けて (2) と同じモデルに同じやり方で答えさせ、"
        "正解と一致するかで分けた組（年月日を問う問いで年だけ・年月だけの答えは使わない。一度も正しくない問いは良い答え = 正解と答えの資料。"
        "(2) の組の数まで、種類の割合を保って乱数で減らした）\n"
        f"  (4) 1 段の組 {_n_tag['m2r-dpo3r2']} 組: 配布チャンクの記事の書き出しから機械的に作った 1 段の問い「X は何年生まれですか」で、"
        "検索結果の 1 位にある正解と答えの資料を良い答え、2 位以下にある別の人の同じ種類の値を悪い答えにした組（モデルに答えさせずに作った。(2) の組の数まで）\n"
        f"  合わせて {len(PAIRS)} 組"
    )
    ATTRIBUTION = """- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換と、自作の問いの書き手による問いの生成）
- 問いの書き手の学習データ: JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0 / JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD , CC BY-SA 3.0 Unported
- JEMHopQA: Ishii et al., https://github.com/aiishii/JEMHopQA , CC BY-SA 4.0。手元評価に使う問いを 2 つに分けた片方の、はい・いいえ の問いだけを使った。改変あり（上記の機械的な変換）"""
elif SAMPLE_TAG == "r4-jn4":
    # r4-jn4（2026-11-29）: jn4-q2wprd のカードと同じ並びで、2 段の組が r4s-jn4（新しい並びで元のモデル jn4 に答えさせた組）。add のときは q2wp-m2b も
    _n_tag = Counter(e["tag"] for e in PAIRS)
    _ids = {e["q_id"] for e in PAIRS}
    _jn = [r for r in rows if r["sample_tag"] == "jn2-g1" and f"{r['data_id']}:{r['q_id']}" in _ids]
    _n_jem = sum(r["source"] == "jemhopqa" for r in _jn)
    _gold_n = Counter(r["gold"] for r in _jn)
    _prev = OTHER_BASE_TAGS["dt1-m2b"]
    _r4 = (MANIFESTS[SAMPLE_TAGS.index("r4s-jn4")].get("retrieval") or {}).get("reranker") or {}
    _r4_ref = "(2')" if _R4_ADD else "(2)"  # dt1-m2b・m2r の数の基準にした 2 段の組
    _q2 = (
        "配布チャンクから、記事 X の本文に記事 Y の名前が出てくる組を機械的に選び、"
        "問いの書き手（Qwen/Qwen3.5-0.8B を JSQuAD・JaQuAD の問いで追加学習した自作のモデル）に 1 段の問いを書かせて機械的につないだ 2 段の問い"
        "（機械的な規則と回答モデルの答えでふるったもの）"
    )
    DATA_CARD = (
        "- 学習データ（どれも機械的に作った組）:\n"
        f"  (1) はい・いいえの判断の組 {_n_tag['jn2-g1']} 組（うち JEMHopQA {_n_jem} 組。正解 はい {_gold_n['はい']}・いいえ {_gold_n['いいえ']}）:"
        " 運営配布の日本語 Wikipedia チャンクの人物の記事の書き出し（生年・没年・出身の都道府県・血液型・身長・職業）から機械的に作った比較の問いのうち"
        " はい・いいえ で答える問いと、JEMHopQA の手元評価の問いを 2 つに分けた片方（学習に回す半分）の はい・いいえ の問いに、"
        "配布チャンクからの検索結果（問いに出てくる 2 人の記事が見つかれば、そのチャンクを 1・2 位に置く並び）を付けた。"
        "良い答え = 正解（はい / いいえ）+ 根拠の資料、悪い答え = 逆の答え + 同じ資料"
        "（モデルにも LLM にも答えさせず、規則で作った。種類ごとに はい と いいえ を同じ数にそろえた）\n"
        f"  (2) 書き手の 2 段の問いの組 {_n_tag['r4s-jn4']} 組: {_q2}に、配布チャンクからの検索結果（並べ替えに自作のリランカー"
        f" {_r4.get('model')}（revision {_r4.get('revision')}）、2 つ目の記事を選ぶ役に自作のモデル daisuke-hoshina/qwen3.5-0.8b-rag-bridge"
        "（revision 67531783860acf1d90a2d64f7c9b2be6f6c7d4a3）を使った検索の並び）を付け、途中の記事と答えの資料が検索結果にある問いを使った。"
        f"元のモデル（`{MODEL_ID}` revision `{REVISION}`）に 1 問 8 通り（温度 1.0）と温度 0 で答えさせ、"
        "正解を含むか（名前の答えは一致するか）で良い答え・悪い答えに分けた組（一度も正しくない問いと、正しい答えが答えの資料以外を根拠にした問いは、"
        "良い答え = 正解と答えの資料）\n"
        + (
            f"  (2') 同じ書き手の 2 段の問いの組 {_n_tag['q2wp-m2b']} 組: (2) と同じ問いに、2 つ目の記事を選ぶ役に"
            " daisuke-hoshina/qwen3.5-0.8b-rag-bridge（revision 1813098a8facfc7b7d9ef86884929ec64a17a600）を使った検索 run048 の並びを付け、"
            f"元のモデルより前のモデル（`{_prev['model']}` revision `{_prev['revision']}`）に同じやり方で答えさせて分けた組\n"
            if _R4_ADD
            else ""
        )
        + f"  (3) 年月日の組 {_n_tag['dt1-m2b']} 組: 配布チャンクの人物の記事の書き出しから機械的に作った年月日の問いで、正解 = 本文の年月日から"
        "元号の括弧を除いた年月日（年を問う問いは年だけ）とし、検索 run048 の結果を付けて元のモデルより前のモデル"
        f"（`{_prev['model']}` revision `{_prev['revision']}`）に同じやり方で答えさせ、"
        "正解と一致するかで分けた組（年月日を問う問いで年だけ・年月だけの答えは使わない。一度も正しくない問いは良い答え = 正解と答えの資料。"
        f"{_r4_ref} の組の数まで、種類の割合を保って乱数で減らした）\n"
        f"  (4) 1 段の組 {_n_tag['m2r-dpo3r2']} 組: 配布チャンクの記事の書き出しから機械的に作った 1 段の問い「X は何年生まれですか」で、"
        "検索結果の 1 位にある正解と答えの資料を良い答え、2 位以下にある別の人の同じ種類の値を悪い答えにした組"
        f"（モデルに答えさせずに作った。{_r4_ref} の組の数まで）\n"
        f"  合わせて {len(PAIRS)} 組"
    )
    ATTRIBUTION = """- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換と、自作の問いの書き手による問いの生成）
- 問いの書き手の学習データ: JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0 / JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD , CC BY-SA 3.0 Unported
- JEMHopQA: Ishii et al., https://github.com/aiishii/JEMHopQA , CC BY-SA 4.0。手元評価に使う問いを 2 つに分けた片方の、はい・いいえ の問いだけを使った。改変あり（上記の機械的な変換）"""
elif SAMPLE_TAG == "g1-v1":
    # g1-v1（2026-11-27、作り直しの 1 回目）: AutoWikiQA・JSQuAD の組だけ（JEMHopQA の組は除いた。source ごとの数で書く）
    _n_src = Counter(e["source"] for e in PAIRS)
    DATA_CARD = (
        "- 学習データ: AutoWikiQA と JSQuAD（JGLUE）の問いに配布 Wikipedia チャンクからの検索結果を付け、問いの元の記事のチャンクが検索結果にあり"
        "そのチャンクが正解を含む問いに限って、元のモデル（1 段目の SFT モデル）に"
        f" 1 問 {SAMPLE_MANIFEST['n_samples']} 通り\n  （温度 {SAMPLE_MANIFEST['temperature']}）と温度 0 で答えさせた答えを、"
        f"正解との一致で機械的に良い答え・悪い答えに分けた組 {len(PAIRS)} 組（AutoWikiQA {_n_src['awqa']}・JSQuAD {_n_src['jsquad']}）。"
        "JEMHopQA の問いの組は使っていない"
    )
    ATTRIBUTION = """- AutoWikiQA: cl-nagoya, https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa , CC BY-SA 4.0。改変あり（上記の機械的な変換）
- JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0。改変あり
- 検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）"""
elif SAMPLE_TAG == "t1-g1":
    # t1-g1（2026-11-27、作り直しの 2 回目）: 元 = 1 回目のモデル g1。組ごとの数で書く（jn2-g1 は JEMHopQA の数も）
    _n_tag = Counter(e["tag"] for e in PAIRS)
    _ids = {e["q_id"] for e in PAIRS}
    _jn = [r for r in rows if r["sample_tag"] == "jn2-g1" and f"{r['data_id']}:{r['q_id']}" in _ids]
    _n_jem = sum(r["source"] == "jemhopqa" for r in _jn)
    DATA_CARD = (
        "- 元のモデル（1 回目）: 1 段目の SFT モデル daisuke-hoshina/qwen3.5-0.8b-rag-sft（revision 257b8c83f5c0b4d21a5ee65535e7d5a6687fb643）に、"
        "AutoWikiQA・JSQuAD の問いに配布チャンクからの検索結果を付けて答えさせ、正解との一致で機械的に分けた組で DPO したモデル（そのモデルカードを参照）\n"
        "- 学習データ（2 回目。どれも機械的に作った組）:\n"
        "  (1) 書き手の 2 段の問いの組 "
        f"{_n_tag['q2wp-g1']} 組: 運営配布の日本語 Wikipedia チャンクから、記事 X の本文に記事 Y の名前が出てくる組を機械的に選び、"
        "問いの書き手（Qwen/Qwen3.5-0.8B を JSQuAD・JaQuAD の問いで追加学習した自作のモデル）に 1 段の問いを書かせて機械的につないだ 2 段の問いに"
        f"配布チャンクからの検索結果を付け、元のモデルに 1 問 {SAMPLE_MANIFEST['n_samples']} 通り（温度 {SAMPLE_MANIFEST['temperature']}）と温度 0 で答えさせ、"
        "正解を含むか（名前の答えは一致するか）で"
        "良い答え・悪い答えに分けた組（一度も正しくない問いと、正しい答えが答えの資料以外を根拠にした問いは、良い答え = 正解と答えの資料）\n"
        f"  (2) 機械的な 2 段の問いの組 {_n_tag['m2b-g1']} 組: 配布チャンクの記事の書き出しから機械的に作った 2 段の問い"
        "（「X の父は何年生まれですか」「作品 W の主演俳優の出身地はどこですか」など）で、(1) と同じやり方で分けた組（(1) の組の数まで、種類の割合を保って乱数で減らした）\n"
        f"  (3) 年月日の組 {_n_tag['dt1-g1']} 組: 配布チャンクの人物の記事の書き出しから機械的に作った年月日の問いで、正解 = 本文の年月日から"
        "元号の括弧を除いた年月日（年を問う問いは年だけ）とし、(1) と同じやり方で答えさせ、正解と一致するかで分けた組（(1) の組の数まで、種類の割合を保って乱数で減らした）\n"
        f"  (4) 1 段の組 {_n_tag['m2r-dpo3r2']} 組: 機械的に作った 1 段の問い「X は何年生まれですか」で、検索結果の 1 位にある正解と答えの資料を"
        "良い答え、2 位以下にある別の人の同じ種類の値を悪い答えにした組（モデルに答えさせずに作った。(1) の組の数まで）\n"
        f"  (5) はい・いいえの判断の組 {_n_tag['jn2-g1']} 組（うち JEMHopQA {_n_jem} 組）: 配布チャンクの人物の記事の書き出しから機械的に作った"
        "比較の問いのうち はい・いいえ で答える問いと、JEMHopQA の手元評価の問いを 2 つに分けた片方（学習に回す半分）の はい・いいえ の問いに"
        "配布チャンクからの検索結果を付け、良い答え = 正解（はい / いいえ）+ 根拠の資料、悪い答え = 逆の答え + 同じ資料にした組"
        "（モデルにも LLM にも答えさせずに規則で作った。種類ごとに はい と いいえ を同じ数にし、JEMHopQA の組は全部残して (1) の組の数まで減らした）\n"
        f"  合わせて {len(PAIRS)} 組"
    )
    ATTRIBUTION = """- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換と、自作の問いの書き手による問いの生成）
- 問いの書き手の学習データ: JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0 / JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD , CC BY-SA 3.0 Unported
- JEMHopQA: Ishii et al., https://github.com/aiishii/JEMHopQA , CC BY-SA 4.0。手元評価に使う問いを 2 つに分けた片方の、はい・いいえ の問いだけを使った。改変あり（上記の機械的な変換）"""
elif (
    SAMPLE_TAG
    in {
        "q2w-m2b",
        "q2wr-m2b",
        "q2wpr-m2b",
        "q2wprd-m2b",
        "q2wcrhd-m2b",
        "q2wprds-m2b",
        "q3xr-q2wr",
        "q23r-m2b",
        "q23rd-m2b",
    }
    | _NEXT_TAGS
):
    DATA_CARD = (
        "- 学習データ: 運営配布の日本語 Wikipedia チャンクから、記事 X の本文に記事 Y の名前が出てくる組を機械的に選び、"
        "問いの書き手（Qwen/Qwen3.5-0.8B を JSQuAD・JaQuAD の問いで追加学習した自作のモデル）に 1 段の問いを書かせて機械的につないだ 2 段の問い"
        "（機械的な規則と回答モデルの答えでふるったもの）に配布チャンクからの検索結果を付け、途中の記事と答えの資料が検索結果にある問いを使った。"
        f"元のモデルに 1 問 {SAMPLE_MANIFEST['n_samples']} 通り\n  （温度 {SAMPLE_MANIFEST['temperature']}）と温度 0 で答えさせ、"
        "正解を含むか（名前の答えは一致するか）で機械的に良い答え・悪い答えに分けた（一度も正しくない問いと、"
        f"正しい答えが答えの資料以外を根拠にした問いは、良い答え = 正解と答えの資料）組 {len(PAIRS)} 組"
    )
    if SAMPLE_TAG in {"q23r-m2b", "q23rd-m2b"} | _NEXT_TAGS:
        # 2 段の組は 2〜3 つの保存先（前回の q2w の問い・q3x の問い・答えの種類を足した q4x の問い）。どれも元のモデル m2b に答えさせた組。
        # 次の学習の候補で q3h-m2b があれば、書き手の 1 段の問いの組として数を書く（q23r・q23rd の文はこれまでと同じ）
        _n_two = Counter(e["tag"] for e in PAIRS)
        _two = [t for t in ("q2w-m2b", "q3x-m2b", "q4x-m2b") if t in SAMPLE_TAGS]
        DATA_CARD += (
            f"。内訳: 書き手の 2 段の問いの組 {sum(_n_two[t] for t in _two)} 組（{' + '.join(f'{t} {_n_two[t]} 組' for t in _two)}）"
            + (
                f"、書き手の 1 段の問いの組 {_n_two['q3h-m2b']} 組（q3x の 2 段の問いの 2 段目の問いを同じやり方で検索にかけ、"
                "元のモデルに答えさせて分けた組）"
                if "q3h-m2b" in SAMPLE_TAGS
                else ""
            )
            + f"と 1 段の組 {_n_two['m2r-dpo3r2']} 組"
        )
    if CAP_TAG:
        # q3xr: 1 段の組は 2 段の組と同じ数まで（2 段の組が 446 より多ければ半分より少ない）ので、数で書く。q23r は上の内訳に数がある
        _n_cap = Counter(e["tag"] for e in PAIRS)[CAP_TAG]
        DATA_CARD += (
            {
                "q3xr-q2wr": f"（うち {_n_cap} 組は",
                "q2wprd-m2b": f"（うち {_n_cap} 組は",  # 年月日の組を足したので「半分」ではない
                "q2wcrhd-m2b": f"（うち {_n_cap} 組は",
                "q2wprds-m2b": f"（うち {_n_cap} 組は",
                "q23r-m2b": "（1 段の組は",
                "q23rd-m2b": "（1 段の組は",
                **dict.fromkeys(_NEXT_TAGS, "（1 段の組は"),
            }.get(SAMPLE_TAG, "（うち半分は")
            + "、配布チャンクの記事の書き出しから機械的に作った 1 段の問い「X は何年生まれですか」で、"
            "検索結果の 1 位にある正解と答えの資料を良い答え、2 位以下にある別の人の同じ種類の値を悪い答えにした組。"
            "この組はモデルに答えさせずに作った）"
        )
    if SAMPLE_TAG in ("q2wpr-m2b", "q2wprd-m2b", "q2wprds-m2b"):
        # q2wpr-m2b: 2 段の組（q2wp-m2b）は q2wr-m2b の 2 段の組と同じ問い・同じ作り方で、検索結果の並びだけ run048 で取り直したもの
        DATA_CARD += (
            "。2 段の問いの検索結果は、2 つ目の記事を選ぶ役に自作のモデル daisuke-hoshina/qwen3.5-0.8b-rag-bridge"
            "（revision 1813098a8facfc7b7d9ef86884929ec64a17a600）を使った検索（run048）の並びで取り直したもの"
            "（同じ問いを前の選ぶ役（revision 3200c3148a587f1247a32c623c3b801891c32185）の並びで作った組の代わり）"
        )
    if SAMPLE_TAG == "q2wcrhd-m2b":
        # q2wcrhd-m2b: 2 段・1 段の組は C の並び（2 つ目の記事の点が 2 番目のチャンクも 3 位に置く）で取り直したもの。1 段の組・年月日の組は数で書く
        _n_tag = Counter(e["tag"] for e in PAIRS)
        DATA_CARD += (
            "。2 段の問いの検索結果は、2 つ目の記事を選ぶ役に自作のモデル daisuke-hoshina/qwen3.5-0.8b-rag-bridge"
            "（revision 1813098a8facfc7b7d9ef86884929ec64a17a600）を使い、選んだ記事のチャンクを先頭から 100 件まで採点して、"
            "点の最も高いチャンクを 2 位、2 番目に高いチャンクを 3 位に置いた並び。"
            f"ほかに、書き手の 1 段の問いの組 {_n_tag['q3hc-m2b']} 組（上の 2 段の問いの 2 段目の問いを同じ並びの検索にかけ、"
            "元のモデルに同じやり方で答えさせて分けた組。2 段の問いの組の数まで、種類の割合を保って乱数で減らした）"
            f"。ほかに、年月日の組 {_n_tag['dt1-m2b']} 組: 配布チャンクの人物の記事の書き出しから機械的に作った"
            "年月日の問い（「X の生年月日はいつですか」「作品 W の監督の生年月日はいつですか」「X は何年に生まれましたか」など）で、"
            "正解 = 本文の年月日から元号の括弧を除いた年月日（年を問う問いは年だけ）とし、2 番目のチャンクを置かない検索（run048）の結果を付けて"
            "元のモデルに同じやり方で答えさせ、正解と一致するかで分けた組（年月日を問う問いで年だけ・年月だけの答えは使わない。"
            "一度も正しくない問いは良い答え = 正解と答えの資料。2 段の問いの組の数まで、種類の割合を保って乱数で減らした）"
        )
    if SAMPLE_TAG in ("q2wprd-m2b", "q2wprds-m2b"):
        # q2wprd-m2b: 年月日の組（dt1-m2b。数で書く）
        DATA_CARD += (
            f"。ほかに、年月日の組 {Counter(e['tag'] for e in PAIRS)['dt1-m2b']} 組: 配布チャンクの人物の記事の書き出しから機械的に作った"
            "年月日の問い（「X の生年月日はいつですか」「作品 W の監督の生年月日はいつですか」「X は何年に生まれましたか」など）で、"
            "正解 = 本文の年月日から元号の括弧を除いた年月日（年を問う問いは年だけ）とし、同じ検索（run048）の結果を付けて元のモデルに同じやり方で答えさせ、"
            "正解と一致するかで分けた組（年月日を問う問いで年だけ・年月だけの答えは使わない。一度も正しくない問いは良い答え = 正解と答えの資料。"
            "2 段の問いの組の数まで、種類の割合を保って乱数で減らした）"
        )
    if SAMPLE_TAG == "q2wprds-m2b":
        # q2wprds-m2b: 答えの切り出しの組（sp2-m2b。数で書く）
        DATA_CARD += (
            f"。ほかに、答えの切り出しの組 {Counter(e['tag'] for e in PAIRS)['sp2-m2b']} 組: 上の書き手の 2 段の問いと、その 2 段目の 1 段の問いのうち、"
            "答えの資料が検索結果の 3 位以内にあり、正解の字がその本文にそのまま出てくる問い（年月日・数の正解は除く）で、良い答え = 正解と答えの資料、"
            "悪い答え = 同じ資料で、答えの字だけ少し短いもの（区切りの手前まで・正解の先頭側の短い呼び名）"
            "にした組（モデルに答えさせずに作った。2 段の問いの組の数まで、種類の割合を保って乱数で減らした）"
        )
    if CITE_TAGS and CITE_MIRROR:
        # q24rc-m2b（根拠の学習 v2）: 前向き・逆向きの根拠の組（数で書く）
        _n_cite = sum(e["tag"].endswith("#cite") for e in PAIRS)
        _n_mirror = sum(e["tag"].endswith("#cite1") for e in PAIRS)
        _best = {  # 元のモデルでないモデル（いまの最高の回答モデル）の答えから作った組の保存先
            f"{t}#{k}"
            for t, b in CITE_ONLY_TAGS.items()
            if b["revision"] != REVISION
            for k in ("cite", "cite1")
        }
        DATA_CARD += (
            f"。ほかに、資料の番号だけが違う組 {_n_cite + _n_mirror} 組: (a) 書き手の 2 段の問い（上の問いと、同じ作り方の別の 2 段の問い）で、"
            "元のモデルが正しい答えに答えの資料以外の資料を根拠として付けた答えを悪い答え、同じ答えに答えの資料を付けたものを良い答えにした組"
            f" {_n_cite} 組（悪い側の資料に正解の文字列があるものは使わない）"
            "。(b) 同じ問いのうち答えの資料が検索結果の 1 位で、元のモデルが温度 0 で正しい答えと 1 位の資料を出した問いで、"
            "その答えを良い答え、同じ答えに 2 位の資料を付けたものを悪い答えにした組"
            f" {_n_mirror} 組（2 位の資料に正解の文字列があるものは使わない。(a) と同じ数まで）"
            + (
                f"。(a)(b) のうち {sum(e['tag'] in _best for e in PAIRS)} 組は、同じ問いを"
                "いまの最高の回答モデル（元のモデルから学習したもの）に答えさせた答えから作った"
                if _best
                else ""
            )
        )
    elif CITE_TAGS:
        # D: 資料の番号だけ違う組（数で書く）
        _n_cite = sum(e["tag"].endswith("#cite") for e in PAIRS)
        DATA_CARD += (
            f"。ほかに、資料の番号だけが違う組 {_n_cite} 組（上の 2 段の問いで、元のモデルが正しい答えに答えの資料以外の資料を根拠として付けた答えを悪い答え、"
            "同じ答えに答えの資料を付けたものを良い答えにした組。悪い側の資料で正解の文字列と答えの記事名が同じ文にあるもの、"
            "答えの記事の別のチャンクに正解の文字列があるものは使わない"
            + (
                f"。うち {sum(e['tag'] in {f'{t}#cite' for t in CITE_ONLY_TAGS} for e in PAIRS)} 組は、同じ問いを"
                "いまの最高の回答モデル（元のモデルから学習したもの）に答えさせた答えから作った"
                if CITE_ONLY_TAGS
                else ""
            )
            + "）"
        )
    ATTRIBUTION = """- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換と、自作の問いの書き手による問いの生成）
- 問いの書き手の学習データ: JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0 / JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD , CC BY-SA 3.0 Unported"""
elif SAMPLE_MANIFEST.get("constructed"):
    DATA_CARD = (
        "- 学習データ: 運営配布の日本語 Wikipedia チャンクの記事の書き出し（人物の生年月日と職業）から機械的に作った比較の問い"
        "（「A と B では、どちらが先に生まれましたか」「A と B は同じ年に生まれましたか」）に配布チャンクからの検索結果を付け、"
        f"比べる 2 人の先頭チャンクが両方検索結果にある問いだけを使った。良い答え = 正解、悪い答え = もう 1 人の名前 / 逆の はい・いいえ の組 {len(PAIRS)} 組（モデルには答えさせていない）"
    )
    ATTRIBUTION = "- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換）"
elif SAMPLE_MANIFEST.get("gold_fallback"):
    DATA_CARD = (
        "- 学習データ: 運営配布の日本語 Wikipedia チャンクの記事の書き出しから機械的に作った 2 段の問い"
        "（「X の父は何年生まれですか」「作品 W の主演俳優の出身地はどこですか」"
        + ("「作品 W の監督の妻は誰ですか」" if len(SAMPLE_TAGS) > 1 else "")
        + "など）に配布チャンクからの検索結果を付け、"
        + (
            "途中の記事と答えの資料が検索結果にある問いを使った。"
            if len(SAMPLE_TAGS) > 1 or SAMPLE_MANIFEST.get("m2_all")
            else "途中の記事・答えの資料・同じ種類の別の値が検索結果にある問いだけを使った。"
        )
        + f"元のモデルに 1 問 {SAMPLE_MANIFEST['n_samples']} 通り\n  （温度 {SAMPLE_MANIFEST['temperature']}）と温度 0 で答えさせ、"
        "正解を含むか（名前の答えは一致するか）で機械的に良い答え・悪い答えに分けた（一度も正しくない問い"
        + ("と、正しい答えが答えの資料以外を根拠にした問い" if FIX_CHOSEN_CHUNK else "")
        + f"は、良い答え = 正解と答えの資料）組 {len(PAIRS)} 組"
    )
    ATTRIBUTION = "- 問いと検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（上記の機械的な変換）"
    if CAP_TAG:
        DATA_CARD += (
            "（うち半分までは、同じ記事の人物についてその人自身の同じ値を問う 1 段の問い「X は何年生まれですか」で、"
            "検索結果の 1 位にある正解と答えの資料を良い答え、2 位以下にある別の人の同じ種類の値を悪い答えにした組。"
            "この組はモデルに答えさせずに作った）"
        )
else:
    DATA_CARD = (
        "- 学習データ: 問いの元の記事のチャンクが検索結果にある問い（JEMHopQA は全部）に限った。下記データセットの問いに配布 Wikipedia チャンクからの検索結果を付け、"
        f"元のモデルに 1 問 {SAMPLE_MANIFEST['n_samples']} 通り\n  （温度 {SAMPLE_MANIFEST['temperature']}）と温度 0 で答えさせた答えを、"
        f"正解との一致で機械的に良い答え・悪い答えに分けた組 {len(PAIRS)} 組"
    )
    ATTRIBUTION = """- AutoWikiQA: cl-nagoya, https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa , CC BY-SA 4.0。改変あり（上記の機械的な変換）
- JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE , CC BY-SA 4.0。改変あり
- JEMHopQA: Ishii et al., https://github.com/aiishii/JEMHopQA , CC BY-SA 4.0。train の一部を抽出し、改変あり
- 検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）"""
readme = f"""---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
---

# {repo_id.split("/")[1]}

`Qwen/Qwen3.5-0.8B`（revision `2fc06364715b967f1860aea9cf38778875588b17`）を元に追加学習した
`{MODEL_ID}`（revision `{REVISION}`）を、さらに LoRA の DPO で学習し、差分を重みに足し込んだモデル。
構造・config・tokenizer・chat template は元のモデルと同一。東大 松尾・岩澤研 LLM講座2 2026 最終課題（RAG コンペ）の開発モデル。

- 学習: `{TAG}`。DPO β={BETA}、RPO α={RPO_ALPHA}、LoRA r={LORA_R}, alpha={LORA_ALPHA}, lr={LR}, 実効バッチ {GRAD_ACCUM}, 更新 {TOTAL_STEPS} ステップ
{DATA_CARD}
- 元のモデルの学習データは、そのモデルカードを参照

## 使用データセットと帰属表示

{ATTRIBUTION}
"""
with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme)
api.create_repo(repo_id, private=True, exist_ok=True)
sha = upload_folder_retry(HF_TOKEN, repo_id, OUT_DIR, TAG)
result = {
    "tag": TAG,
    "repo_id": repo_id,
    "revision": sha,
    "lora_eval": lora_eval,
    "merged_eval": merged_eval,
}
with open(os.path.join(CKPT_DIR, "result.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(f"DPO_TRAIN DONE {repo_id}@{sha}")
print("提出用ノート・評価で使う値:")
print(f'    "model": "{repo_id}",')
print(f'    "revision": "{sha}",')

# %% [markdown]
# ## 終わったらランタイムを解放する
#
# ここまで来たら、学習したモデルは HF に上がっている。出力が Drive のノートに保存されるのを待ってから、ランタイムを解放する（GPU の課金を止める）。
# 途中のセルがエラーで止まったときはここまで来ないので、解放しない（足し込みの確かめで止まったときに、作ったモデルを消さないため）。

# %%
# [dpo7.1 release]
import sys  # noqa: E402

AUTO_RELEASE = True  # False: 解放しない（続けて同じランタイムを使うとき）
RELEASE_WAIT_S = 120  # 解放の前に待つ秒数（ノートの出力が Drive に保存されるのを待つ）
if AUTO_RELEASE and not SMOKE and "google.colab" in sys.modules:
    from google.colab import runtime

    print(
        f"DPO_TRAIN の全部のセルが終わった。{RELEASE_WAIT_S} 秒後にランタイムを解放する（GPU の課金を止める）"
    )
    time.sleep(RELEASE_WAIT_S)
    runtime.unassign()
