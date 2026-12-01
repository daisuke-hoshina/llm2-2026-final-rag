# ---
# jupyter:
#   jupytext:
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
# # 手元評価の設定 1 本目（Drive の batch0NN_eval_jemhopqa_a が読み込む。2 本目は eval_config_b）
#
# このノートは開いて実行するものではない。`eval_jemhopqa.ipynb` の `[eval1.1 config]` が
# Drive 上のこのノートのコードセルを読み込み、既定値を上書きする。
# Claude が比較のたびに書き換える（開いたままにすると上書きし合うので、開かない）。
# `drop_abstain` などは eval_jemhopqa.ipynb 側で定義済み。

# %%
# batch136: PP0（presence_penalty 2.0 → 0.0）の合成の確かめ（2026-11-29）。対になる JEMHopQA の確かめは batch135（eval_config_b）。
# 合成 1,032 問 = s2 dev + dev_rest 622（1 段）・q2w dev 278（書き手の 2 段）・d1 dev 132（年月日）
# 見るもの: 「比べる相手との差」の表の r40pcwp_q2wprd_pp0（対 r40pcwp_q2wprd）の 全体・1段・2段 の score_em・chunk_exact（差 ± 標準誤差・「*」の印）/ 資料を選ばない答えの数 / d1 の行
# 時間の見込み（L4）: 検索 1 回（batch120 の r40pcw の [step6.1] は 1,032 問で 4,470 s）+ 生成 2 通り + 回答モデルの読み込み 1 回
# 何の確かめか: run055（PAIR + 回答モデル q2wprd。最高点）の形のまま、回答の生成の presence_penalty だけを 2.0 → 0.0 にしたとき、答えがどう変わるか。
#   同じ検索結果（r40pcwp = _RUN051 + PAIR True）を、presence_penalty 2.0（土台の既定 = 対照）と 0.0 の 2 通りで生成して比べる（検索は 1 回）
#   対照 r40pcwp_q2wprd = run055 と同じ（検索 r40pcwp・回答モデル q2wprd c6a33dba・presence_penalty 2.0）
#   r40pcwp_q2wprd_pp0 = 対照 + generator の presence_penalty 0.0 だけ（[step7.1] の GENERATOR の 1 値。評価ノートの SAMPLING_KEYS で候補ごとに替えられる）
# 土台のノート: Drive の Copy of rag_baseline.ipynb（batch119〜132 と同じ土台 Copy_of_rag_baseline_chunkq、md5 ae43d9c1。GENERATOR の presence_penalty は 2.0）
# 回答モデル（daisuke-hoshina/qwen3.5-0.8b-rag-dpo）: _Q2WPRD（c6a33dba）だけ。読み込みは 1 回
# 線（結果を見る前に決めたもの。文面を変えない）:
#   線 PP0（2026-11-29 18:00 に main が書いた。結果の前。設定もまだ置いていない）
#   ユーザーの決定: 「手元にある案ではなく、ちゃんと対策を考えたい。例えば配布ノートのパラメータを変えるだけで改善するところはないの？」→ main が presence_penalty 2.0 → 0 を出した
#   → ダイアログ「確かめて、通れば出す」。Drive の枠 5 つ（eval_config_a/b・batch129 と batch133 の枠・run057 の枠 = bridge_train_r4）の上書きは了承済み。
#   ユーザーの考え: 優秀賞は最高点で決まる（リーダーボードの最新点ではない）= 最後の 1 回は下がっても損が無い。run055 の出し直しはしない。
#
#   前提
#   - 提出 49 回・残り 1 回。最高は run051 = run055 の 0.70598（425 / 602）
#   - PP0 = 回答の生成の presence_penalty を 2.0 → 0.0 にするだけ（[step7.1] の GENERATOR の 1 値。学習なし・検索は run055 のまま・回答モデル q2wprd c6a33dba のまま）
#   - 理由: 温度 0（貪欲）では繰り返しを防ぐ役目がほぼ無く、答えの中で同じ字・数字が続くもの（1999年・佐々木・2001年1月1日）と、
#     答えで使った数字を含むチャンク番号に不利がかかる。回答モデルはこの設定なしで学習している（学習と本番のずれ）
#   - 前の測定（2026-11-17、回答モデル 192c538b）: batch071 人 161 問 em 64 → 64 / batch072 合成 1 段 622 問 score_contains +0.002 ± 0.002（em 335 → 337）。本番には出していない
#
#   評価（対照 = run055 の形 r40pcwp_q2wprd。行 = presence_penalty だけ 0.0 の r40pcwp_q2wprd_pp0。同じ検索結果を 2 通りに生成）
#   - 人 batch135（eval_config_b・評価に使う半分 161 問）
#   - 合成 batch136（eval_config_a・s2 dev + dev_rest 622・q2w dev 278・d1 dev 132 = 1,032 問）
#
#   線（全部通ったら run057 = run055 + presence_penalty 0.0 を出す。1 本でも外れたら出さない）
#   - (P1) 人 161 問の em が対照 − 2 以上
#   - (P2) 人の 2 段 53 問の em が対照 − 1 以上
#   - (P3) 人の 資料を選ばない 0・はい・いいえ 49 問の chunk_id null が対照 + 2 を超えない
#   - (P4) 合成の score_em と chunk_exact が、全体・1 段・2 段のどれも標準誤差の 2 倍以上下がらない
#   - (P5) 合成で「資料を選ばない」答えが対照 + 2 を超えない
#   - 参考（線ではない）: 合成の年月日 132 問（d1）の score_em、人の em の差、答えの長さ
#   - 時間: 生成の設定だけなので T4 の時間は変わらない（確かめない）
#   - 11-30 の朝 9:00 までに run057 を T4 で回し終えられなければ出さない
# 問いの例は表示しない（BRIDGE_EXAMPLES = 0。数だけ読む）
EVAL_ID = "batch136"
EVAL_SET = "syn"
SYN_ID = ["s2", "q2w", "d1"]
# SYN_SPLIT: dev 側（記事は train と重ならない）。d1 = 年月日を答える問い（syn_date）の dev 132 問
SYN_SPLIT = {"s2": ["dev", "dev_rest"], "q2w": ["dev"], "d1": ["dev"]}
RECALL_PROBE = False
BRIDGE_DIAG = False
BRIDGE_EXAMPLES = 0
_RUN020 = {
    "HOP2Q": True,
    "HOP2Q_POSITION": "tail",
    "HOP2": False,
    "MAX_CHUNKS_PER_ARTICLE": None,
    "MULTIHOP_LLM": False,
    "QWEN_RERANK": False,
    "HOP2Q_LINK": False,
    "USE_RERANKER": True,
    "RERANKER_NAME": "ruri",
    "RERANK_ENSEMBLE": [],
    "CONTEXT_TOP_K": 10,
    "BRIDGE": False,
}
_PICKER_B3 = {  # いまの選ぶ役 b3-t1（run040 と同じ。ほかの値も提出用ノートの BRIDGE_QWEN_MODEL と同じ）
    "model": "daisuke-hoshina/qwen3.5-0.8b-rag-bridge",
    "revision": "3200c3148a587f1247a32c623c3b801891c32185",
    "max_model_len": 4096,
    "max_new_tokens": 64,
    "gpu_memory_utilization": 0.4,
}
_PICKER_B34 = {  # 候補の選ぶ役 b34-t1（b3 の 1,114 例 + 書き手の問いの 843 例 b4 で学習し直したもの。_PICKER_B3 と revision だけ違う）
    **_PICKER_B3,
    "revision": "1813098a8facfc7b7d9ef86884929ec64a17a600",
}
_RUN040 = {  # いまの最高 run043 の検索（run040 と同じ）（判定器なし = 全部の問いに 2 つ目の記事のチャンクを 2 位に足す。1 位の資料の記事も候補に入れる。選ぶ役 b3-t1）
    **_RUN020,
    "BRIDGE": True,
    "BRIDGE_ROUTER": None,
    "BRIDGE_PICK": "qwen",
    "BRIDGE_QWEN_MODEL": _PICKER_B3,
    "BRIDGE_CHUNK": "rerank",
    "BRIDGE_LEAD": False,
    "BRIDGE_TOP1": True,
}
_PICKER_B34W = {  # 案 2 の選ぶ役 b34w-t1（b34-t1 と同じ元のモデル・同じ学習の設定で、候補を広い形で作り直した b3w + b4w で学習。max_model_len だけ 8192 = 広い形はプロンプトが長くなるので）
    **_PICKER_B34,
    "revision": "67531783860acf1d90a2d64f7c9b2be6f6c7d4a3",
    "max_model_len": 8192,
}
_WIDE = {  # 案 2 の広い形 = 記事名を拾う資料 3 → 5 件（選ぶ役に見せる資料も 5 件）・拾う記事 30 → 50・絞る記事 5 → 8（bridge_data の WIDE と同じ値）
    "BRIDGE_SOURCE_TOP": 5,
    "BRIDGE_SCAN_TITLES": 50,
    "BRIDGE_MAX_TITLES": 8,
}
_Q2WPRD = {  # run050 の回答モデル: q2wprd-m2b-r1（q2wpr の組 + 年月日の組 dt1-m2b。年月日の答えの書き方を学ばせたもの）
    "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
    "revision": "c6a33dba919722399efee16a6e381150793b8e98",
}
_RUN050 = {  # run050 の検索 = run048 の検索（_RUN040 の選ぶ役を b34-t1 に）+ 2 つ目の記事から採点するチャンク 30 → 100
    **_RUN040,
    "BRIDGE_QWEN_MODEL": _PICKER_B34,
    "BRIDGE_MAX_CHUNKS": 100,
}
_RUN051 = {  # run051 の検索 = run050 の検索 + 広い候補 _WIDE + 選ぶ役 b34w-t1（max_model_len 8192）
    **_RUN050,
    **_WIDE,
    "BRIDGE_QWEN_MODEL": _PICKER_B34W,
}
GENERATOR_OVERRIDE = {}  # 候補ごとに model を書く（同じモデルの候補はまとめて生成し、モデルが替わるたびに vLLM を起動し直す）
RETRIEVAL_VARIANTS = {
    # 対照 = run055 の検索（_RUN051 + PAIR True。BRIDGE_CHUNK は土台の既定の "rerank"・リランカーは土台の既定の ruri）
    "r40pcwp": {**_RUN051, "PAIR": True},
}
GENERATION_VARIANTS = [
    # 対照 r40pcwp_q2wprd を先頭に置く（評価ノートの差の表は、base の無い先頭の候補の行を出さない）。r40pcwp_q2wprd_pp0 の base は対照。回答モデルは同じ
    {"name": "r40pcwp_q2wprd", "retrieval": "r40pcwp", "model": _Q2WPRD},
    {
        "name": "r40pcwp_q2wprd_pp0",
        "retrieval": "r40pcwp",
        "model": _Q2WPRD,
        "generator": {"presence_penalty": 0.0},
        "base": "r40pcwp_q2wprd",
    },
]
