# 玉葉和歌集 Bluesky Bot (`gyokuyoshu_bot`)

『玉葉和歌集』（本編2,800首）を日本標準時（JST）の季節・時間帯・歳時イベントに合わせて毎時自動投稿する Bluesky Bot です。Cloudflare Workers Free + Cloudflare D1 を用い、月額0円・常時無人運用を目標に設計しています。

## 主な特徴
- **漢字仮名交じり本文＋詞書＋歌番号**: 国文学研究資料館「二十一代集データベース」（ジャパンサーチ経由・CC BY-SA）を原典とし、校異注記除去・欠字補完・二字踊り字展開・巻境界補正を決定論的に適用。
- **贈答歌・左注のスレッド投稿**: 贈答・返歌68ペアおよび左注29首は親ポスト＋リプライ形式で連続投稿（抽選プール2,732ユニット）。
- **季節・時間帯ミスマッチ除外**: 四立（立春・立夏・立秋・立冬）と5時間帯スロット（暁・朝・昼・夕・夜＋指定なし）に基づき、時間帯や季節に反する歌を除外したうえで平常日は一様ランダム抽選。
- **新暦・旧暦両対応の歳時イベント優先**: 立春・立秋（二十四節気）、元日・子日・若菜・三月尽・更衣・端午・夏祓・七夕・重陽・九月尽・歳暮・除夜（新暦・旧暦両対応）、十五夜・十三夜（旧暦）の該当当日はイベント歌を最優先投稿し、非該当日は厳格除外。
- **同日重複禁止＆Bluesky規約準拠**: D1で同日投稿履歴とセッションJWTを管理（`createSession` 300回/日制限対策）。公式 Automation label および App Password 前提。

## ディレクトリ構成
- `docs/`: クレンジング規則（`spec_01_cleansing.md`）・選歌／実行基盤設計（`spec_02_to_05_design.md`）
- `data/`: NIJL取得データ、クレンジング定義JSON、クレンジング済みマスター（`gyokuyoshu_clean.json`）、意味タグ（`poem_tags.json`）
- `scripts/`: データ監査・クレンジングビルド・タグLinter・暦テーブル／D1シード生成スクリプト（Python 3 標準ライブラリのみ）
- `tests/`: Python単体・統合テスト
- `worker/`: Cloudflare Workers 本体（ゼロビルド Vanilla ES Modules）・D1マイグレーション・`node --test` スイート

## ローカル検証
```bash
# Python テスト一式
python3 -m unittest discover -s tests -v

# タグ厳格Linter
python3 scripts/tag_linter.py data/poem_tags.json --strict-warnings

# Cloudflare Worker テスト（Phase 3 完了後）
node --test worker/tests/*.test.js
```

## データ出典・ライセンス
本リポジトリはコードとデータでライセンスを分離しています。

- **ソースコード・設計ドキュメント**: [MIT License](./LICENSE)
- **和歌データおよびその派生物（`data/` 配下のデータセット・タグ・D1シード等）**: [CC BY-SA 4.0](./DATA_LICENSE.md)
  - 原典: 国文学研究資料館「二十一代集データベース」（[ジャパンサーチ `nij04`](https://jpsearch.go.jp/database/nij04) 経由取得、CC BY-SA）
  - 改変内容: 本編2,800首抽出、巻境界補正、校異注記除去、欠字補完、二字踊り字展開、作者継承、贈答歌スレッド化、季節・時間帯・歳時イベントタグ付与
  - 詳細な帰属表記および改変履歴は [DATA_LICENSE.md](./DATA_LICENSE.md) および [docs/spec_01_cleansing.md](./docs/spec_01_cleansing.md) を参照してください。
