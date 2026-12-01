# gpt-oss 系モデルを無理やり推論 off にする方法

gpt-oss 系モデルには推論をoffにする設定はない．このディレクトリに同梱した推論パーサおよびチャットテンプレートを用いることで，推論用の analysis チャネルを省略して無理やり推論を off にすることができる．ただし，ツール使用には対応していない．  
詳細は，推論パーサおよびチャットテンプレートのコメントを参照のこと．

使用方法は以下の通り． `vllm==0.31.0` で確認した．  

```
CHAT_TEMPLATE="resources/chat_template_gpt_oss_no_reasoning.jinja"
REASONING_PARSER_PLUGIN="resources/reasoning_parser_identity.py"

vllm serve "<モデルID>" \
--chat-template "$CHAT_TEMPLATE" \
--hf-overrides '{"model_type": "gpt_oss_no_harmony"}' \
--reasoning-parser-plugin "$REASONING_PARSER_PLUGIN" \
--reasoning-parser identity
```
