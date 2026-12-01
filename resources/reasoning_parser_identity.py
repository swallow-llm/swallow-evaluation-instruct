# vLLM 同梱の IdentityReasoningParser を "identity" という名前で登録する。
# gpt-oss 系モデルは --reasoning-parser を指定しないと openai_gptoss パーサーが自動設定されてしまうので，identity parser をダミーとして上書きする．使用例は以下の通り．
#   vllm serve <model> \
# --reasoning-parser-plugin resources/reasoning_parser_identity.py \
# --reasoning-parser identity

from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.identity_reasoning_parser import IdentityReasoningParser

ReasoningParserManager.register_module(name="identity", module=IdentityReasoningParser)
