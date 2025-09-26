"""
传统多轮对话策略（基线方法）
将所有历史对话记录拼接起来进行处理
"""
from typing import List, Dict, Any
from openai import OpenAI
from config.config import Config

class BaselineStrategy:
    """传统多轮对话策略"""
    
    def __init__(self):
        self.client = OpenAI(
            api_key=Config.OPENAI_API_KEY,
            base_url=Config.OPENAI_BASE_URL
        )
        self.conversation_history = []
        
    def get_system_prompt(self) -> str:
        """获取系统提示词"""
        return """你是一个专业的信息提取助手。你的任务是从给定的文本中提取与问题相关的支持性句子。

请按照以下要求进行：
1. 仔细阅读用户的问题和提供的文本段落
2. 识别与问题直接相关的支持性句子
3. 使用<info>标签包装所有支持性句子
4. 如果当前文本中没有相关信息，请输出<info>无相关信息</info>

格式示例：
<info>这是第一个支持性句子</info>
<info>这是第二个支持性句子</info>"""

    def process_turn(self, question: str, passage: str) -> Dict[str, Any]:
        """处理单轮对话"""
        # 构建当前轮次的用户输入
        current_input = f"问题: {question}\n\n文本段落: {passage}"
        
        # 将当前输入添加到历史记录
        self.conversation_history.append({
            "role": "user", 
            "content": current_input
        })
        
        # 构建完整的对话历史（包括系统提示）
        # 基线策略：拼接所有历史对话
        messages = [
            {"role": "system", "content": self.get_system_prompt()}
        ] + self.conversation_history
        
        try:
            # 调用OpenAI API
            response = self.client.chat.completions.create(
                model=Config.MODEL_NAME,
                messages=messages,
                max_tokens=Config.MAX_TOKENS,
                temperature=Config.TEMPERATURE
            )
            
            assistant_response = response.choices[0].message.content
            
            # 将助手回复添加到历史记录
            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_response
            })
            
            # 解析支持性句子
            info_sentences = self._extract_info_sentences(assistant_response)
            
            return {
                "response": assistant_response,
                "info_sentences": info_sentences,
                "token_count": self._estimate_tokens(messages),
                "conversation_length": len(self.conversation_history)
            }
            
        except Exception as e:
            return {
                "response": f"错误: {str(e)}",
                "info_sentences": [],
                "token_count": 0,
                "conversation_length": len(self.conversation_history)
            }
    
    def _extract_info_sentences(self, response: str) -> List[str]:
        """从响应中提取<info>标签内的句子"""
        import re
        pattern = r'<info>(.*?)</info>'
        matches = re.findall(pattern, response, re.DOTALL)
        return [match.strip() for match in matches if match.strip()]
    
    def _estimate_tokens(self, messages: List[Dict]) -> float:
        """精确估算token数量"""
        try:
            import tiktoken
            encoding = tiktoken.encoding_for_model(Config.MODEL_NAME)
            
            total_tokens = 0
            for msg in messages:
                tokens = len(encoding.encode(msg["content"]))
                total_tokens += tokens
                # 添加角色标记的token开销
                if msg["role"] in ["system", "user", "assistant"]:
                    total_tokens += 4  # 每个消息的角色标记大约4个token
            
            return total_tokens
        except ImportError:
            # 如果没有tiktoken，使用改进的估算方法
            total_text = ""
            for msg in messages:
                total_text += msg["content"] + " "
            # 更准确的估算：中文字符按1.5个token计算，英文按0.75个token计算
            chinese_chars = len([c for c in total_text if '\u4e00' <= c <= '\u9fff'])
            english_chars = len(total_text) - chinese_chars
            return chinese_chars * 1.5 + english_chars * 0.75
    
    def reset(self):
        """重置对话历史"""
        self.conversation_history = []
