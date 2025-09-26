"""
状态更新多轮对话策略
通过状态重构和历史提醒来优化多轮对话
"""
from typing import List, Dict, Any
from openai import OpenAI
from config.config import Config

class StateUpdateStrategy:
    """状态更新多轮对话策略"""
    
    def __init__(self):
        self.client = OpenAI(
            api_key=Config.OPENAI_API_KEY,
            base_url=Config.OPENAI_BASE_URL
        )
        self.previous_info_sentences = []  # 存储之前提取的支持性句子
        
    def get_system_prompt(self) -> str:
        """获取系统提示词"""
        return """你是一个专业的信息提取助手。你的任务是从给定的文本中提取与问题相关的支持性句子。

请按照以下要求进行：
1. 仔细阅读用户的问题和提供的文本段落
2. 识别与问题直接相关的支持性句子
3. **使用XML结构化输出格式**，确保结果的可靠性和可解析性
4. 如果当前文本中没有相关信息，请输出<info>无相关信息</info>
5. **重要：你的回复必须包含所有支持性句子，即之前轮次找到的加上当前轮次新增的**
6. **累积原则：每次都要保留之前的所有支持性句子，并添加新的相关信息**

XML结构化输出格式：
<response>
    <state_info>
        <turn_number>当前轮次</turn_number>
        <total_sentences>总句子数</total_sentences>
        <new_sentences>新增句子数</new_sentences>
    </state_info>
    <content>
        <info>这是之前找到的第一个支持性句子</info>
        <info>这是之前找到的第二个支持性句子</info>
        <info>这是当前轮次新增的支持性句子</info>
    </content>
</response>"""

    def process_turn(self, question: str, passage: str, turn_number: int = 1) -> Dict[str, Any]:
        """处理单轮对话"""
        if turn_number == 1:
            # 第一轮对话：直接处理
            return self._process_first_turn(question, passage)
        else:
            # 后续轮次：使用状态更新策略
            return self._process_subsequent_turn(question, passage, turn_number)
    
    def _process_first_turn(self, question: str, passage: str) -> Dict[str, Any]:
        """处理第一轮对话"""
        current_input = f"问题: {question}\n\n文本段落: {passage}"
        
        messages = [
            {"role": "system", "content": self.get_system_prompt()},
            {"role": "user", "content": current_input}
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=Config.MODEL_NAME,
                messages=messages,
                max_tokens=Config.MAX_TOKENS,
                temperature=Config.TEMPERATURE
            )
            
            assistant_response = response.choices[0].message.content
            info_sentences = self._extract_info_sentences(assistant_response)
            
            # 更新之前的信息句子
            self.previous_info_sentences = info_sentences
            
            return {
                "response": assistant_response,
                "info_sentences": info_sentences,
                "token_count": self._estimate_tokens(messages),
                "conversation_length": 1,
                "strategy": "first_turn"
            }
            
        except Exception as e:
            return {
                "response": f"错误: {str(e)}",
                "info_sentences": [],
                "token_count": 0,
                "conversation_length": 1,
                "strategy": "first_turn"
            }
    
    def _process_subsequent_turn(self, question: str, passage: str, turn_number: int) -> Dict[str, Any]:
        """处理后续轮次对话（状态更新策略）"""
        # 构建历史提醒部分
        history_reminder = self._build_history_reminder()
        
        # 构建当前输入
        current_input = f"""问题: {question}

新文本段落: {passage}

{history_reminder}"""
        
        messages = [
            {"role": "system", "content": self.get_system_prompt()},
            {"role": "user", "content": current_input}
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=Config.MODEL_NAME,
                messages=messages,
                max_tokens=Config.MAX_TOKENS,
                temperature=Config.TEMPERATURE
            )
            
            assistant_response = response.choices[0].message.content
            info_sentences = self._extract_info_sentences(assistant_response)
            state_info = self._parse_xml_state_info(assistant_response)
            
            # 更新之前的信息句子（累积原则）
            self.previous_info_sentences = info_sentences
            
            return {
                "response": assistant_response,
                "info_sentences": info_sentences,
                "state_info": state_info,
                "token_count": self._estimate_tokens(messages),
                "conversation_length": turn_number,
                "strategy": "state_update",
                "history_reminder_length": len(history_reminder)
            }
            
        except Exception as e:
            return {
                "response": f"错误: {str(e)}",
                "info_sentences": [],
                "token_count": 0,
                "conversation_length": turn_number,
                "strategy": "state_update",
                "history_reminder_length": 0
            }
    
    def _build_history_reminder(self) -> str:
        """构建历史提醒（XML格式）"""
        if not self.previous_info_sentences:
            return """<history_reminder>
    <status>无历史信息</status>
</history_reminder>"""
        
        reminder = """<history_reminder>
    <status>有历史信息</status>
    <total_count>""" + str(len(self.previous_info_sentences)) + """</total_count>
    <previous_content>"""
        
        for i, sentence in enumerate(self.previous_info_sentences, 1):
            reminder += f"\n        <item id=\"{i}\">{sentence}</item>"
        
        reminder += """
    </previous_content>
    <instruction>请确保你的回复包含以上所有历史信息，并添加当前轮次的新信息</instruction>
</history_reminder>"""
        
        return reminder.strip()
    
    def _extract_info_sentences(self, response: str) -> List[str]:
        """从XML响应中提取<info>标签内的句子，并去重"""
        import re
        
        # 首先尝试解析完整的XML结构
        xml_pattern = r'<content>(.*?)</content>'
        xml_match = re.search(xml_pattern, response, re.DOTALL)
        
        if xml_match:
            # 从content标签中提取info标签
            content = xml_match.group(1)
            pattern = r'<info>(.*?)</info>'
            matches = re.findall(pattern, content, re.DOTALL)
        else:
            # 如果没有完整的XML结构，回退到原来的方法
            pattern = r'<info>(.*?)</info>'
            matches = re.findall(pattern, response, re.DOTALL)
        
        # 去重处理
        unique_sentences = []
        seen_sentences = set()
        
        for match in matches:
            sentence = match.strip()
            if sentence and sentence not in seen_sentences:
                unique_sentences.append(sentence)
                seen_sentences.add(sentence)
        
        return unique_sentences
    
    def _parse_xml_state_info(self, response: str) -> Dict[str, Any]:
        """解析XML响应中的状态信息"""
        import re
        
        state_info = {
            "turn_number": None,
            "total_sentences": None,
            "new_sentences": None
        }
        
        # 提取状态信息
        turn_pattern = r'<turn_number>(.*?)</turn_number>'
        total_pattern = r'<total_sentences>(.*?)</total_sentences>'
        new_pattern = r'<new_sentences>(.*?)</new_sentences>'
        
        turn_match = re.search(turn_pattern, response)
        total_match = re.search(total_pattern, response)
        new_match = re.search(new_pattern, response)
        
        if turn_match:
            state_info["turn_number"] = turn_match.group(1).strip()
        if total_match:
            state_info["total_sentences"] = total_match.group(1).strip()
        if new_match:
            state_info["new_sentences"] = new_match.group(1).strip()
        
        return state_info
    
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
        """重置状态"""
        self.previous_info_sentences = []
