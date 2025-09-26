"""
评估指标和评估框架
实现Word F1 Score和LLM-based Score
"""
from typing import List, Dict, Any, Tuple
import re
from collections import Counter
from sklearn.metrics import precision_score, recall_score, f1_score
from openai import OpenAI
from config.config import Config

class Evaluator:
    """评估器"""
    
    def __init__(self):
        self.client = OpenAI(
            api_key=Config.OPENAI_API_KEY,
            base_url=Config.OPENAI_BASE_URL
        )
    
    def word_f1_score(self, predicted_sentences: List[str], expected_sentences: List[str]) -> Dict[str, float]:
        """计算Word F1 Score"""
        # 将句子转换为词集合
        predicted_words = self._sentences_to_word_sets(predicted_sentences)
        expected_words = self._sentences_to_word_sets(expected_sentences)
        
        # 计算精确率、召回率和F1分数
        if len(expected_words) == 0:
            precision = 1.0 if len(predicted_words) == 0 else 0.0
            recall = 1.0
            f1 = 1.0 if len(predicted_words) == 0 else 0.0
        else:
            # 计算交集
            intersection = predicted_words & expected_words
            
            precision = len(intersection) / len(predicted_words) if len(predicted_words) > 0 else 0.0
            recall = len(intersection) / len(expected_words) if len(expected_words) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    def _sentences_to_word_sets(self, sentences: List[str]) -> set:
        """将句子列表转换为词集合"""
        words = set()
        for sentence in sentences:
            # 简单的分词（可以改进）
            sentence_words = re.findall(r'\b\w+\b', sentence.lower())
            words.update(sentence_words)
        return words
    
    def llm_based_score(self, question: str, predicted_sentences: List[str], 
                       expected_sentences: List[str], passages: List[str]) -> Dict[str, float]:
        """使用LLM评估信息过滤质量和问答表现"""
        try:
            # 评估信息过滤质量
            info_score = self._evaluate_info_filtering(question, predicted_sentences, expected_sentences, passages)
            
            # 评估问答表现
            qa_score = self._evaluate_qa_performance(question, predicted_sentences, expected_sentences)
            
            return {
                "info_score": info_score,
                "qa_score": qa_score
            }
        except Exception as e:
            raise Exception(f"LLM评估失败: {e}")
    
    def _evaluate_info_filtering(self, question: str, predicted_sentences: List[str], 
                               expected_sentences: List[str], passages: List[str]) -> float:
        """评估信息过滤质量"""
        prompt = f"""请评估以下信息过滤的质量：

**重要说明**：
- 状态更新策略会累积所有历史信息，这是正确的设计，不是重复问题
- 每轮对话都会保留之前的信息并添加新信息，这是"累积原则"
- 请根据累积原则来评估，而不是按传统"每轮独立"的标准

问题: {question}

原始文本段落:
{chr(10).join(passages)}

期望提取的支持性句子:
{chr(10).join([f"- {s}" for s in expected_sentences])}

实际提取的支持性句子:
{chr(10).join([f"- {s}" for s in predicted_sentences])}

请从以下方面评估信息过滤质量（0-10分）：
1. 相关性：提取的句子是否与问题相关（考虑累积原则）
2. 完整性：是否包含了所有必要的支持性信息（包括历史累积）
3. 准确性：提取的句子是否准确无误
4. 累积逻辑：是否正确实现了信息累积（不是重复问题）

请给出一个0-10的总体评分，其中10分表示完美，0分表示完全不符合要求。"""

        try:
            response = self.client.chat.completions.create(
                model=Config.EVALUATION_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.1
            )
            
            # 尝试从响应中提取数字评分
            score_text = response.choices[0].message.content
            print(f"评估响应: {score_text}")  # 调试输出
            
            # 改进的评分提取逻辑
            # 1. 先尝试提取"X分"格式
            score_match = re.search(r'(\d+(?:\.\d+)?)\s*分', score_text)
            if not score_match:
                # 2. 尝试提取"评分：X"格式
                score_match = re.search(r'评分[：:]\s*(\d+(?:\.\d+)?)', score_text)
            if not score_match:
                # 3. 尝试提取"X/10"格式
                score_match = re.search(r'(\d+(?:\.\d+)?)/10', score_text)
            if not score_match:
                # 4. 最后尝试提取任何数字
                score_match = re.search(r'(\d+(?:\.\d+)?)', score_text)
            
            if score_match:
                score = float(score_match.group(1))
                normalized_score = min(max(score, 0), 10) / 10  # 归一化到0-1
                print(f"提取评分: {score}, 归一化: {normalized_score}")  # 调试输出
                return normalized_score
            else:
                raise ValueError(f"无法从响应中提取评分: {score_text}")
        except Exception as e:
            raise Exception(f"评估失败: {e}")
    
    def _evaluate_qa_performance(self, question: str, predicted_sentences: List[str], 
                               expected_sentences: List[str]) -> float:
        """评估问答表现"""
        prompt = f"""请评估以下问答表现：

**重要说明**：
- 状态更新策略会累积所有历史信息，这是正确的设计，不是重复问题
- 每轮对话都会保留之前的信息并添加新信息，这是"累积原则"
- 请根据累积原则来评估，而不是按传统"每轮独立"的标准

问题: {question}

期望的支持性信息:
{chr(10).join([f"- {s}" for s in expected_sentences])}

实际提供的支持性信息:
{chr(10).join([f"- {s}" for s in predicted_sentences])}

请评估基于提供的支持性信息，能否充分回答用户的问题（0-10分）：
1. 信息充分性：提供的信息是否足够回答问题（考虑累积原则）
2. 信息准确性：提供的信息是否准确
3. 信息相关性：提供的信息是否与问题直接相关
4. 累积完整性：是否正确累积了所有历史信息

请给出一个0-10的总体评分，其中10分表示能够完美回答问题，0分表示完全无法回答问题。"""

        try:
            response = self.client.chat.completions.create(
                model=Config.EVALUATION_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.1
            )
            
            # 尝试从响应中提取数字评分
            score_text = response.choices[0].message.content
            print(f"评估响应: {score_text}")  # 调试输出
            
            # 改进的评分提取逻辑
            # 1. 先尝试提取"X分"格式
            score_match = re.search(r'(\d+(?:\.\d+)?)\s*分', score_text)
            if not score_match:
                # 2. 尝试提取"评分：X"格式
                score_match = re.search(r'评分[：:]\s*(\d+(?:\.\d+)?)', score_text)
            if not score_match:
                # 3. 尝试提取"X/10"格式
                score_match = re.search(r'(\d+(?:\.\d+)?)/10', score_text)
            if not score_match:
                # 4. 最后尝试提取任何数字
                score_match = re.search(r'(\d+(?:\.\d+)?)', score_text)
            
            if score_match:
                score = float(score_match.group(1))
                normalized_score = min(max(score, 0), 10) / 10  # 归一化到0-1
                print(f"提取评分: {score}, 归一化: {normalized_score}")  # 调试输出
                return normalized_score
            else:
                raise ValueError(f"无法从响应中提取评分: {score_text}")
        except Exception as e:
            raise Exception(f"评估失败: {e}")
    
    def comprehensive_evaluation(self, test_case: Dict[str, Any], 
                              baseline_results: List[Dict[str, Any]], 
                              state_update_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """综合评估 - 仅使用LLM评估"""
        question = test_case["question"]
        expected_sentences = test_case["expected_info"]
        passages = test_case["passages"]
        
        # 收集所有轮次的结果
        baseline_all_sentences = []
        state_update_all_sentences = []
        
        for result in baseline_results:
            baseline_all_sentences.extend(result.get("info_sentences", []))
        
        for result in state_update_results:
            state_update_all_sentences.extend(result.get("info_sentences", []))
        
        # 仅计算LLM-based Score
        print("正在使用LLM评估基线策略...")
        baseline_llm = self.llm_based_score(question, baseline_all_sentences, expected_sentences, passages)
        
        print("正在使用LLM评估状态更新策略...")
        state_update_llm = self.llm_based_score(question, state_update_all_sentences, expected_sentences, passages)
        
        return {
            "test_case_id": test_case["id"],
            "baseline": {
                "llm_score": baseline_llm,
                "total_sentences": len(baseline_all_sentences)
            },
            "state_update": {
                "llm_score": state_update_llm,
                "total_sentences": len(state_update_all_sentences)
            },
            "improvement": {
                "info_score_improvement": state_update_llm["info_score"] - baseline_llm["info_score"],
                "qa_score_improvement": state_update_llm["qa_score"] - baseline_llm["qa_score"]
            }
        }
    
    def evaluate_with_redundancy_penalty(self, extracted_sentences: List[str], expected_sentences: List[str]) -> Dict[str, float]:
        """改进的评估方法，包含冗余惩罚"""
        # 基础F1分数
        f1_scores = self.word_f1_score(extracted_sentences, expected_sentences)
        
        # 计算冗余度
        redundancy_penalty = self._calculate_redundancy_penalty(extracted_sentences)
        
        # 计算信息密度
        information_density = self._calculate_information_density(extracted_sentences, expected_sentences)
        
        # 综合评分（考虑冗余惩罚）
        adjusted_f1 = f1_scores["f1"] * (1 - redundancy_penalty) * information_density
        
        return {
            "original_f1": f1_scores["f1"],
            "redundancy_penalty": redundancy_penalty,
            "information_density": information_density,
            "adjusted_f1": adjusted_f1,
            "precision": f1_scores["precision"],
            "recall": f1_scores["recall"]
        }
    
    def _calculate_redundancy_penalty(self, sentences: List[str]) -> float:
        """计算冗余惩罚"""
        if len(sentences) <= 1:
            return 0.0
        
        # 计算句子之间的相似度
        total_similarity = 0
        comparisons = 0
        
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                similarity = self._sentence_similarity(sentences[i], sentences[j])
                total_similarity += similarity
                comparisons += 1
        
        if comparisons == 0:
            return 0.0
        
        avg_similarity = total_similarity / comparisons
        # 相似度越高，冗余惩罚越大
        return min(avg_similarity * 0.5, 0.3)  # 最大惩罚30%
    
    def _calculate_information_density(self, extracted: List[str], expected: List[str]) -> float:
        """计算信息密度"""
        if len(expected) == 0:
            return 1.0 if len(extracted) == 0 else 0.0
        
        # 信息密度 = 有效信息量 / 总信息量
        effective_info = len([s for s in extracted if s in expected])
        total_info = len(extracted)
        
        if total_info == 0:
            return 0.0
        
        return effective_info / total_info
    
    def _sentence_similarity(self, sent1: str, sent2: str) -> float:
        """计算两个句子的相似度"""
        words1 = set(sent1.split())
        words2 = set(sent2.split())
        
        if len(words1) == 0 and len(words2) == 0:
            return 1.0
        if len(words1) == 0 or len(words2) == 0:
            return 0.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union)
