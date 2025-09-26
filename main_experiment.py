"""
主实验脚本
对比传统多轮对话策略和状态更新多轮对话策略
"""
import json
import time
from datetime import datetime
from typing import List, Dict, Any
import pandas as pd
from tqdm import tqdm

from strategies.baseline_strategy import BaselineStrategy
from strategies.state_update_strategy import StateUpdateStrategy
from test_data import TestDataGenerator, ExtendedTestDataGenerator
from evaluation.evaluation import Evaluator
from config.config import Config

class ExperimentRunner:
    """实验运行器"""
    
    def __init__(self):
        self.baseline_strategy = BaselineStrategy()
        self.state_update_strategy = StateUpdateStrategy()
        self.evaluator = Evaluator()
        self.results = []
    
    def run_single_test_case(self, test_case: Dict[str, Any]) -> Dict[str, Any]:
        """运行单个测试用例"""
        print(f"\n正在运行测试用例: {test_case['id']}")
        print(f"问题: {test_case['question']}")
        print(f"文本段落数量: {len(test_case['passages'])}")
        
        # 重置策略状态
        self.baseline_strategy.reset()
        self.state_update_strategy.reset()
        
        baseline_results = []
        state_update_results = []
        
        question = test_case["question"]
        passages = test_case["passages"]
        
        # 逐轮处理
        for turn, passage in enumerate(passages, 1):
            print(f"\n--- 第 {turn} 轮对话 ---")
            print(f"文本段落: {passage[:100]}...")
            
            # 基线策略
            print("运行基线策略...")
            baseline_result = self.baseline_strategy.process_turn(question, passage)
            baseline_results.append(baseline_result)
            print(f"基线策略 - 提取句子数: {len(baseline_result['info_sentences'])}, Token数: {baseline_result['token_count']}")
            
            # 状态更新策略
            print("运行状态更新策略...")
            state_update_result = self.state_update_strategy.process_turn(question, passage, turn)
            state_update_results.append(state_update_result)
            print(f"状态更新策略 - 提取句子数: {len(state_update_result['info_sentences'])}, Token数: {state_update_result['token_count']}")
            
            # 添加延迟避免API限制
            time.sleep(1)
        
        # 评估结果
        print("\n正在评估结果...")
        evaluation_result = self.evaluator.comprehensive_evaluation(
            test_case, baseline_results, state_update_results
        )
        
        # 保存详细结果
        detailed_result = {
            "test_case": test_case,
            "baseline_results": baseline_results,
            "state_update_results": state_update_results,
            "evaluation": evaluation_result,
            "timestamp": datetime.now().isoformat()
        }
        
        return detailed_result
    
    def run_experiment(self, test_cases: List[Dict[str, Any]], save_results: bool = True) -> List[Dict[str, Any]]:
        """运行完整实验"""
        print(f"开始运行实验，共 {len(test_cases)} 个测试用例")
        
        all_results = []
        
        for i, test_case in enumerate(tqdm(test_cases, desc="运行测试用例")):
            try:
                result = self.run_single_test_case(test_case)
                all_results.append(result)
                
                # 打印简要结果
                eval_result = result["evaluation"]
                print(f"\n=== 测试用例 {test_case['id']} 结果 ===")
                print(f"基线策略 - 信息过滤质量: {eval_result['baseline']['llm_score']['info_score']:.3f}")
                print(f"基线策略 - 问答表现: {eval_result['baseline']['llm_score']['qa_score']:.3f}")
                print(f"状态更新策略 - 信息过滤质量: {eval_result['state_update']['llm_score']['info_score']:.3f}")
                print(f"状态更新策略 - 问答表现: {eval_result['state_update']['llm_score']['qa_score']:.3f}")
                print(f"信息过滤质量改进: {eval_result['improvement']['info_score_improvement']:.3f}")
                print(f"问答表现改进: {eval_result['improvement']['qa_score_improvement']:.3f}")
                
            except Exception as e:
                print(f"测试用例 {test_case['id']} 运行失败: {e}")
                continue
        
        if save_results:
            self.save_results(all_results)
        
        return all_results
    
    def save_results(self, results: List[Dict[str, Any]]):
        """保存实验结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存详细结果
        detailed_file = f"{Config.RESULTS_DIR}/detailed_results_{timestamp}.json"
        with open(detailed_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"详细结果已保存到: {detailed_file}")
        
        # 保存汇总结果
        summary_data = []
        for result in results:
            eval_result = result["evaluation"]
            summary_data.append({
                "test_case_id": eval_result["test_case_id"],
                "baseline_info_score": eval_result["baseline"]["llm_score"]["info_score"],
                "state_update_info_score": eval_result["state_update"]["llm_score"]["info_score"],
                "info_score_improvement": eval_result["improvement"]["info_score_improvement"],
                "baseline_qa_score": eval_result["baseline"]["llm_score"]["qa_score"],
                "state_update_qa_score": eval_result["state_update"]["llm_score"]["qa_score"],
                "qa_score_improvement": eval_result["improvement"]["qa_score_improvement"]
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = f"{Config.RESULTS_DIR}/summary_results_{timestamp}.csv"
        summary_df.to_csv(summary_file, index=False, encoding='utf-8-sig')
        print(f"汇总结果已保存到: {summary_file}")
        
        # 打印总体统计
        self.print_summary_statistics(summary_df)
    
    def print_summary_statistics(self, df: pd.DataFrame):
        """打印汇总统计"""
        print("\n=== 实验汇总统计 ===")
        print(f"测试用例数量: {len(df)}")
        
        if len(df) > 0:
            if 'info_score_improvement' in df.columns:
                print(f"平均信息过滤质量改进: {df['info_score_improvement'].mean():.3f}")
            if 'qa_score_improvement' in df.columns:
                print(f"平均问答表现改进: {df['qa_score_improvement'].mean():.3f}")
            
            # 统计改进情况
            if 'info_score_improvement' in df.columns:
                info_improved = (df['info_score_improvement'] > 0).sum()
                print(f"信息过滤质量改进的测试用例: {info_improved}/{len(df)} ({info_improved/len(df):.1%})")
            if 'qa_score_improvement' in df.columns:
                qa_improved = (df['qa_score_improvement'] > 0).sum()
                print(f"问答表现改进的测试用例: {qa_improved}/{len(df)} ({qa_improved/len(df):.1%})")
        else:
            print("没有成功的测试用例")

def main():
    """主函数"""
    print("状态更新多轮对话策略对比实验")
    print("=" * 50)
    
    # 检查API配置
    if not Config.OPENAI_API_KEY:
        print("错误: 请设置OPENAI_API_KEY环境变量")
        print("请复制 env_example.txt 为 .env 并填入您的API密钥")
        return
    
    # 选择测试用例
    print("\n选择测试模式:")
    print("1. 基础测试 (5个简单测试用例)")
    print("2. 快速测试 (1个简单测试用例)")
    print("3. 扩展测试 (2个复杂测试用例)")
    print("4. 复杂测试 (1个多跳推理测试用例)")
    
    choice = "1"  # 自动选择基础测试模式（复杂长对话测试用例）
    
    if choice == "1":
        test_cases = TestDataGenerator.get_test_cases()
    elif choice == "2":
        test_cases = TestDataGenerator.get_simple_test_cases()
    elif choice == "3":
        test_cases = ExtendedTestDataGenerator.get_extended_test_cases()
    elif choice == "4":
        test_cases = ExtendedTestDataGenerator.get_complex_test_cases()
    else:
        print("无效选择，使用快速测试模式")
        test_cases = TestDataGenerator.get_simple_test_cases()
    
    # 运行实验
    runner = ExperimentRunner()
    results = runner.run_experiment(test_cases)
    
    print("\n实验完成！")

if __name__ == "__main__":
    main()
