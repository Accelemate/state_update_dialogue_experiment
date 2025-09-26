"""
实验配置文件
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # OpenAI API配置
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    
    # 模型配置 - 支持多种模型
    # 如果您使用的是OpenAI官方API，可以使用以下模型：
    # "gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"
    # 如果您使用的是第三方API服务，请根据服务商提供的模型名称修改
    MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
    
    # 实验参数
    MAX_TOKENS = 2000
    TEMPERATURE = 0.1
    
    # 评估参数
    EVALUATION_MODEL = os.getenv("EVALUATION_MODEL", "gpt-3.5-turbo")
    
    # 实验数据路径
    DATA_DIR = "data"
    RESULTS_DIR = "results"
    
    # 创建必要的目录
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
