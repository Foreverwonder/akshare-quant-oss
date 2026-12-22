# 量化交易系统 Dockerfile
# 基础镜像: Python 3.11 + 科学计算环境
FROM python:3.11-slim

# 防止 Python 缓冲问题
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# 安装系统依赖 (gcc/编译工具/WSL兼容库)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    vim \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码 (保持结构)
COPY . .

# 默认启动 Gradio 界面
EXPOSE 7860 5000
CMD ["python", "-m", "gradio", "web_app.py"]  # 请替换为实际 Gradio 入口文件
