#!/bin/bash
# A股选股筛选器 - 启动脚本
# 用法: ./start.sh [端口号]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT=${1:-8765}

echo "╔══════════════════════════════════════╗"
echo "║   A股选股筛选器 - 启动中...             ║"
echo "║   端口: ${PORT}                       ║"
echo "║   打开: http://localhost:${PORT}      ║"
echo "╚══════════════════════════════════════╝"

cd "$SCRIPT_DIR"
export SCREENER_PORT=$PORT

# 首次运行前检查依赖
python3 -c "import fastapi, uvicorn, akshare, pandas, matplotlib" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ 缺少依赖，安装中..."
    pip3 install fastapi uvicorn akshare pandas matplotlib numpy -q
fi

python3 server.py
