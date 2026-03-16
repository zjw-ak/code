from flask import Flask
from flask_cors import CORS
from config import config, log_stage
from routes import register_routes
from mysql_manager import mysql_manager

# 创建Flask应用
app = Flask(__name__, template_folder='templates', static_folder='static')
# 配置最大上传文件大小（100MB）
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024
# 允许跨域
CORS(app)

# 注册路由
register_routes(app)

# 程序退出时关闭MySQL连接
@app.teardown_appcontext
def teardown_db(exception):
    mysql_manager.close_pool()
    if exception:
        log_stage("程序退出", f"异常：{str(exception)}")
    else:
        log_stage("程序退出", "正常关闭")

if __name__ == '__main__':
    log_stage("程序启动", "类人脑记忆智能对话系统开始运行")
    log_stage("配置信息", f"MySQL主机：{config.MYSQL_HOST}，模型路径：{config.BGE_MODEL_PATH}")
    # 启动服务（调试模式，生产环境请关闭debug）
    app.run(host='0.0.0.0', port=5000, debug=True)