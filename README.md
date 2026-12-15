# 图像相似性搜索网页应用

## 项目描述
一个基于 Django 框架实现的图像相似性搜索网页应用。用户可以通过上传图片到网站，然后该项目会基于预训练的 VGG16 模型提取图像特征，并利用已有图库中的图像特征与上传图片的特征进行比较，计算相似度并呈现给用户。

## 项目运行效果截图
![项目运行效果截图](screenshot.png)

### 运行结果 + 核心代码（同图）
![运行结果与核心代码](screenshot_with_code.png)

## 功能
- 用户可以通过上传图片查询相似图片
- 实现根据预训练的 VGG16 模型提取图像特征
- 利用 Faiss 库创建索引来加速相似图像查询过程
- 支持批量处理图像，创建特征向量索引用于快速检索相似的图片

## 依赖
- Python 3.10
- Django
- Tensorflow（本项目使用 tensorflow-cpu 2.22.0）
- Faiss（faiss-cpu）
- numpy
- psutil
- tqdm
- Pillow

## 使用
1. 克隆本项目到您的本地环境
2. 安装依赖库：`pip install django tensorflow-cpu faiss-cpu numpy psutil tqdm pillow`
3. `static` 目录下的 data 文件夹现在是 zip 文档（`static/data.zip`），clone 项目后先解压该文档到 `static/` 目录，确保解压后路径为 `static/data/data` 和 `static/data/test`
4. 运行 `python search/train.py`：用 VGG16 提取图库中 876 张图片的特征（512 维），构建 Faiss 索引并保存到 `static/model/faiss_index_database`
5. 通过运行 `python manage.py runserver` 启动 Django 项目
6. 在浏览器中访问 `http://localhost:8000` 查看网页应用

## 实现说明（三个核心文件）
- `search/utils.py`
  - `get_model()`：加载 `VGG16(weights="imagenet", include_top=False, pooling="max")`，去掉全连接层、全局最大池化，输出 512 维特征向量（全局单例，只加载一次）。
  - `get_faiss_index()`：用 `faiss.read_index(settings.FAISS_INDEX)` 读取索引（全局单例）。
  - `process_image()`：`load_img(224x224)` → `img_to_array` → 加 batch 维 → `preprocess_input` → `model.predict` → 展平成 512 维向量。
- `search/train.py`：初始化 Django 配置 → 取图库路径列表 → 批量提取特征（batch=32）→ `faiss.normalize_L2` 做 L2 归一化 → 用内积索引 `IndexFlatIP` 建索引（内积即余弦相似度）→ `faiss.write_index` 保存。
- `search/views.py`：模块加载时取图像列表 / 索引 / 模型；POST 上传图片后提取特征 → `np.ascontiguousarray` 转 float32 → `faiss.normalize_L2` 归一化 → `faiss_index.search(X, 11)` 取最相似的 11 张（跳过第 1 张自身）→ 转为 base64 渲染到页面。

## 运行结果
上传 `static/data/test/motorbike.jpg`，返回 10 张最相似的摩托车图片，余弦相似度约 75.8% ~ 77.1%（见 `screenshot.png`）。

## 注意
- `static` 目录下的 data 文件夹现在是 zip 文档，clone 项目后先解压该文档，确保解压后路径为 `static/data/data` 和 `static/data/test`
- 确保项目是基于 Python 的脚本文件
- 提前准备好图像数据集，并使用预训练的 VGG16 模型进行特征提取
- 使用 Faiss 库创建索引以加速相似图像查询过程
- 在使用 Django 框架时，遵从其目录结构和规范

## 个人信息
- 姓名: 闫泽文
- 学号: 202552320421
- 年级: 2025 级
- 专业: 智能科学与技术
- 班级: 智科四班
