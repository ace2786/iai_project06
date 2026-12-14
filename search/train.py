# -*- coding: utf-8 -*-
"""train.py：用预训练 VGG16 提取图库中所有图片的特征，构建 Faiss 索引并保存。

运行方式（在项目根目录下执行）：
    python search/train.py

生成文件：
    static/model/faiss_index_database
"""
import os
import sys
import time

import numpy as np
import faiss

# 把项目根目录加入 sys.path，保证从任意目录运行都能 import 到 Django 项目和 search 应用
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# 初始化 Django 配置：utils.py 里用到了 django.conf.settings
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "image_search.settings")
import django  # noqa: E402

django.setup()

from django.conf import settings  # noqa: E402
from search.utils import get_model, get_img_files, batch_process_images  # noqa: E402


def main():
    start = time.time()

    # 1. 获取所有训练图像的文件路径（由 settings.TRAINING_IMAGES 指定，内部已排序）
    img_files = get_img_files()
    print(f"共找到 {len(img_files)} 张训练图像")
    if not img_files:
        raise RuntimeError("没有找到训练图像，请先解压 static/data.zip 到 static/data")

    # 2. 加载 VGG16 模型（去掉顶部全连接层，输出 512 维特征）
    model = get_model("vgg16")

    # 3. 批量提取特征，得到 (N, 512) 的特征矩阵
    features = batch_process_images(img_files, model, batch_size=32)
    features = np.ascontiguousarray(features.astype("float32"))
    print(f"特征矩阵形状：{features.shape}")

    # 4. L2 归一化：每个向量长度变成 1，这样内积就等于余弦相似度
    faiss.normalize_L2(features)

    # 5. 用内积索引 IndexFlatIP 建索引，检索返回的分数即为余弦相似度
    index = faiss.IndexFlatIP(features.shape[1])
    index.add(features)
    print(f"索引中的向量数：{index.ntotal}")

    # 6. 保存索引到 settings.FAISS_INDEX（即 static/model/faiss_index_database）
    os.makedirs(os.path.dirname(settings.FAISS_INDEX), exist_ok=True)
    faiss.write_index(index, settings.FAISS_INDEX)
    print(f"Faiss 索引已保存到：{settings.FAISS_INDEX}")
    print(f"总耗时：{time.time() - start:.1f} 秒")


if __name__ == "__main__":
    main()
