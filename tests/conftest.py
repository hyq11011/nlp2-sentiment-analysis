# -*- coding: utf-8 -*-
"""测试公共设置：把项目根目录加入 sys.path，便于导入 pytorch_modules。"""
import os
import sys

import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


@pytest.fixture(scope="session")
def base_dir():
    return BASE_DIR


@pytest.fixture(scope="session")
def stopwords():
    from pytorch_modules.data_loader import load_stopwords
    words, exempted = load_stopwords(os.path.join(BASE_DIR, "data", "hit_stopwords.txt"))
    return words, exempted
