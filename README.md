# pairwise-image-similar-dedup

## 领域

应用开发

## 主题

图片相似去重与分组

## 说明

相似按特征、分组按展开、删除按单删。

## 目录

- `ai/__init__.py`
- `ai/imgdedup.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_imgdedup.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
