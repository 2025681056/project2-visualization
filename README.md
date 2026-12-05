# project2-visualization
## 1. 数值验证

在项目根目录执行：

```bash
python check.py --stage all
```

实测结果如下。误差列直接来自 `check.py` 输出。

| 阶段          | 形状                     |   max_abs |  mean_abs | 容差                   | 结论   |
| ----------- | ---------------------- | --------: | --------: | -------------------- | ---- |
| assets      | 152 tensors / 10 pairs |       不适用 |       不适用 | SHA-256              | PASS |
| preprocess  | `(10,3,224,224)`       | 0.000e+00 | 0.000e+00 | atol 2e-6, rtol 2e-4 | PASS |
| patches     | `(2,49,3072)`          | 0.000e+00 | 0.000e+00 | atol 2e-4, rtol 2e-4 | PASS |
| tokens      | `(2,50,768)`           | 4.005e-05 | 1.289e-06 | atol 2e-4, rtol 2e-4 | PASS |
| block0      | `(2,50,768)`           | 7.063e-06 | 3.250e-07 | atol 2e-4, rtol 2e-4 | PASS |
| last_tokens | `(2,50,768)`           | 4.768e-05 | 2.696e-06 | atol 2e-4, rtol 2e-4 | PASS |
| output      | `(10,512)`             | 5.439e-07 | 8.311e-08 | atol 2e-5, rtol 2e-4 | PASS |
| batch       | `(3,512)`              | 4.619e-07 | 7.632e-08 | atol 2e-5, rtol 2e-4 | PASS |

`batch` 阶段使用 `[1,0,1]` 的顺序和重复图像，验证实现不依赖固定批内顺序，也不通过缓存参考行取巧。输出与 batch 阶段额外检查每行平方和为 1，实测单位范数成立。

最终导出另做一次检查：

```bash
python run.py --output output_tokens.npz
```

导出数组的形状为 `(10,512)`，dtype 为 `float32`，全部值有限，10 行范数的最小值与最大值均为 1.0。ID 顺序与 `assets/images.json` 一致，首三个为 `image_01`、`image_02`、`image_03`。

## 2. 运行方法

在附件目录执行：

```bash
python -m pip install -r requirements.txt
python check.py --stage all
python run.py --output output_tokens.npz
python run.py --images path/to/a.jpg path/to/b.png --output my_tokens.npz
```

验证环境为 Python 3.13.14、NumPy 2.5.4、Pillow 13.0.0。实现不依赖 GPU、PyTorch、OpenCLIP 包或网络。
