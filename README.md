# 涌现 · Emergence

> 一个 **1,413,504 个参数**的语言模型，此刻就在你的浏览器里运行。没有服务器，没有联网，只做加法和乘法。

**🌐 在线体验：<https://user-henry.github.io/emergence/>**

一个用 numpy 从零手写、在全唐诗近体诗上训练出来的 GPT 式 Transformer。它只有 4 层 × 4 个注意力头，却学会了自己写五言诗——而且整套推理引擎被重写成纯 JavaScript，连同权重一起内嵌进一个 HTML 文件里。

打开网页，输入「举头望明」，它会告诉你下一个字它有 9.30% 的概率选「日」，8.92% 选「月」。

---

## 这是什么

这个仓库包含同一件事的两种形态：

| 形态 | 位置 | 说明 |
|---|---|---|
| **网页版** | [`index.html`](index.html)（= `emergence.html`） | 单个 HTML 文件，3.8 MB，纯 JS 推理引擎 + float16 权重内嵌，双击即可离线运行 |
| **代码版** | [`emergence-model.zip`](emergence-model.zip) | numpy 手写的训练/推理代码、权重、字表、训练日志 |

网页版里的权重以 float16 存成 base64，解码后按 `meta.shapes` 的顺序还原成各层张量。**整页不发出任何网络请求**——你在页面上看到的每一个概率、每一格注意力热图，都是在你自己的 CPU 上算出来的。

同一套前向计算，在 `model.py`（numpy）与网页（JavaScript）里各写了一遍，逐项对齐过：**注意力最大误差 0.00009**。

## 网页里能做什么

- **下一个字，它会选谁** — 输入一句话，看到全词表 4,797 个字的概率分布条形图
- **让它自己写** — 采样续写，可调温度（0.3 / 0.8 / 1.2），一次五言、一行一行地吐字
- **注意力热图** — 4 层 × 4 头共 16 个注意力矩阵，看清「它写下一个字之前在看谁」。右上三角永远为空，因为模型不能看未来
- **模型自述** — 参数量、层数、上下文、字表大小等规格

换一层、换一个头，图案完全不同——每个头都在盯不同的东西。

## 模型规格

| 项 | 值 |
|---|---|
| 参数量 | 1,413,504 |
| 层数 | 4 |
| 注意力头 | 每层 4 个（共 16 个） |
| `d_model` / `d_ff` | 128 / 512 |
| 上下文 | 48 字 |
| 字表 | 4,797（char-level） |
| 激活函数 | `x * sigmoid(1.702x)`（近似 GELU） |
| 归一化 | Pre-LayerNorm |
| 位置编码 | 可学习 |
| 权重体积 | 5.2 MB（68 个张量，float16 内嵌后 3.8 MB） |

## 训练

| 项 | 值 |
|---|---|
| 语料 | 全唐诗近体诗 41,928 首，2,089,876 字 |
| 目标 | 预测下一个字（char-level） |
| 步数 | 16,000 |
| 优化器 | AdamW，lr 6e-4 → 1e-5（warmup + cosine），权重衰减 0.01 |
| 正则 | dropout 0.05，梯度裁剪 1.0 |
| 验证损失 | 8.476 → **5.240** |
| 对照基线 | 随机 8.26 · 1-gram 6.48 · 2-gram 6.03 |

### 采样方式为什么关键

窗口起点随机时，模型永远看不到「位置 0 是句首」这条规律，学不会「五字一句」。改成**窗口起点对齐句首**后，验证损失立刻下降，生成的诗句第一次有了工整的五言格式。

推理时的对应要求：短序列不要左侧 pad 到固定长度（会让位置编码错位），`model.py` 的 `generate` 已经处理——窗口滑动时截断到句首。

## 代码版快速开始

只需要 Python 3 和 numpy，不需要任何深度学习框架，也不需要联网。

```bash
unzip emergence-model.zip && cd emergence-model

python3 generate.py                       # 续写「举头望明」
python3 generate.py "春眠不觉晓，" -n 40   # 指定开头，续写 40 个字
python3 generate.py "白日依山尽，" -t 0.6  # 温度 0.6（更保守）
python3 generate.py "红豆生南国，" --seed 7
```

```bash
python3 show.py "举头望明"                       # 看下一个字的候选与注意力
python3 show.py "举头望明月，低头思故乡。" --layer 3 --head 2
```

输出示例：

```
$ python3 generate.py
举头望明月，何处是天中。

$ python3 show.py "举头望明"
文本： 举头望明
编号： 举=729 头=127 望=120 明=55
参数：1413504  层 4  头 4  字表 4797  上下文 48

下一个字的候选（全词表 4797 个字）：
  日   9.30%  ██████████████████████████████
  月   8.92%  ████████████████████████████
  水   3.51%  ███████████
```

### 在自己的代码里用

```python
import json, numpy as np
from model import Model, Config, softmax
from generate import load

m, stoi, itos, cfg = load()

# 下一个字的概率分布
ids = m.encode('举头望明', stoi)
_, logits, cache = m.forward(np.array([ids]), want_attn=True)
p = softmax(logits[0, -1])                 # 全词表 4797 个字的概率
print(itos[p.argmax()], p.max())           # 日 0.093

# 注意力权重：cache['attn'][层][0][头] 是 (T, T) 矩阵
attn = cache['attn'][3][0][0]              # 第 4 层第 1 个头

# 续写
rng = np.random.RandomState(0)
print(m.generate(ids, 40, stoi, itos, temperature=0.8, top_k=12, rng=rng,
                 stop_at_newline=True))
```

## 文件

| 文件 | 说明 |
|---|---|
| `index.html` | 网页版入口（GitHub Pages 首页），与 `emergence.html` 内容完全相同 |
| `emergence.html` | 网页版本体：单文件，内嵌 float16 权重与 JS 推理引擎，可离线双击运行 |
| `emergence-model.zip` | 代码版打包，解压后含下表内容 |

`emergence-model.zip` 内含：

| 文件 | 说明 |
|---|---|
| `weights.npz` | 模型权重，68 个张量，5.2 MB |
| `vocab.json` | 字表，4,797 个字（char-level） |
| `config.json` | 模型结构参数 |
| `model.py` | 推理引擎：前向传播、注意力、采样续写 |
| `generate.py` | 续写命令行 |
| `show.py` | 查看候选、注意力、字编号 |
| `data.json` | 成片用到的全部真实数据（注意力矩阵、损失曲线、生成样本） |
| `train.log` | 训练日志 |
| `README.md` | 代码版说明 |

## 已知限制

- 模型很小，学会了五言的格式和意象搭配，但语义不连贯。
- 它没见过《静夜思》（不在训练语料里）。「举头望明」后面它给「日」9.30%，「月」8.92% 排第二。
- 上下文 48 字，写不了长诗。
- 生僻字不在字表里，会被当作未知字。

## 许可

- 语料：chinese-poetry（MIT）
- 模型权重与代码：随本作品交付

---

@user-henry
