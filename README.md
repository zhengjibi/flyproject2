# flyproject2 — SkyJEPA + MPPI 四旋翼闭环控制

> 基于 SkyJEPA 状态预测的 Model Predictive Path Integral (MPPI) 闭环跟踪控制

本项目在 SkyJEPA 状态预测模型的基础上，引入 MPPI（Model Predictive Path Integral）控制器，实现四旋翼飞行器的闭环轨迹跟踪控制，并与开环预测进行对比。

---

## 🔬 核心架构

### SkyJEPA 状态预测
- 编码器-预测器-探测器联合训练
- 从历史状态序列预测未来多步状态

### MPPI 闭环控制器
- 基于 SkyJEPA 的预测模型进行滚动优化
- 通过采样多条轨迹并加权最优控制输入
- 闭环反馈校正，抑制误差累积

### 开环 vs 闭环对比
- **开环预测**：直接多步预测，误差随时间累积
- **MPPI 闭环控制**：每步反馈校正，显著降低跟踪误差

---

## 📁 项目结构

```
flyproject2/
├── models/                  # SkyJEPA 模型定义（同 flyproject1）
│   ├── skyjepa.py
│   ├── encoder.py
│   ├── predictor.py
│   ├── prober.py
│   └── sigreg.py
├── controllers/             # 控制器
│   └── __init__.py          # MPPIController 实现
├── data/                    # 数据集
│   └── dataset.py
├── train.py                 # 训练脚本
├── evaluate.py              # 评估脚本
├── demo_mppi.py             # MPPI 闭环跟踪演示
├── plot_loss.py             # 绘制损失曲线
├── plot_error_curve.py      # 绘制误差曲线
├── plot_prediction.py       # 绘制预测结果
├── plot_state_error.py      # 绘制状态误差
├── split_dataset.py         # 数据集划分
├── skyjepa_model.pth        # 训练好的模型权重
├── MPPI_tracking_demo.png   # MPPI 跟踪演示结果
├── 2606.23444v2.pdf         # 参考论文
└── 南方科技大学自动化与智能制造学院陈剑教授组选题.pdf
```

---

## 🚀 快速开始

### MPPI 闭环跟踪演示

```bash
python demo_mppi.py
```

### 训练与评估

```bash
python train.py              # 训练 SkyJEPA 模型
python evaluate.py           # 评估预测性能
```

### 可视化

```bash
python plot_loss.py           # 训练损失曲线
python plot_error_curve.py    # 误差增长曲线
python plot_prediction.py     # 预测结果可视化
python plot_state_error.py    # 状态误差曲线
```

---

## 📊 实验结果

- `MPPI_tracking_demo.png` — MPPI 闭环跟踪演示结果
- `SkyJEPA_prediction_result.png` — 开环预测结果
- `loss_curves.png` — 训练/验证损失曲线
- `state_error_curve.png` — 状态误差曲线
- `long_horizon_error.png` — 长时域预测误差

---

## 📄 参考

- 选题参考：南方科技大学自动化与智能制造学院 陈剑教授组
- 相关论文：`2606.23444v2.pdf`

---

*依赖：PyTorch, NumPy, Matplotlib*
