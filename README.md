# Physics-Informed Neural Networks (PINNs) for PDEs

这个仓库包含了使用PyTorch实现的物理信息神经网络(Physics-Informed Neural Networks, PINNs)，用于求解各种偏微分方程(PDEs)。

## 简介

物理信息神经网络(PINNs)是一种结合深度学习与物理定律的方法，用于求解偏微分方程。PINN的核心思想是将物理定律作为神经网络训练过程中的约束条件，从而使神经网络学习到满足物理规律的解。

本仓库实现了三种常见偏微分方程的PINN求解方法：
1. 热传导方程 (Heat Equation)
2. 泊松方程 (Poisson Equation)
3. 伯格斯方程 (Burgers' Equation)

## 环境要求

- Python 3.6+
- PyTorch 1.7+
- NumPy
- Matplotlib
- SciPy (用于加载Burgers方程的参考数据)

可以使用以下命令安装所需依赖：

```bash
pip install torch numpy matplotlib scipy
```

## 文件说明

- `pinn_heat_equation.py`: 使用PINN求解一维热传导方程
- `pinn_poisson_equation.py`: 使用PINN求解二维泊松方程
- `pinn_burgers_equation.py`: 使用PINN求解一维伯格斯方程

## 使用方法

### 热传导方程

热传导方程是描述热量在物体中传播的偏微分方程：

```
u_t = alpha * u_xx
```

运行以下命令来训练和可视化热传导方程的PINN解：

```bash
python pinn_heat_equation.py
```

### 泊松方程

泊松方程是描述静电场、引力场等物理场的偏微分方程：

```
∇²u = f(x,y)
```

运行以下命令来训练和可视化泊松方程的PINN解：

```bash
python pinn_poisson_equation.py
```

### 伯格斯方程

伯格斯方程是流体力学中的一个重要方程，可以产生激波解：

```
u_t + u*u_x = nu*u_xx
```

运行以下命令来训练和可视化伯格斯方程的PINN解：

```bash
python pinn_burgers_equation.py
```

注意：对于伯格斯方程，如果想使用参考数据，需要下载`burgers_shock.mat`文件并放在同一目录下。

## PINN方法原理

PINN方法的核心思想是将神经网络的损失函数分为三部分：
1. **PDE残差损失**：确保神经网络的输出满足偏微分方程
2. **初始条件损失**：确保神经网络在初始时刻满足给定的初始条件
3. **边界条件损失**：确保神经网络在边界上满足给定的边界条件

通过最小化这三部分损失的加权和，神经网络可以学习到满足物理规律的解。

### 自动微分的应用

PINN方法的一个关键优势是利用深度学习框架(如PyTorch)的自动微分功能来计算PDE中涉及的各阶导数。例如，对于热传导方程，我们需要计算u关于t的一阶导数和关于x的二阶导数：

```python
# 计算u关于x的一阶导数
u_x = torch.autograd.grad(
    u, x, 
    grad_outputs=torch.ones_like(u),
    retain_graph=True,
    create_graph=True
)[0]

# 计算u关于x的二阶导数
u_xx = torch.autograd.grad(
    u_x, x, 
    grad_outputs=torch.ones_like(u_x),
    retain_graph=True,
    create_graph=True
)[0]

# 计算u关于t的一阶导数
u_t = torch.autograd.grad(
    u, t, 
    grad_outputs=torch.ones_like(u),
    retain_graph=True,
    create_graph=True
)[0]
```

## 结果可视化

每个脚本运行后都会生成相应的可视化结果，包括：
- 3D表面图和等高线图，显示PINN预测的解
- 如果有精确解，会同时显示精确解和误差分布
- 训练损失历史曲线
- 对于时间相关的方程(热传导和伯格斯)，还会生成解随时间变化的动画

## 参考文献

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378, 686-707.

2. Lu, L., Meng, X., Mao, Z., & Karniadakis, G. E. (2021). DeepXDE: A deep learning library for solving differential equations. SIAM Review, 63(1), 208-228.

## 许可证

MIT

