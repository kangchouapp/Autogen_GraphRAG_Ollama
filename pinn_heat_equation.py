import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 设置随机种子以确保结果可重现
torch.manual_seed(1234)
np.random.seed(1234)

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class PINN(nn.Module):
    """
    Physics-Informed Neural Network (PINN) 模型
    用于求解热传导方程: u_t = alpha * u_xx
    """
    def __init__(self, num_layers=4, num_neurons=20, activation=nn.Tanh()):
        super(PINN, self).__init__()
        
        # 神经网络架构
        self.activation = activation
        self.input_layer = nn.Linear(2, num_neurons)  # 输入: (x, t)
        
        # 隐藏层
        self.hidden_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.hidden_layers.append(nn.Linear(num_neurons, num_neurons))
        
        # 输出层
        self.output_layer = nn.Linear(num_neurons, 1)  # 输出: u(x, t)
    
    def forward(self, x, t):
        # 将输入组合为一个张量
        x_t = torch.cat([x, t], dim=1)
        
        # 前向传播
        h = self.activation(self.input_layer(x_t))
        for layer in self.hidden_layers:
            h = self.activation(layer(h))
        
        # 输出
        u = self.output_layer(h)
        return u
    
    def compute_pde_residual(self, x, t, alpha=0.1):
        """
        计算PDE残差: u_t - alpha * u_xx = 0
        """
        # 需要梯度计算
        x.requires_grad_(True)
        t.requires_grad_(True)
        
        # 前向传播得到u(x,t)
        u = self.forward(x, t)
        
        # 计算必要的导数
        u_x = torch.autograd.grad(
            u, x, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        
        u_xx = torch.autograd.grad(
            u_x, x, 
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
        )[0]
        
        u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        
        # 计算PDE残差: u_t - alpha * u_xx = 0
        pde_residual = u_t - alpha * u_xx
        
        return pde_residual

def train_pinn(model, domain_bounds, initial_condition, boundary_conditions, 
               num_collocation_points=1000, num_boundary_points=100, num_initial_points=100,
               num_epochs=5000, learning_rate=0.001, alpha=0.1):
    """
    训练PINN模型
    
    参数:
    - model: PINN模型
    - domain_bounds: 定义域边界 [x_min, x_max, t_min, t_max]
    - initial_condition: 初始条件函数 u(x, 0) = f(x)
    - boundary_conditions: 边界条件函数列表 [u(x_min, t), u(x_max, t)]
    - num_collocation_points: 配置点数量
    - num_boundary_points: 边界点数量
    - num_initial_points: 初始点数量
    - num_epochs: 训练轮数
    - learning_rate: 学习率
    - alpha: 热传导系数
    """
    # 将模型移至设备
    model = model.to(device)
    
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=100, factor=0.5, verbose=True)
    
    # 解包定义域边界
    x_min, x_max, t_min, t_max = domain_bounds
    
    # 训练循环
    loss_history = []
    
    for epoch in range(num_epochs):
        # 生成配置点 (PDE点)
        x_collocation = torch.FloatTensor(np.random.uniform(x_min, x_max, (num_collocation_points, 1))).to(device)
        t_collocation = torch.FloatTensor(np.random.uniform(t_min, t_max, (num_collocation_points, 1))).to(device)
        
        # 生成初始条件点
        x_initial = torch.FloatTensor(np.random.uniform(x_min, x_max, (num_initial_points, 1))).to(device)
        t_initial = torch.zeros_like(x_initial).to(device)
        u_initial = initial_condition(x_initial).to(device)
        
        # 生成边界条件点
        t_boundary = torch.FloatTensor(np.random.uniform(t_min, t_max, (num_boundary_points, 1))).to(device)
        
        # 左边界点
        x_left = torch.ones((num_boundary_points, 1)).to(device) * x_min
        u_left = boundary_conditions[0](t_boundary).to(device)
        
        # 右边界点
        x_right = torch.ones((num_boundary_points, 1)).to(device) * x_max
        u_right = boundary_conditions[1](t_boundary).to(device)
        
        # 清零梯度
        optimizer.zero_grad()
        
        # 计算PDE残差损失
        pde_residual = model.compute_pde_residual(x_collocation, t_collocation, alpha)
        loss_pde = torch.mean(torch.square(pde_residual))
        
        # 计算初始条件损失
        u_pred_initial = model(x_initial, t_initial)
        loss_initial = torch.mean(torch.square(u_pred_initial - u_initial))
        
        # 计算边界条件损失
        u_pred_left = model(x_left, t_boundary)
        u_pred_right = model(x_right, t_boundary)
        loss_boundary = torch.mean(torch.square(u_pred_left - u_left)) + torch.mean(torch.square(u_pred_right - u_right))
        
        # 总损失
        loss = loss_pde + loss_initial + loss_boundary
        
        # 反向传播和优化
        loss.backward()
        optimizer.step()
        
        # 更新学习率
        scheduler.step(loss)
        
        # 记录损失
        loss_history.append(loss.item())
        
        # 打印进度
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, "
                  f"PDE Loss: {loss_pde.item():.6f}, IC Loss: {loss_initial.item():.6f}, BC Loss: {loss_boundary.item():.6f}")
    
    return loss_history

def visualize_solution(model, domain_bounds, exact_solution=None, num_points=100):
    """
    可视化PINN解决方案
    
    参数:
    - model: 训练好的PINN模型
    - domain_bounds: 定义域边界 [x_min, x_max, t_min, t_max]
    - exact_solution: 精确解函数 (如果有)
    - num_points: 每个维度的点数
    """
    model.eval()  # 设置为评估模式
    
    # 解包定义域边界
    x_min, x_max, t_min, t_max = domain_bounds
    
    # 创建网格
    x = np.linspace(x_min, x_max, num_points)
    t = np.linspace(t_min, t_max, num_points)
    X, T = np.meshgrid(x, t)
    
    # 准备输入数据
    X_flat = X.flatten().reshape(-1, 1)
    T_flat = T.flatten().reshape(-1, 1)
    
    # 转换为PyTorch张量
    x_tensor = torch.FloatTensor(X_flat).to(device)
    t_tensor = torch.FloatTensor(T_flat).to(device)
    
    # 预测
    with torch.no_grad():
        u_pred = model(x_tensor, t_tensor).cpu().numpy()
    
    # 重塑为网格形状
    U_pred = u_pred.reshape(X.shape)
    
    # 创建图形
    fig = plt.figure(figsize=(15, 5))
    
    # 绘制预测解
    ax1 = fig.add_subplot(121, projection='3d')
    surf1 = ax1.plot_surface(X, T, U_pred, cmap='viridis')
    ax1.set_xlabel('x')
    ax1.set_ylabel('t')
    ax1.set_zlabel('u(x,t)')
    ax1.set_title('PINN Predicted Solution')
    
    # 如果有精确解，也绘制它
    if exact_solution is not None:
        U_exact = exact_solution(X, T)
        ax2 = fig.add_subplot(122, projection='3d')
        surf2 = ax2.plot_surface(X, T, U_exact, cmap='viridis')
        ax2.set_xlabel('x')
        ax2.set_ylabel('t')
        ax2.set_zlabel('u(x,t)')
        ax2.set_title('Exact Solution')
        
        # 计算误差
        error = np.abs(U_pred - U_exact)
        print(f"Mean Absolute Error: {np.mean(error):.6f}")
        print(f"Max Absolute Error: {np.max(error):.6f}")
    
    plt.tight_layout()
    plt.savefig('pinn_solution.png')
    plt.show()
    
    # 创建动画
    fig, ax = plt.subplots(figsize=(8, 6))
    line, = ax.plot(x, U_pred[0, :])
    ax.set_xlabel('x')
    ax.set_ylabel('u(x,t)')
    ax.set_ylim([np.min(U_pred), np.max(U_pred)])
    ax.set_title('Heat Equation Solution')
    
    def update(frame):
        line.set_ydata(U_pred[frame, :])
        ax.set_title(f'Heat Equation Solution at t = {t[frame]:.2f}')
        return line,
    
    ani = FuncAnimation(fig, update, frames=range(0, num_points, 2), blit=True)
    ani.save('heat_equation_solution.gif', writer='pillow', fps=10)
    
    return U_pred

def main():
    """
    主函数：设置并运行PINN求解热传导方程
    """
    # 定义域边界
    x_min, x_max = 0.0, 1.0  # 空间范围
    t_min, t_max = 0.0, 1.0  # 时间范围
    domain_bounds = [x_min, x_max, t_min, t_max]
    
    # 热传导系数
    alpha = 0.1
    
    # 定义初始条件: u(x, 0) = sin(pi*x)
    def initial_condition(x):
        return torch.sin(np.pi * x)
    
    # 定义边界条件: u(0, t) = 0, u(1, t) = 0
    def boundary_condition_left(t):
        return torch.zeros_like(t)
    
    def boundary_condition_right(t):
        return torch.zeros_like(t)
    
    boundary_conditions = [boundary_condition_left, boundary_condition_right]
    
    # 定义精确解（用于比较）: u(x, t) = exp(-alpha*pi^2*t) * sin(pi*x)
    def exact_solution(x, t):
        return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)
    
    # 创建PINN模型
    model = PINN(num_layers=4, num_neurons=50)
    print(model)
    
    # 训练模型
    loss_history = train_pinn(
        model, 
        domain_bounds, 
        initial_condition, 
        boundary_conditions,
        num_collocation_points=5000,
        num_boundary_points=1000,
        num_initial_points=1000,
        num_epochs=10000,
        learning_rate=0.001,
        alpha=alpha
    )
    
    # 绘制损失历史
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss History')
    plt.grid(True)
    plt.savefig('pinn_loss_history.png')
    plt.show()
    
    # 可视化解决方案
    U_pred = visualize_solution(model, domain_bounds, exact_solution)
    
    # 保存模型
    torch.save(model.state_dict(), 'pinn_heat_equation_model.pth')
    print("Model saved successfully!")

if __name__ == "__main__":
    main()

