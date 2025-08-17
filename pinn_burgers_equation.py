import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import scipy.io

# 设置随机种子以确保结果可重现
torch.manual_seed(1234)
np.random.seed(1234)

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class PINN(nn.Module):
    """
    Physics-Informed Neural Network (PINN) 模型
    用于求解Burgers方程: u_t + u*u_x = nu*u_xx
    """
    def __init__(self, num_layers=8, num_neurons=20, activation=nn.Tanh()):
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
    
    def compute_pde_residual(self, x, t, nu=0.01):
        """
        计算PDE残差: u_t + u*u_x - nu*u_xx = 0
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
        
        # 计算PDE残差: u_t + u*u_x - nu*u_xx = 0
        pde_residual = u_t + u * u_x - nu * u_xx
        
        return pde_residual

def train_pinn(model, domain_bounds, initial_condition, boundary_conditions, 
               num_collocation_points=5000, num_boundary_points=500, num_initial_points=500,
               num_epochs=10000, learning_rate=0.001, nu=0.01):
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
    - nu: 粘性系数
    """
    # 将模型移至设备
    model = model.to(device)
    
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=500, factor=0.5, verbose=True)
    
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
        pde_residual = model.compute_pde_residual(x_collocation, t_collocation, nu)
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
        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, "
                  f"PDE Loss: {loss_pde.item():.6f}, IC Loss: {loss_initial.item():.6f}, BC Loss: {loss_boundary.item():.6f}")
    
    return loss_history

def visualize_solution(model, domain_bounds, exact_solution=None, num_points=100):
    """
    可视化PINN解决方案
    
    参数:
    - model: 训练好的PINN模型
    - domain_bounds: 定义域边界 [x_min, x_max, t_min, t_max]
    - exact_solution: 精确解函数或数据 (如果有)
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
    fig = plt.figure(figsize=(15, 10))
    
    # 绘制预测解 - 3D表面图
    ax1 = fig.add_subplot(221, projection='3d')
    surf1 = ax1.plot_surface(X, T, U_pred, cmap='viridis')
    ax1.set_xlabel('x')
    ax1.set_ylabel('t')
    ax1.set_zlabel('u(x,t)')
    ax1.set_title('PINN Predicted Solution (3D)')
    
    # 绘制预测解 - 2D等高线图
    ax2 = fig.add_subplot(222)
    contour1 = ax2.contourf(X, T, U_pred, 50, cmap='viridis')
    fig.colorbar(contour1, ax=ax2)
    ax2.set_xlabel('x')
    ax2.set_ylabel('t')
    ax2.set_title('PINN Predicted Solution (Contour)')
    
    # 如果有精确解，也绘制它
    if exact_solution is not None:
        if callable(exact_solution):
            # 如果exact_solution是函数
            U_exact = exact_solution(X, T)
        else:
            # 如果exact_solution是数据
            U_exact = exact_solution
            
        # 绘制精确解 - 3D表面图
        ax3 = fig.add_subplot(223, projection='3d')
        surf2 = ax3.plot_surface(X, T, U_exact, cmap='viridis')
        ax3.set_xlabel('x')
        ax3.set_ylabel('t')
        ax3.set_zlabel('u(x,t)')
        ax3.set_title('Exact Solution (3D)')
        
        # 绘制精确解 - 2D等高线图
        ax4 = fig.add_subplot(224)
        contour2 = ax4.contourf(X, T, U_exact, 50, cmap='viridis')
        fig.colorbar(contour2, ax=ax4)
        ax4.set_xlabel('x')
        ax4.set_ylabel('t')
        ax4.set_title('Exact Solution (Contour)')
        
        # 计算误差
        error = np.abs(U_pred - U_exact)
        print(f"Mean Absolute Error: {np.mean(error):.6f}")
        print(f"Max Absolute Error: {np.max(error):.6f}")
        
        # 绘制误差图
        plt.figure(figsize=(10, 8))
        plt.contourf(X, T, error, 50, cmap='viridis')
        plt.colorbar()
        plt.xlabel('x')
        plt.ylabel('t')
        plt.title('Absolute Error |u_pred - u_exact|')
        plt.savefig('pinn_burgers_error.png')
    
    plt.tight_layout()
    plt.savefig('pinn_burgers_solution.png')
    plt.show()
    
    # 创建动画
    fig, ax = plt.subplots(figsize=(8, 6))
    line, = ax.plot(x, U_pred[0, :])
    ax.set_xlabel('x')
    ax.set_ylabel('u(x,t)')
    ax.set_ylim([np.min(U_pred), np.max(U_pred)])
    ax.set_title('Burgers Equation Solution')
    
    def update(frame):
        line.set_ydata(U_pred[frame, :])
        ax.set_title(f'Burgers Equation Solution at t = {t[frame]:.2f}')
        return line,
    
    ani = FuncAnimation(fig, update, frames=range(0, num_points, 2), blit=True)
    ani.save('burgers_equation_solution.gif', writer='pillow', fps=10)
    
    return U_pred

def load_burgers_data():
    """
    加载Burgers方程的参考解数据
    数据来源: https://github.com/maziarraissi/PINNs
    """
    try:
        data = scipy.io.loadmat('burgers_shock.mat')
        
        t = data['t'].flatten()
        x = data['x'].flatten()
        exact = data['usol']
        
        return x, t, exact
    except:
        print("无法加载Burgers方程数据。请确保'burgers_shock.mat'文件存在。")
        return None, None, None

def main():
    """
    主函数：设置并运行PINN求解Burgers方程
    """
    # 尝试加载参考数据
    x_data, t_data, exact_data = load_burgers_data()
    
    if x_data is not None:
        # 使用加载的数据
        x_min, x_max = x_data.min(), x_data.max()
        t_min, t_max = t_data.min(), t_data.max()
        
        # 定义域边界
        domain_bounds = [x_min, x_max, t_min, t_max]
        
        # 粘性系数
        nu = 0.01/np.pi
        
        # 从数据中提取初始条件
        def initial_condition(x):
            # 将x转换为numpy数组以进行插值
            x_np = x.cpu().numpy()
            
            # 找到最接近的索引
            indices = np.array([np.abs(x_data - x_i).argmin() for x_i in x_np.flatten()])
            
            # 获取初始值 (t=0)
            u_initial = torch.FloatTensor(exact_data[0, indices].reshape(-1, 1))
            return u_initial
        
        # 定义边界条件: u(-1, t) = 0, u(1, t) = 0
        def boundary_condition_left(t):
            return torch.zeros_like(t)
        
        def boundary_condition_right(t):
            return torch.zeros_like(t)
        
        boundary_conditions = [boundary_condition_left, boundary_condition_right]
        
    else:
        # 使用解析初始条件
        # 定义域边界
        x_min, x_max = -1.0, 1.0  # 空间范围
        t_min, t_max = 0.0, 1.0   # 时间范围
        domain_bounds = [x_min, x_max, t_min, t_max]
        
        # 粘性系数
        nu = 0.01/np.pi
        
        # 定义初始条件: u(x, 0) = -sin(pi*x)
        def initial_condition(x):
            return -torch.sin(np.pi * x)
        
        # 定义边界条件: u(-1, t) = 0, u(1, t) = 0
        def boundary_condition_left(t):
            return torch.zeros_like(t)
        
        def boundary_condition_right(t):
            return torch.zeros_like(t)
        
        boundary_conditions = [boundary_condition_left, boundary_condition_right]
        
        # 没有精确解数据
        exact_data = None
    
    # 创建PINN模型
    model = PINN(num_layers=8, num_neurons=50)
    print(model)
    
    # 训练模型
    loss_history = train_pinn(
        model, 
        domain_bounds, 
        initial_condition, 
        boundary_conditions,
        num_collocation_points=10000,
        num_boundary_points=2000,
        num_initial_points=2000,
        num_epochs=20000,
        learning_rate=0.001,
        nu=nu
    )
    
    # 绘制损失历史
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss History')
    plt.grid(True)
    plt.savefig('pinn_burgers_loss_history.png')
    plt.show()
    
    # 可视化解决方案
    if x_data is not None and t_data is not None and exact_data is not None:
        # 重新创建网格以匹配数据
        X, T = np.meshgrid(x_data, t_data)
        U_pred = visualize_solution(model, domain_bounds, exact_data, num_points=len(x_data))
    else:
        U_pred = visualize_solution(model, domain_bounds)
    
    # 保存模型
    torch.save(model.state_dict(), 'pinn_burgers_model.pth')
    print("Model saved successfully!")

if __name__ == "__main__":
    main()

