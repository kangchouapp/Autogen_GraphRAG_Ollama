import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# 设置随机种子以确保结果可重现
torch.manual_seed(1234)
np.random.seed(1234)

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class PINN(nn.Module):
    """
    Physics-Informed Neural Network (PINN) 模型
    用于求解泊松方程: ∇²u = f(x,y)
    """
    def __init__(self, num_layers=4, num_neurons=20, activation=nn.Tanh()):
        super(PINN, self).__init__()
        
        # 神经网络架构
        self.activation = activation
        self.input_layer = nn.Linear(2, num_neurons)  # 输入: (x, y)
        
        # 隐藏层
        self.hidden_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.hidden_layers.append(nn.Linear(num_neurons, num_neurons))
        
        # 输出层
        self.output_layer = nn.Linear(num_neurons, 1)  # 输出: u(x, y)
    
    def forward(self, x, y):
        # 将输入组合为一个张量
        xy = torch.cat([x, y], dim=1)
        
        # 前向传播
        h = self.activation(self.input_layer(xy))
        for layer in self.hidden_layers:
            h = self.activation(layer(h))
        
        # 输出
        u = self.output_layer(h)
        return u
    
    def compute_pde_residual(self, x, y, f_source):
        """
        计算PDE残差: ∇²u - f(x,y) = 0
        """
        # 需要梯度计算
        x.requires_grad_(True)
        y.requires_grad_(True)
        
        # 前向传播得到u(x,y)
        u = self.forward(x, y)
        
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
        
        u_y = torch.autograd.grad(
            u, y, 
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        
        u_yy = torch.autograd.grad(
            u_y, y, 
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True
        )[0]
        
        # 计算拉普拉斯算子 ∇²u = u_xx + u_yy
        laplacian = u_xx + u_yy
        
        # 计算源项 f(x,y)
        f = f_source(x, y)
        
        # 计算PDE残差: ∇²u - f(x,y) = 0
        pde_residual = laplacian - f
        
        return pde_residual

def train_pinn(model, domain_bounds, boundary_condition, f_source,
               num_collocation_points=1000, num_boundary_points=200,
               num_epochs=5000, learning_rate=0.001):
    """
    训练PINN模型
    
    参数:
    - model: PINN模型
    - domain_bounds: 定义域边界 [x_min, x_max, y_min, y_max]
    - boundary_condition: 边界条件函数 u(x,y) = g(x,y) for (x,y) on boundary
    - f_source: 源项函数 f(x,y)
    - num_collocation_points: 配置点数量
    - num_boundary_points: 每条边界的点数量
    - num_epochs: 训练轮数
    - learning_rate: 学习率
    """
    # 将模型移至设备
    model = model.to(device)
    
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=100, factor=0.5, verbose=True)
    
    # 解包定义域边界
    x_min, x_max, y_min, y_max = domain_bounds
    
    # 训练循环
    loss_history = []
    
    for epoch in range(num_epochs):
        # 生成配置点 (PDE点)
        x_collocation = torch.FloatTensor(np.random.uniform(x_min, x_max, (num_collocation_points, 1))).to(device)
        y_collocation = torch.FloatTensor(np.random.uniform(y_min, y_max, (num_collocation_points, 1))).to(device)
        
        # 生成边界点
        # 下边界 (y = y_min)
        x_bottom = torch.FloatTensor(np.random.uniform(x_min, x_max, (num_boundary_points, 1))).to(device)
        y_bottom = torch.ones_like(x_bottom).to(device) * y_min
        
        # 上边界 (y = y_max)
        x_top = torch.FloatTensor(np.random.uniform(x_min, x_max, (num_boundary_points, 1))).to(device)
        y_top = torch.ones_like(x_top).to(device) * y_max
        
        # 左边界 (x = x_min)
        y_left = torch.FloatTensor(np.random.uniform(y_min, y_max, (num_boundary_points, 1))).to(device)
        x_left = torch.ones_like(y_left).to(device) * x_min
        
        # 右边界 (x = x_max)
        y_right = torch.FloatTensor(np.random.uniform(y_min, y_max, (num_boundary_points, 1))).to(device)
        x_right = torch.ones_like(y_right).to(device) * x_max
        
        # 计算边界条件值
        u_bottom = boundary_condition(x_bottom, y_bottom).to(device)
        u_top = boundary_condition(x_top, y_top).to(device)
        u_left = boundary_condition(x_left, y_left).to(device)
        u_right = boundary_condition(x_right, y_right).to(device)
        
        # 清零梯度
        optimizer.zero_grad()
        
        # 计算PDE残差损失
        pde_residual = model.compute_pde_residual(x_collocation, y_collocation, f_source)
        loss_pde = torch.mean(torch.square(pde_residual))
        
        # 计算边界条件损失
        u_pred_bottom = model(x_bottom, y_bottom)
        u_pred_top = model(x_top, y_top)
        u_pred_left = model(x_left, y_left)
        u_pred_right = model(x_right, y_right)
        
        loss_boundary = (
            torch.mean(torch.square(u_pred_bottom - u_bottom)) +
            torch.mean(torch.square(u_pred_top - u_top)) +
            torch.mean(torch.square(u_pred_left - u_left)) +
            torch.mean(torch.square(u_pred_right - u_right))
        )
        
        # 总损失
        loss = loss_pde + loss_boundary
        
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
                  f"PDE Loss: {loss_pde.item():.6f}, BC Loss: {loss_boundary.item():.6f}")
    
    return loss_history

def visualize_solution(model, domain_bounds, exact_solution=None, num_points=100):
    """
    可视化PINN解决方案
    
    参数:
    - model: 训练好的PINN模型
    - domain_bounds: 定义域边界 [x_min, x_max, y_min, y_max]
    - exact_solution: 精确解函数 (如果有)
    - num_points: 每个维度的点数
    """
    model.eval()  # 设置为评估模式
    
    # 解包定义域边界
    x_min, x_max, y_min, y_max = domain_bounds
    
    # 创建网格
    x = np.linspace(x_min, x_max, num_points)
    y = np.linspace(y_min, y_max, num_points)
    X, Y = np.meshgrid(x, y)
    
    # 准备输入数据
    X_flat = X.flatten().reshape(-1, 1)
    Y_flat = Y.flatten().reshape(-1, 1)
    
    # 转换为PyTorch张量
    x_tensor = torch.FloatTensor(X_flat).to(device)
    y_tensor = torch.FloatTensor(Y_flat).to(device)
    
    # 预测
    with torch.no_grad():
        u_pred = model(x_tensor, y_tensor).cpu().numpy()
    
    # 重塑为网格形状
    U_pred = u_pred.reshape(X.shape)
    
    # 创建图形
    fig = plt.figure(figsize=(15, 10))
    
    # 绘制预测解 - 3D表面图
    ax1 = fig.add_subplot(221, projection='3d')
    surf1 = ax1.plot_surface(X, Y, U_pred, cmap=cm.viridis)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('u(x,y)')
    ax1.set_title('PINN Predicted Solution (3D)')
    
    # 绘制预测解 - 2D等高线图
    ax2 = fig.add_subplot(222)
    contour1 = ax2.contourf(X, Y, U_pred, 50, cmap=cm.viridis)
    fig.colorbar(contour1, ax=ax2)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_title('PINN Predicted Solution (Contour)')
    
    # 如果有精确解，也绘制它
    if exact_solution is not None:
        U_exact = exact_solution(X, Y)
        
        # 绘制精确解 - 3D表面图
        ax3 = fig.add_subplot(223, projection='3d')
        surf2 = ax3.plot_surface(X, Y, U_exact, cmap=cm.viridis)
        ax3.set_xlabel('x')
        ax3.set_ylabel('y')
        ax3.set_zlabel('u(x,y)')
        ax3.set_title('Exact Solution (3D)')
        
        # 绘制精确解 - 2D等高线图
        ax4 = fig.add_subplot(224)
        contour2 = ax4.contourf(X, Y, U_exact, 50, cmap=cm.viridis)
        fig.colorbar(contour2, ax=ax4)
        ax4.set_xlabel('x')
        ax4.set_ylabel('y')
        ax4.set_title('Exact Solution (Contour)')
        
        # 计算误差
        error = np.abs(U_pred - U_exact)
        print(f"Mean Absolute Error: {np.mean(error):.6f}")
        print(f"Max Absolute Error: {np.max(error):.6f}")
        
        # 绘制误差图
        plt.figure(figsize=(10, 8))
        plt.contourf(X, Y, error, 50, cmap=cm.viridis)
        plt.colorbar()
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Absolute Error |u_pred - u_exact|')
        plt.savefig('pinn_poisson_error.png')
    
    plt.tight_layout()
    plt.savefig('pinn_poisson_solution.png')
    plt.show()
    
    return U_pred

def main():
    """
    主函数：设置并运行PINN求解泊松方程
    """
    # 定义域边界
    x_min, x_max = -1.0, 1.0  # x范围
    y_min, y_max = -1.0, 1.0  # y范围
    domain_bounds = [x_min, x_max, y_min, y_max]
    
    # 定义源项: f(x,y) = 8*pi^2*sin(2*pi*x)*sin(2*pi*y)
    def f_source(x, y):
        return 8 * np.pi**2 * torch.sin(2 * np.pi * x) * torch.sin(2 * np.pi * y)
    
    # 定义边界条件: u(x,y) = 0 on boundary
    def boundary_condition(x, y):
        return torch.zeros_like(x)
    
    # 定义精确解（用于比较）: u(x,y) = sin(2*pi*x)*sin(2*pi*y)
    def exact_solution(x, y):
        return np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    
    # 创建PINN模型
    model = PINN(num_layers=4, num_neurons=50)
    print(model)
    
    # 训练模型
    loss_history = train_pinn(
        model, 
        domain_bounds, 
        boundary_condition, 
        f_source,
        num_collocation_points=5000,
        num_boundary_points=1000,
        num_epochs=10000,
        learning_rate=0.001
    )
    
    # 绘制损失历史
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss History')
    plt.grid(True)
    plt.savefig('pinn_poisson_loss_history.png')
    plt.show()
    
    # 可视化解决方案
    U_pred = visualize_solution(model, domain_bounds, exact_solution)
    
    # 保存模型
    torch.save(model.state_dict(), 'pinn_poisson_model.pth')
    print("Model saved successfully!")

if __name__ == "__main__":
    main()

