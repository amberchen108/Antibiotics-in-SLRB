#!/usr/bin/env python
# coding: utf-8

# In[14]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from mpl_toolkits.axes_grid1 import make_axes_locatable
import scipy.stats as stats
import warnings
from sklearn.exceptions import ConvergenceWarning

# 忽略不影响最终出图的收敛警告
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==========================================
# 1. 数据加载与预处理
# ==========================================
file_path = r'C:\Users\Administrator\Desktop\predict model dataset.xlsx'
try:
    df = pd.read_excel(file_path)
except:
    df = pd.read_csv(r'C:\Users\Administrator\Desktop\predict model dataset.csv')

X = df.iloc[:, :-1] 
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 2. 定义四大模型 (名字已缩写为 BPNN)
# ==========================================
models = {
    'GBDT': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    'KNN': KNeighborsRegressor(n_neighbors=5),
    'BPNN': MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42)
}

def calculate_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-8))) * 100
    return r2, mse, rmse, mae, mape

# ==========================================
# 3. SCI 绘图全局参数设置
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
# 强制让 LaTeX 渲染的公式字体风格与 Times New Roman 保持一致
plt.rcParams['mathtext.fontset'] = 'stix' 
plt.rcParams['font.size'] = 14
plt.rcParams['axes.linewidth'] = 1.5

fig, axes = plt.subplots(2, 2, figsize=(16, 16))
axes = axes.flatten()

train_color = '#4DBBD5' # 训练集颜色 (青色)
test_color = '#E64B35'  # 测试集颜色 (砖红色)

subplot_labels = ['a', 'b', 'c', 'd']

# ==========================================
# 4. 训练、预测与绘图循环
# ==========================================
for idx, (name, model) in enumerate(models.items()):
    ax = axes[idx]
    
    model.fit(X_train_scaled, y_train)
    pred_train = model.predict(X_train_scaled)
    pred_test = model.predict(X_test_scaled)
    
    min_val = min(y.min(), pred_train.min(), pred_test.min()) * 0.9
    max_val = max(y.max(), pred_train.max(), pred_test.max()) * 1.1
    
    # 散点图
    ax.scatter(y_train, pred_train, facecolors='none', edgecolors=train_color, 
               s=60, alpha=0.8, label='Train data', zorder=2)
    ax.scatter(y_test, pred_test, facecolors=test_color, edgecolors='black', 
               s=60, alpha=0.9, label='Test data', zorder=3)
    
    # 1:1 基准线
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1.5, zorder=1, label='1:1 Line')
    
    # 拟合线
    slope_tr, intercept_tr, _, _, _ = stats.linregress(y_train, pred_train)
    ax.plot(y_train, slope_tr * y_train + intercept_tr, color=train_color, linestyle='-', lw=2, zorder=4, label='Train Fit')
    slope_te, intercept_te, _, _, _ = stats.linregress(y_test, pred_test)
    ax.plot(y_test, slope_te * y_test + intercept_te, color=test_color, linestyle='-', lw=2, zorder=5, label='Test Fit')

    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_xlabel('Measured Antibiotic conc. (ng/L)', fontweight='bold')
    ax.set_ylabel('Predicted Antibiotic conc. (ng/L)', fontweight='bold')
    ax.tick_params(axis='both', which='major', direction='in', length=6, width=1.5)
    
    # 左上角子图编号 (a)(b)(c)(d)
    ax.text(0.03, 0.97, subplot_labels[idx], transform=ax.transAxes, 
            fontweight='bold', fontsize=20, verticalalignment='top', zorder=10)
    
    # 边际直方图
    divider = make_axes_locatable(ax)
    ax_histx = divider.append_axes("top", size="18%", pad=0.1, sharex=ax)
    ax_histy = divider.append_axes("right", size="18%", pad=0.1, sharey=ax)
    
    ax_histx.hist(y_train, bins=20, color=train_color, alpha=0.4, edgecolor='black', linewidth=0.5)
    ax_histx.hist(y_test, bins=20, color=test_color, alpha=0.6, edgecolor='black', linewidth=0.5)
    ax_histx.tick_params(axis="x", labelbottom=False, direction='in')
    
    ax_histy.hist(pred_train, bins=20, color=train_color, alpha=0.4, orientation='horizontal', edgecolor='black', linewidth=0.5)
    ax_histy.hist(pred_test, bins=20, color=test_color, alpha=0.6, orientation='horizontal', edgecolor='black', linewidth=0.5)
    ax_histy.tick_params(axis="y", labelleft=False, direction='in')

    for spine in ['top', 'right']:
        ax_histx.spines[spine].set_visible(False)
        ax_histy.spines[spine].set_visible(False)
        
    # 处理带有空格的模型名称
    name_math = name.replace(" ", r"\ ")
    
    r2, mse, rmse, mae, mape = calculate_metrics(y_test, pred_test)
    metrics_text = (f'$\\mathbf{{Model:\\ {name_math}}}$\n'
                    f'---------------------\n'
                    f'$R^2$: {r2:.3f}\n'
                    f'MSE: {mse:.1f}\n'
                    f'RMSE: {rmse:.1f}\n'
                    f'MAE: {mae:.1f}\n'
                    f'MAPE: {mape:.1f}%')
    
    ax.text(0.96, 0.04, metrics_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'), zorder=10)
    
    # 图例
    if idx == 0:
        ax.legend(loc='lower right', bbox_to_anchor=(0.96, 0.38), frameon=False, fontsize=11)

# ==========================================
# 5. 保存并输出为 SVG 格式
# ==========================================
plt.subplots_adjust(wspace=0.3, hspace=0.3)
# 将 format 改为了 'svg'，文件后缀也改为了 .svg
plt.savefig('Figure_4.svg', format='svg', bbox_inches='tight')
plt.show()


# In[19]:


import shap
import matplotlib.pyplot as plt

# ==========================================
# 6. SHAP 解释性分析 (针对 BPNN)
# ==========================================

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False 
# 确保数学模式（角标）使用的字体也贴近 Times 风格
plt.rcParams['mathtext.fontset'] = 'stix'

# 初始化 SHAP 解释器
explainer = shap.KernelExplainer(models['BPNN'].predict, shap.sample(X_train_scaled, 50))
shap_values = explainer.shap_values(X_test_scaled)

# --- 核心修改 1：处理特征名称，添加右下角角标 ---
# 利用 LaTeX 语法：下划线 _ 表示下标
formatted_features = []
for col in X.columns:
    new_col = col
    if 'BOD5' in new_col:
        new_col = new_col.replace('BOD5', 'BOD$_5$')
    if 'NH3-N' in new_col:  # 注意：如果你之前数据列名是 NH3-H，请这里对应改成 NH3-H
        new_col = new_col.replace('NH3-N', 'NH$_3$-N')
    # 如果还有其他需要下标的，比如 NO3-N，可以继续加：
    # if 'NO3' in new_col:
    #     new_col = new_col.replace('NO3', 'NO$_3$')
    formatted_features.append(new_col)

# --- A. 绘制 SHAP Summary Plot ---
plt.figure(figsize=(10, 8))

# 核心修改 2：使用 cmap="viridis" 替换默认配色，并传入带角标的特征名
shap.summary_plot(shap_values, X_test_scaled, 
                  feature_names=formatted_features, 
                  cmap="viridis",  # 这就是图2中的深紫-绿-黄渐变色
                  show=False)

# 美化：修改坐标轴标签和字体
plt.xlabel('SHAP value (impact on model output)', fontsize=14, fontweight='bold')
plt.title('Feature Importance & Impact - BPNN Model', fontsize=16, fontweight='bold', pad=20)
plt.tick_params(labelsize=12)

# 保存为矢量图
plt.savefig('SHAP_Summary_Plot_Optimized.svg', format='svg', bbox_inches='tight', dpi=300)
plt.show()


# In[27]:


import shap
import statsmodels.api as sm
from scipy.stats import gaussian_kde
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 6. SHAP 解释性分析 (针对表现最好的 BPNN 模型)
# ==========================================
print("正在计算 SHAP 值，这可能需要一点时间...")

# 1. 确保全局字体设置正确 (Times New Roman 和可编辑 SVG)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False 
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['svg.fonttype'] = 'path'

# 2. 初始化 SHAP 解释器
explainer = shap.KernelExplainer(models['BPNN'].predict, shap.sample(X_train_scaled, 50))
shap_values = explainer.shap_values(X_test_scaled)

# 3. 获取特征重要性排序，准备绘制 3x3 九宫格
num_features = X.shape[1]
top_idx = np.argsort(np.abs(shap_values).mean(0))[::-1][:num_features]
feature_names_raw = X.columns

# 4. 创建 3 行 3 列的画布
fig, axes = plt.subplots(3, 3, figsize=(18, 16))
axes = axes.flatten()

for i in range(len(axes)):
    ax = axes[i]
    
    # 隐藏多余的空白子图
    if i >= num_features:
        ax.axis('off')
        continue
        
    idx = top_idx[i]
    raw_name = feature_names_raw[idx]
    
    # --- 核心修改：处理上下标与添加单位 ---
    # 第一步：处理上下标
    if 'BOD5' in raw_name:
        base_name = raw_name.replace('BOD5', 'BOD$_5$')
    elif 'NH3-N' in raw_name or 'NH3-H' in raw_name: 
        base_name = raw_name.replace('NH3-N', 'NH$_3$-N').replace('NH3-H', 'NH$_3$-H')
    else:
        base_name = raw_name
        
    # 第二步：根据变量名添加对应的单位
    if raw_name == 'WT':
        # 使用 matplotlib 标准符号确保 Times 字体下完美渲染摄氏度
        feature_name = f"{base_name} ($^\\circ$C)"
    elif raw_name == 'pH':
        feature_name = base_name  # pH 无单位
    else:
        # 其余因子添加 ng/L (如需改成 mg/L 请直接修改这里)
        feature_name = f"{base_name} (ng/L)"
        
    # 提取当前特征的 X 原始值和对应的 SHAP 值
    x_vals = X_test.iloc[:, idx].values
    y_vals = shap_values[:, idx]
    
    # --- 密度着色 ---
    try:
        xy = np.vstack([x_vals, y_vals])
        z = gaussian_kde(xy)(xy)
        sort_idx = z.argsort()
        x_vals_sorted = x_vals[sort_idx]
        y_vals_sorted = y_vals[sort_idx]
        z_sorted = z[sort_idx]
    except:
        x_vals_sorted = x_vals
        y_vals_sorted = y_vals
        z_sorted = np.abs(y_vals)

    # 绘制散点图
    scatter = ax.scatter(x_vals_sorted, y_vals_sorted, c=z_sorted, cmap='viridis', 
                         s=35, alpha=0.85, edgecolors='none', zorder=2)
    
    # --- LOWESS 平滑曲线 ---
    lowess = sm.nonparametric.lowess(y_vals, x_vals, frac=0.4)
    ax.plot(lowess[:, 0], lowess[:, 1], color='#2CA02C', lw=2.5, 
            label='LOWESS Curve', zorder=3) 
    
    # 添加基准线
    ax.axhline(0, color='black', linestyle='-.', lw=1.2, alpha=0.7, 
               label='SHAP = 0', zorder=1)
    
    # --- 坐标轴和边框格式化 (应用了带单位的新 feature_name) ---
    ax.set_xlabel(feature_name, fontsize=14, fontweight='bold')
    ax.set_ylabel('SHAP main effect value', fontsize=14, fontweight='bold')
    
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, length=5, width=1.5)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    
    if i == 0:
        ax.scatter([], [], c='gray', s=35, label='SHAP values') 
        ax.legend(loc='best', frameon=True, edgecolor='black', fontsize=11, 
                  facecolor='white', framealpha=0.9)

# 调整间距
plt.subplots_adjust(wspace=0.35, hspace=0.3)

# 保存
plt.savefig('SHAP_Dependence_Plots_With_Units.svg', format='svg', bbox_inches='tight', dpi=300)
plt.show()

print("带单位的 9宫格 SHAP 依赖图已成功保存为 SVG 矢量图！")


# In[33]:


import shap
import statsmodels.api as sm
from scipy.stats import gaussian_kde
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 6. SHAP 解释性分析 (终极复合版：左侧 Summary + 右侧九宫格)
# ==========================================
print("正在计算并拼合大图，请稍候...")

# 1. SCI 字体与终极防乱码设定
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False 
plt.rcParams['mathtext.fontset'] = 'stix'
# 极其关键：将字体渲染为图形路径，防止被 WPS 和 Word 强行替换或变糊！
plt.rcParams['svg.fonttype'] = 'path' 

# 2. 计算 SHAP 值
explainer = shap.KernelExplainer(models['BPNN'].predict, shap.sample(X_train_scaled, 50))
shap_values = explainer.shap_values(X_test_scaled)

num_features = X.shape[1]
top_idx = np.argsort(np.abs(shap_values).mean(0))[::-1][:num_features]
feature_names_raw = X.columns

# 3. 创建复合大画布 (宽度 24，高度 13，确保不拥挤)
fig = plt.figure(figsize=(24, 13))

# 创建 3 行 4 列的网格。第 0 列给 Summary，第 1~3 列给 9宫格
gs = fig.add_gridspec(3, 4, wspace=0.35, hspace=0.45)

# ==========================================
# 模块 (A): 左侧绘制 SHAP Summary Plot
# ==========================================
# 占据所有行，第 0 列
ax_summary = fig.add_subplot(gs[:, 0]) 
plt.sca(ax_summary) # 强制要求 SHAP 库画在当前指定的子图上

# 提前格式化 Summary 图的特征名称（只加角标，通常总览图不带详细单位）
formatted_features_summary = []
for raw_name in feature_names_raw:
    if 'BOD5' in raw_name:
        base = raw_name.replace('BOD5', 'BOD$_5$')
    elif 'NH3-N' in raw_name or 'NH3-H' in raw_name: 
        base = raw_name.replace('NH3-N', 'NH$_3$-N').replace('NH3-H', 'NH$_3$-H')
    else:
        base = raw_name
    formatted_features_summary.append(base)

# plot_size=None 是核心，防止 shap 库擅自修改我们设定好的复合画布比例
shap.summary_plot(shap_values, X_test_scaled, feature_names=formatted_features_summary, 
                  cmap="viridis", show=False, plot_size=None)

ax_summary.set_xlabel('SHAP value (impact on model output)', fontsize=14, fontweight='bold')
ax_summary.tick_params(labelsize=12)
ax_summary.set_title('A', fontsize=18, fontweight='bold', pad=20, loc='center')


# ==========================================
# 模块 (B): 右侧绘制 9宫格 Dependence Plots
# ==========================================
for i in range(9):
    # 计算右侧 3x3 矩阵在整个 3x4 网格里的位置
    row = i // 3
    col = i % 3 + 1  # 列从第 1 列开始，到第 3 列
    
    ax = fig.add_subplot(gs[row, col])
    
    # 若不足 9 个特征则隐藏空白框
    if i >= num_features:
        ax.axis('off')
        continue
        
    idx = top_idx[i]
    raw_name = feature_names_raw[idx]
    
    # 处理上下标
    if 'BOD5' in raw_name:
        base_name = raw_name.replace('BOD5', 'BOD$_5$')
    elif 'NH3-N' in raw_name or 'NH3-H' in raw_name: 
        base_name = raw_name.replace('NH3-N', 'NH$_3$-N').replace('NH3-H', 'NH$_3$-H')
    else:
        base_name = raw_name
        
    # 添加单位
    if raw_name == 'WT':
        feature_name = f"{base_name} ($^\\circ$C)"
    elif raw_name == 'pH':
        feature_name = base_name 
    else:
        feature_name = f"{base_name} (ng/L)"
        
    x_vals = X_test.iloc[:, idx].values
    y_vals = shap_values[:, idx]
    
    # 密度着色计算
    try:
        xy = np.vstack([x_vals, y_vals])
        z = gaussian_kde(xy)(xy)
        sort_idx = z.argsort()
        x_vals_sorted = x_vals[sort_idx]
        y_vals_sorted = y_vals[sort_idx]
        z_sorted = z[sort_idx]
    except:
        x_vals_sorted = x_vals
        y_vals_sorted = y_vals
        z_sorted = np.abs(y_vals)

    # 散点图
    scatter = ax.scatter(x_vals_sorted, y_vals_sorted, c=z_sorted, cmap='viridis', 
                         s=35, alpha=0.85, edgecolors='none', zorder=2)
    
    # LOWESS 曲线
    lowess = sm.nonparametric.lowess(y_vals, x_vals, frac=0.4)
    ax.plot(lowess[:, 0], lowess[:, 1], color='#2CA02C', lw=2.5, 
            label='LOWESS Curve', zorder=3) 
    
    ax.axhline(0, color='black', linestyle='-.', lw=1.2, alpha=0.7, label='SHAP = 0', zorder=1)
    
    # 边框和轴标签格式化
    ax.set_xlabel(feature_name, fontsize=14, fontweight='bold')
    ax.set_ylabel('SHAP main effect value', fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, length=5, width=1.5)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    
    # 仅在九宫格的第一个子图中显示图例
    if i == 0:
        ax.scatter([], [], c='gray', s=35, label='SHAP values') 
        ax.legend(loc='best', frameon=True, edgecolor='black', fontsize=11, facecolor='white', framealpha=0.9)
        
    # 在九宫格第一行的中间那张图上，加上模块 (B) 的大标题
    if i == 1:
         ax.set_title('B', fontsize=18, fontweight='bold', pad=20, loc='center')

# ==========================================
# 保存终极成图
# ==========================================
plt.savefig('Figure_5_SHAP_Ultimate_Combined.svg', format='svg', bbox_inches='tight', dpi=300)
plt.show()

print("大功告成！完美排版的 SVG 终极大图已生成！")


# In[28]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==========================================
# 1. 快速重载数据与训练模型
# ==========================================
file_path = r'C:\Users\Administrator\Desktop\predict model dataset.xlsx'
try:
    df = pd.read_excel(file_path)
except:
    df = pd.read_csv(r'C:\Users\Administrator\Desktop\predict model dataset.csv')

X = df.iloc[:, :-1] 
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

bpnn_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42)
bpnn_model.fit(X_train_scaled, y_train)

# ==========================================
# 2. 绘制 SCI 终极美化版敏感性分析大图
# ==========================================
print("正在生成终极美化版敏感性分析大图，请稍候...")

# 终极防乱码与字体设定
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False 
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['svg.fonttype'] = 'path'

# 【已删除报错的全局图例加粗代码】

param_settings = {
    'TN': {'std': 2.0},
    'NH3-N': {'std': 2.0},
    'BOD5': {'std': 10.0},
    'TOC': {'std': 5.0},
    'COD': {'std': 40.0},
    'TP': {'std': 0.4},
    'pH': {'std': [6.0, 9.0]},  # pH 为范围区间
    'DO': {'std': 2.0},
    'WT': {'std': None} 
}

# 使用 75% 分位数作为背景，模拟高风险水质
baseline_X = X_train.quantile(0.75).values 
features_list = list(X.columns)

fig, axes = plt.subplots(3, 3, figsize=(18, 14)) 
axes = axes.flatten()
subplot_labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i']

# 设定生态风险警戒线阈值
RISK_THRESHOLD = 232.66 

for i, ax in enumerate(axes):
    if i >= len(features_list):
        ax.axis('off')
        continue
        
    col_name = features_list[i]
    dict_key = col_name
    if 'NH3' in col_name:
        dict_key = 'NH3-N'
    elif 'Tem' in col_name or 'WT' in col_name:
        dict_key = 'WT'
        
    if dict_key not in param_settings:
        continue
        
    settings = param_settings[dict_key]
    std_val = settings['std']
    
    col_idx = features_list.index(col_name)
    
    # 智能扩展 X 轴，确保绿线必定能画出来
    actual_min = X.iloc[:, col_idx].min()
    actual_max = X.iloc[:, col_idx].max()
    
    plot_min = actual_min
    plot_max = actual_max
    
    if std_val is not None:
        if isinstance(std_val, list): 
            plot_min = min(plot_min, min(std_val))
            plot_max = max(plot_max, max(std_val))
        else:
            plot_min = min(plot_min, std_val)
            plot_max = max(plot_max, std_val)

    padding = (plot_max - plot_min) * 0.05
    x_start = plot_min - padding
    x_end = plot_max + padding
    
    # 生成 200 个点让曲线更丝滑
    feat_range = np.linspace(x_start, x_end, 200)
    X_synth = np.tile(baseline_X, (200, 1))
    X_synth[:, col_idx] = feat_range
    
    X_synth_df = pd.DataFrame(X_synth, columns=features_list)
    X_synth_scaled = scaler.transform(X_synth_df)
    y_pred = bpnn_model.predict(X_synth_scaled)
    
    # 计算 LOWESS 平滑
    lowess = sm.nonparametric.lowess(y_pred, feat_range, frac=0.4)
    x_smooth = lowess[:, 0]
    y_smooth = lowess[:, 1]
    
    # --- 绘图模块 ---
    ax.fill_between(feat_range, y_pred * 0.95, y_pred * 1.05, 
                   color='#1F77B4', alpha=0.15, label='Simulation Range' if i==0 else "")
    ax.plot(x_smooth, y_smooth, color='#1F77B4', lw=3.5, zorder=4, label='Predicted Conc.' if i==0 else "")
    
    # 绘制国家标准线 
    if std_val is not None:
        if isinstance(std_val, list):
            ax.axvline(std_val[0], color='#2CA02C', linestyle='--', lw=2.5, zorder=3, label='National Standard' if i==0 else "")
            ax.axvline(std_val[1], color='#2CA02C', linestyle='--', lw=2.5, zorder=3)
        else:
            ax.axvline(std_val, color='#2CA02C', linestyle='--', lw=2.5, zorder=3, label='National Standard' if i==0 else "")
        
    ax.axhline(RISK_THRESHOLD, color='#E64B35', linestyle='-', lw=2.5, zorder=5, label=f'Risk Threshold ({RISK_THRESHOLD} ng/L)' if i==0 else "")
    
    # === 核心逻辑：精准寻找真正的平滑线相交点 ===
    if np.max(y_smooth) >= RISK_THRESHOLD and np.min(y_smooth) <= RISK_THRESHOLD:
        diff = y_smooth - RISK_THRESHOLD
        crossings = np.where(np.diff(np.sign(diff)))[0]
        
        for cross_idx in crossings:
            x1, x2 = x_smooth[cross_idx], x_smooth[cross_idx+1]
            y1, y2 = y_smooth[cross_idx], y_smooth[cross_idx+1]
            
            # 线性插值
            x_cross = x1 + (RISK_THRESHOLD - y1) * (x2 - x1) / (y2 - y1)
            
            # 高级交点标志 (白底红边圆点)
            ax.plot(x_cross, RISK_THRESHOLD, marker='o', markersize=9, 
                    markerfacecolor='white', markeredgecolor='#E64B35', markeredgewidth=2.5, 
                    zorder=10, label='Risk crossing point' if (i==0 and cross_idx==crossings[0]) else "")
            
            # 高级悬浮数字
            ax.text(x_cross, RISK_THRESHOLD + (np.max(y_pred)-np.min(y_pred))*0.04, f'{x_cross:.2f}', 
                    color='#E64B35', fontsize=11, fontweight='bold', family='serif', 
                    ha='center', va='bottom', zorder=11,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85))

    # 添加实际数据点支撑
    ax.scatter(X_test.iloc[:, col_idx], y_test, color='#440154', alpha=0.2, s=20, zorder=2)
    
    # 坐标轴和边框格式化 
    if 'BOD5' in col_name:
        x_label_name = col_name.replace('BOD5', 'BOD$_5$')
    elif 'NH3-N' in col_name or 'NH3-H' in col_name: 
        x_label_name = col_name.replace('NH3-N', 'NH$_3$-N').replace('NH3-H', 'NH$_3$-H')
    else:
        x_label_name = col_name
        
    ax.set_xlabel(x_label_name, fontsize=16, fontweight='bold', family='serif')
    ax.set_ylabel('Predicted Antibiotic conc. (ng/L)', fontsize=14, fontweight='bold', family='serif')
    
    ax.set_xlim(x_start, x_end)
    
    y_max_plot = max(np.max(y_pred) * 1.15, RISK_THRESHOLD * 1.25)
    y_min_plot = min(np.min(y_pred) * 0.9, 0)
    ax.set_ylim(y_min_plot, y_max_plot)
    
    ax.text(-0.15, 1.05, subplot_labels[i], transform=ax.transAxes, fontweight='bold', fontsize=18, va='top')
            
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, length=6, width=1.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    
    # === 顶刊高级感图例美化 (修复版) ===
    if i == 0:
        ax.scatter([], [], color='#440154', alpha=0.3, s=25, label='Actual Test Data') 
        # 使用 prop 字典局部控制图例字体加粗，兼容所有版本
        leg = ax.legend(loc='upper left', frameon=True, edgecolor='none', 
                        facecolor='white', framealpha=0.75, 
                        borderpad=0.8, labelspacing=0.6, handletextpad=0.8,
                        prop={'family': 'serif', 'weight': 'bold', 'size': 10})
        leg.get_frame().set_linewidth(0.0)

# 调整排版
plt.subplots_adjust(wspace=0.3, hspace=0.3)
plt.savefig('Figure_6_Final_Ultimate_Risk_Analysis.svg', format='svg', bbox_inches='tight', dpi=300)
plt.show()

print("图表重新生成完毕！所有报错已解决！")


# In[ ]:




