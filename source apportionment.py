#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler
import matplotlib.patches as mpatches

# ==========================================
# 0. 全局字体设置：严格指定为 Times New Roman
# ==========================================
plt.rcParams['font.family'] = 'Times New Roman'

# ==========================================
# 1. 读取并清洗数据
# ==========================================
df = pd.read_excel(r'C:\Users\Administrator\Desktop\antibiotics_data.xlsx')
antibiotics = ['OFX', 'CIP', 'OTC', 'TCH', 'TAP', 'CAP', 'ERY', 'ROX', 'SMZ', 'SD', 'AMP', 'AMO']

for col in antibiotics:
    df[col] = df[col].astype(str).str.replace('`', '').str.replace("'", "")
    df[col] = pd.to_numeric(df[col], errors='coerce')
df[antibiotics] = df[antibiotics].fillna(0)

df_main = df[df['River_Type'] == 'Mainstream'].copy()
df_trib = df[df['River_Type'] == 'Tributary'].copy()

# ==========================================
# 2. 参数、重命名与高级紫色系配色
# ==========================================
n_factors = 5

source_names = [
    'WWTP (Sewage)',
    'Medical wastewater',
    'Mixed Domestic & Medical',
    'Pharmaceutical wastewater',
    'Livestock breeding'
]

color_mapping = {
    'WWTP (Sewage)': '#40204D',
    'Medical wastewater': '#734C81',
    'Mixed Domestic & Medical': '#AE84BE',
    'Pharmaceutical wastewater': '#D7C3DF',
    'Livestock breeding': '#F4ECF4'
}
ordered_colors = [color_mapping[name] for name in source_names]

main_rename_dict = {
    'Factor 1': 'WWTP (Sewage)', 'Factor 3': 'Medical wastewater',
    'Factor 2': 'Mixed Domestic & Medical', 'Factor 5': 'Pharmaceutical wastewater',
    'Factor 4': 'Livestock breeding'
}

trib_rename_dict = {
    'Factor 5': 'WWTP (Sewage)', 'Factor 2': 'Medical wastewater',
    'Factor 3': 'Mixed Domestic & Medical', 'Factor 1': 'Pharmaceutical wastewater',
    'Factor 4': 'Livestock breeding'
}

# ==========================================
# 3. 核心计算函数
# ==========================================
def get_nmf_results(data_subset, rename_dict):
    X = data_subset[antibiotics]
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = NMF(n_components=n_factors, init='nndsvd', random_state=42, max_iter=5000)
    W = model.fit_transform(X_scaled) 
    H = model.components_              
    
    factor_labels = [f'Factor {i+1}' for i in range(n_factors)]
    
    # --- 计算 H 矩阵 (成分谱 percentage of species) ---
    W_sum = W.sum(axis=0)
    species_mass = W_sum[:, np.newaxis] * H
    species_percent = (species_mass / species_mass.sum(axis=0)) * 100
    df_H = pd.DataFrame(species_percent, index=factor_labels, columns=antibiotics)
    df_H = df_H.rename(index=rename_dict).reindex(source_names)
    
    # --- 计算 W 矩阵 (总贡献率) ---
    avg_W = W.mean(axis=0)
    series_W = pd.Series(avg_W, index=factor_labels)
    series_W = series_W.rename(rename_dict).reindex(source_names)
    percent_W = (series_W / series_W.sum()) * 100
    
    return df_H, percent_W

H_main, W_main = get_nmf_results(df_main, main_rename_dict)
H_trib, W_trib = get_nmf_results(df_trib, trib_rename_dict)

# ==========================================
# 4. 绘制终极大图 (1行3列布局：a, b, c 并排)
# ==========================================
# 设置画布足够宽，保证三张图在一起不拥挤
fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))
fig.patch.set_facecolor('white')

# 生成统一的图例对象
legend_patches = [mpatches.Patch(color=color_mapping[name], label=name) for name in source_names]
legend_kwargs = {
    'handles': legend_patches, 
    'loc': 'upper center', # 放在顶部中间
    'ncol': 2,             # 图例分成两列，节省垂直空间
    'fontsize': 11, 
    'frameon': False       # 去掉图例的边框，更显高级
}

# --- 绘制 Fig 3a (干流成分谱) ---
H_main.T.plot(kind='bar', stacked=True, ax=axes[0], color=ordered_colors, width=0.6)
axes[0].set_title("a. Songhua River (Mainstream)", fontsize=15, fontweight='bold', pad=15)
axes[0].set_ylabel("Percentage of Species (%)", fontsize=13)

# --- 绘制 Fig 3b (支流成分谱) ---
H_trib.T.plot(kind='bar', stacked=True, ax=axes[1], color=ordered_colors, width=0.6)
axes[1].set_title("b. Yitong River (Tributary)", fontsize=15, fontweight='bold', pad=15)
axes[1].set_ylabel("Percentage of Species (%)", fontsize=13)

# --- 绘制 Fig 3c (源贡献对比堆积柱状图) ---
df_compare = pd.DataFrame({'Mainstream': W_main, 'Tributary': W_trib})
df_compare.T.plot(kind='bar', stacked=True, color=ordered_colors, ax=axes[2], width=0.45)
axes[2].set_title("c. Source Contribution Comparison", fontsize=15, fontweight='bold', pad=15)
axes[2].set_ylabel("Source Contribution (%)", fontsize=13)

# 在 Fig 3c 柱子中央标注百分比数值
for i, c in enumerate(axes[2].containers):
    # 前两个深色块用白字，后面的浅色块用黑字
    text_color = 'white' if i < 2 else 'black' 
    labels = [f'{v.get_height():.1f}%' if v.get_height() > 3 else '' for v in c]
    axes[2].bar_label(c, labels=labels, label_type='center', fontsize=12, fontweight='bold', color=text_color)

# --- 统一格式化与添加独立图例 ---
for ax in axes:
    ax.set_facecolor('white')
    ax.tick_params(axis='both', labelsize=12)
    
    # 巧妙留白：Y轴拉高到 130，但刻度只画到 100，给图例腾出位置
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100]) 
    
    # 为每张子图单独添加图例
    ax.legend(**legend_kwargs)
    
    # a图和b图的X轴标签需要倾斜，c图不需要
    if ax != axes[2]:
        ax.tick_params(axis='x', rotation=45)
    else:
        ax.tick_params(axis='x', rotation=0)

plt.tight_layout()
# 导出终极版 SVG 矢量图
plt.savefig('Fig3_Complete_Panel_TimesNewRoman.svg', format='svg')
plt.show()

print("一整套包含独立图例的 Times New Roman 格式图纸已生成完毕！")
# ==========================================
# 5. 在控制台输出并保存具体数据表格
# ==========================================

print("\n" + "="*70)
print("【数据表 1】松花江干流 (Mainstream) - 源成分谱 (%) -> 对应 Fig 3a")
print("-" * 70)
print(H_main.round(1))

print("\n" + "="*70)
print("【数据表 2】伊通河支流 (Tributary) - 源成分谱 (%) -> 对应 Fig 3b")
print("-" * 70)
print(H_trib.round(1))

print("\n" + "="*70)
print("【数据表 3】干支流污染源【总体贡献率】对比 (%) -> 对应 Fig 3c")
print("（用于支撑你论文最后几段的宏观结论）")
print("-" * 70)
print(df_compare.round(1))
print("="*70 + "\n")

# 贴心功能：自动将这些数据导出为一个带有 3 个 Sheet 标签的 Excel 文件
try:
    with pd.ExcelWriter(r'C:\Users\Administrator\Desktop\PMF_Results_Data.xlsx') as writer:
        H_main.round(1).to_excel(writer, sheet_name='Fig3a_Mainstream_Profiles')
        H_trib.round(1).to_excel(writer, sheet_name='Fig3b_Tributary_Profiles')
        df_compare.round(1).to_excel(writer, sheet_name='Fig3c_Contributions')
    print("✅ 太棒了！所有详细数据已成功保存到你的桌面：'PMF_Results_Data.xlsx'，写论文时请直接参考该表格！")
except Exception as e:
    print(f"Excel 导出失败，请检查桌面是否已打开同名文件。报错信息：{e}")


# In[ ]:




