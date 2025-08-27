import os
import numpy as np
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# 创建保存图片的文件夹
os.makedirs('image', exist_ok=True)

# 设置绘图风格
plt.style.use('seaborn-v0_8-ticks')
sns.set_palette('colorblind')
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12


# 1. 模型指标展示图（单模型多模态）
def plot_model_metrics(metrics, modalities=['sMRI', 'sMRI+DTI']):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics_list = ['MAE', 'RMSE', 'PCC']
    metric_labels = {
        'MAE': 'Mean Absolute Error (years)',
        'RMSE': 'Root Mean Squared Error (years)',
        'PCC': 'Pearson Correlation Coefficient'
    }
    color = '#ff7f0e'

    for i, metric in enumerate(metrics_list):
        x = np.arange(len(modalities))
        width = 0.5
        vals = [metrics[mod][metric][0] for mod in modalities]
        err = [metrics[mod][metric][1] for mod in modalities]

        # 绘制柱状图
        bars = axes[i].bar(x, vals, width, yerr=err,
                           label='Proposed Model', capsize=5, color=color)

        # 添加数值标签
        for bar, val, err in zip(bars, vals, err):
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width() / 2., height + 0.05 * max(vals),
                         f'{val:.2f}±{err:.2f}',
                         ha='center', va='bottom', fontweight='bold')

        # 坐标轴设置
        axes[i].set_title(f'{metric}', fontweight='bold')
        axes[i].set_xlabel('Imaging Modalities', fontweight='bold')
        axes[i].set_ylabel(metric_labels[metric], fontweight='bold')
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(modalities)

        # 设置Y轴范围（留有余地）
        if metric in ['MAE', 'RMSE']:
            axes[i].set_ylim(0, max(vals) * 1.2)
        elif metric == 'PCC':
            axes[i].set_ylim(0.7, 1.0)
            axes[i].set_yticks(np.arange(0.7, 1.01, 0.05))

        axes[i].grid(axis='y', linestyle='--', alpha=0.7)
        axes[i].legend()

    plt.tight_layout()
    plt.savefig('image/model_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()


# 2. 年龄预测散点图（实际年龄 vs 预测年龄）
def plot_age_scatter(true_ages, pred_ages, title='Age Prediction (Proposed Model)'):
    fig, ax = plt.subplots(figsize=(10, 8))

    # 计算统计指标
    slope, intercept, r_value, p_value, std_err = stats.linregress(true_ages, pred_ages)
    mae = np.mean(np.abs(pred_ages - true_ages))
    rmse = np.sqrt(np.mean((pred_ages - true_ages) ** 2))

    # 散点图
    sns.scatterplot(x=true_ages, y=pred_ages, alpha=0.6, s=50,
                    color='#2ca02c', label='Subjects')

    # 回归线
    ax.plot(true_ages, intercept + slope * true_ages, 'r--',
            label=f'R = {r_value:.3f}, MAE = {mae:.2f} years')

    # 参考线（y=x）
    min_age = min(true_ages.min(), pred_ages.min())
    max_age = max(true_ages.max(), pred_ages.max())
    ax.plot([min_age, max_age], [min_age, max_age], 'k--', alpha=0.3, label='Ideal (y=x)')

    # 坐标轴设置
    ax.set_xlabel('Chronological Age (years)', fontweight='bold')
    ax.set_ylabel('Predicted Brain Age (years)', fontweight='bold')
    ax.set_title(title, fontweight='bold')

    # 设置刻度间隔
    age_range = max_age - min_age
    tick_interval = 5 if age_range <= 50 else 10
    ax.set_xticks(np.arange(np.floor(min_age), np.ceil(max_age) + 1, tick_interval))
    ax.set_yticks(np.arange(np.floor(min_age), np.ceil(max_age) + 1, tick_interval))

    # 添加网格和图例
    ax.grid(linestyle='--', alpha=0.7)
    ax.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('image/age_prediction_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()


# 3. 超参数敏感性分析图（以注意力头数为例）
def plot_hyperparameter_sensitivity(hyper_params, metrics, param_name='Attention Heads'):
    fig, ax = plt.subplots(figsize=(10, 6))

    # 提取均值和标准差
    means = [m[0] for m in metrics]
    stds = [m[1] for m in metrics]

    # 绘制曲线
    ax.plot(hyper_params, means, 'o-', color='#d62728', markersize=8,
            label=f'Mean MAE ± Std')
    ax.fill_between(hyper_params,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    color='#d62728', alpha=0.2)

    # 添加数值标签
    for x, mean, std in zip(hyper_params, means, stds):
        ax.text(x, mean + 0.1 * max(stds), f'{mean:.2f}±{std:.2f}',
                ha='center', va='bottom', fontsize=10)

    # 坐标轴设置
    ax.set_xlabel(param_name, fontweight='bold')
    ax.set_ylabel('Mean Absolute Error (years)', fontweight='bold')
    ax.set_title(f'Sensitivity to {param_name}', fontweight='bold')

    # 设置刻度
    ax.set_xticks(hyper_params)
    ax.set_ylim(min(means) - 0.5, max(means) + 0.5)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))  # Y轴间隔0.2

    # 添加网格和图例
    ax.grid(linestyle='--', alpha=0.7)
    ax.legend()

    plt.tight_layout()
    plt.savefig(f'image/{param_name}_sensitivity.png', dpi=300, bbox_inches='tight')
    plt.show()


# 4. EAD分布箱线图（不同疾病组）
def plot_ead_boxplot(ead_data, groups=['NC', 'MCI', 'AD']):
    fig, ax = plt.subplots(figsize=(10, 6))

    # 绘制箱线图和散点
    sns.boxplot(data=ead_data, palette=['#1f77b4', '#ff7f0e', '#2ca02c'], ax=ax,
                showmeans=True, meanprops={"marker": "o", "markerfacecolor": "white"})
    sns.stripplot(data=ead_data, color='k', alpha=0.5, size=4, ax=ax, jitter=True)

    # 计算并添加统计值
    stats_text = []
    for i, data in enumerate(ead_data):
        mean = np.mean(data)
        std = np.std(data)
        stats_text.append(f'{groups[i]}: {mean:.2f}±{std:.2f}')
        # 在箱线图上方添加均值标签
        ax.text(i, ax.get_ylim()[1] * 0.95, f'Mean: {mean:.2f}',
                ha='center', va='top', fontweight='bold')

    # 坐标轴设置
    ax.set_xticklabels(groups, fontweight='bold')
    ax.set_ylabel('Estimated Age Difference (EAD, years)', fontweight='bold')
    ax.set_title('EAD Distribution Across Diagnostic Groups', fontweight='bold')

    # 设置Y轴刻度
    y_min, y_max = ax.get_ylim()
    ax.set_yticks(np.arange(round(y_min), round(y_max) + 1, 2))

    # 添加统计说明和网格
    plt.figtext(0.5, 0.01, ', '.join(stats_text), ha='center', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # 预留底部文本空间
    plt.savefig('image/ead_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()


# 示例数据
if __name__ == '__main__':
    # 1. 模型指标展示图
    current_model = {
        'sMRI': {'MAE': (2.95, 0.04), 'RMSE': (3.82, 0.09), 'PCC': (0.8450, 0.0062)},
        'sMRI+DTI': {'MAE': (2.58, 0.06), 'RMSE': (3.51, 0.10), 'PCC': (0.8750, 0.0075)}
    }
    plot_model_metrics(current_model)

    # 2. 年龄预测散点图
    true_ages = np.random.randint(46, 81, 1000)
    pred_ages = true_ages + np.random.normal(0, 2.5, 1000)
    plot_age_scatter(true_ages, pred_ages)

    # 3. 超参数敏感性分析
    heads = [1, 2, 4, 8, 16]
    mae_values = [(3.12, 0.15), (3.01, 0.12), (2.71, 0.07), (2.73, 0.08), (2.85, 0.10)]
    plot_hyperparameter_sensitivity(heads, mae_values)

    # 4. EAD分布箱线图
    ead_nc = np.random.normal(-0.02, 3.29, 43)
    ead_mci = np.random.normal(2.99, 6.86, 59)
    ead_ad = np.random.normal(5.12, 6.17, 49)
    plot_ead_boxplot([ead_nc, ead_mci, ead_ad])
