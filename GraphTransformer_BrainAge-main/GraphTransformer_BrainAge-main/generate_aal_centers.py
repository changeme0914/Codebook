import os
import numpy as np
from nilearn import datasets, image

# 创建保存目录（如果不存在）
os.makedirs('./template', exist_ok=True)

# 下载AAL模板（SPM12版本，包含90个脑区）
aal = datasets.fetch_atlas_aal(version='SPM12', data_dir=None)
print(f"AAL模板下载完成，保存路径：{aal.maps}")

# 加载AAL模板的原始图像数据（获取完整3D数组）
# 注：aal.maps是模板的nii文件路径，通过nilearn的image.load_img读取
aal_img = image.load_img(aal.maps)
aal_data = aal_img.get_fdata()  # 转换为numpy数组，形状为 (W, H, D)
print(f"原始AAL模板尺寸：{aal_data.shape}")

# 保存原始模板数据（供后续获取尺寸等操作使用）
original_template_save_path = './template/aal90_original_template.npy'
np.save(original_template_save_path, aal_data)
print(f"原始AAL模板已保存至：{original_template_save_path}")

# 计算每个脑区的质心坐标（x, y, z）
from nilearn import plotting
coords = plotting.find_parcellation_cut_coords(labels_img=aal.maps)
print(f"共计算{len(coords)}个脑区的中心坐标")

# AAL90模板对应前90个脑区（过滤可能的额外标签）
aal90_centers = coords[:90]
print(f"筛选出90个脑区的坐标，形状：{aal90_centers.shape}")

# 保存脑区中心坐标
centers_save_path = './template/aal90_centers.npy'
np.save(centers_save_path, aal90_centers)
print(f"脑区中心坐标已保存至：{centers_save_path}")