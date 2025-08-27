import numpy as np
import heapq
import torch
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity


def generate_distance_weights(aal_centers, aal_shape, feat_shape):
    """
    生成距离权重矩阵（替代原距离图）：每个特征图位置到90个脑区中心的距离权重
    aal_centers: [90, 3]（预计算的脑区中心坐标，来自generate_aal_centers.py）
    aal_shape: (W, H, D)（原始AAL模板尺寸）
    feat_shape: (W', H', D')（特征图尺寸）
    return: 距离权重 [90, W', H', D']，值越大表示距离越近（权重越高）
    """
    num_rois = 90
    W, H, D = aal_shape  # 原始AAL模板尺寸
    Wp, Hp, Dp = feat_shape  # 特征图尺寸 e.g., 6,7,6

    # 生成特征图空间的网格坐标（映射到原始模板空间）
    # 计算坐标映射比例（特征图→原始模板）
    scale_w = W / Wp
    scale_h = H / Hp
    scale_d = D / Dp
    # 特征图网格坐标 (Wp, Hp, Dp, 3)，每个点对应原始空间坐标
    w_grid = np.linspace(0, Wp - 1, Wp) * scale_w
    h_grid = np.linspace(0, Hp - 1, Hp) * scale_h
    d_grid = np.linspace(0, Dp - 1, Dp) * scale_d
    grid_w, grid_h, grid_d = np.meshgrid(w_grid, h_grid, d_grid, indexing='ij')
    grid = np.stack([grid_w, grid_h, grid_d], axis=-1)  # [Wp, Hp, Dp, 3]

    # 计算每个脑区的距离权重（距离越近权重越高）
    distance_weights = []
    for roi in range(num_rois):
        cx, cy, cz = aal_centers[roi]  # 使用预计算的脑区中心（原始坐标）
        # 计算特征图每个位置到当前脑区中心的欧氏距离
        dist = np.sqrt(
            (grid[..., 0] - cx) ** 2 +
            (grid[..., 1] - cy) ** 2 +
            (grid[..., 2] - cz) ** 2
        )  # [Wp, Hp, Dp]
        # 距离→权重转换（抑制远距，增强近距）
        weight = np.exp(-dist / (2 * (np.mean(dist) + 1e-6)))  # 高斯核加权
        weight = weight / (np.sum(weight) + 1e-6)  # 归一化（每个脑区权重和为1）
        distance_weights.append(weight)

    return np.stack(distance_weights, axis=0)


# 保留原NT-Xent损失
def nt_xent_loss(feature_vectors, temperature=0.1):
    """
    feature_vectors: [B, C, 90]（C为特征通道数，90为脑区）
    约束同一脑区的特征在不同样本中相似，不同脑区可区分
    """
    B, C, N = feature_vectors.shape  # N=90
    # 展平为 [B*N, C]
    feat = feature_vectors.permute(0, 2, 1).reshape(-1, C)  # [B*90, C]
    # 计算相似度矩阵
    sim_matrix = torch.matmul(feat, feat.T) / temperature  # [B*90, B*90]

    # 正样本掩码：同一脑区的不同样本
    mask = torch.eye(B, dtype=torch.bool, device=feat.device).repeat(N, N)
    mask = mask.fill_diagonal_(False)  # 排除自身

    logits = sim_matrix[mask].reshape(B * N, -1)
    labels = torch.arange(B * N, device=feat.device)
    return F.cross_entropy(logits, labels)


def get_roi_feature(feature_map_s, feature_map_m, template_s, template_m):
    roi_feature = list()
    # special ROIs are small brain regions that may be ignored on the downsampled template
    special_ROI = [21, 22, 35, 36, 41, 42, 75, 76, 79, 80]

    # 90 ROIs
    for i in range(1, 91):
        # feature aggregation at different scales
        if i not in special_ROI:
            roi_template = (template_s == i).astype(np.uint8)[np.newaxis, :, :, :]
            feature = np.sum(roi_template * feature_map_s, axis=(1, 2, 3)) / np.sum(roi_template)
            roi_feature.append(feature)
        else:
            roi_template = (template_m == i).astype(np.uint8)[np.newaxis, :, :, :]
            feature = np.sum(roi_template * feature_map_m, axis=(1, 2, 3)) / np.sum(roi_template)
            roi_feature.append(np.concatenate((feature, feature), axis=0))

    roi_feature = np.array(roi_feature)
    return roi_feature


def get_adjacency_matrix(roi_feature, distance_matrix, k_num):
    # calculate feature similarity as feature matrix
    feature_matrix = cosine_similarity(roi_feature)

    # get sparse and binary matrix
    feature_matrix = get_binary_matrix(feature_matrix, k_num)
    distance_matrix = get_binary_matrix(-1 * distance_matrix, k_num)

    # combine feature and distance matrix
    adjacency_matrix = combine_connection_matrix(distance_matrix, feature_matrix)

    return adjacency_matrix


def get_binary_matrix(connection_matrix, k_num):
    roi_num = connection_matrix.shape[0]

    # get sparse and binary connections
    for i in range(roi_num):
        node_connection = connection_matrix[i, :]
        # choose the k closest positions but exclude the node itself
        position = heapq.nlargest(k_num + 1, range(len(node_connection)), node_connection.__getitem__)
        sparse_connection = np.zeros(roi_num, dtype=np.uint8)
        for j in range(k_num + 1):
            sparse_connection[position[j]] = 1
        sparse_connection[i] = 0
        connection_matrix[i, :] = sparse_connection

    # complete connection matrix
    for i in range(roi_num):
        for j in range(roi_num):
            if connection_matrix[i, j] == 1:
                connection_matrix[j, i] = 1

    return connection_matrix


def combine_connection_matrix(distance_matrix, feature_matrix):
    roi_num = distance_matrix.shape[0]

    # combine connections of two matrices
    for i in range(roi_num):
        for j in range(roi_num):
            if feature_matrix[i, j] == 1:
                distance_matrix[i, j] = 1

    return distance_matrix


def combine_modality_matrix(mri_matrix, dti_matrix, k_num):
    # initialize fusion matrix
    roi_num = mri_matrix.shape[0]
    fusion_matrix = np.zeros((roi_num * 2, roi_num * 2), dtype=np.uint8)
    fusion_matrix[0:roi_num, 0:roi_num] = mri_matrix
    fusion_matrix[roi_num:2 * roi_num, roi_num:2 * roi_num] = dti_matrix

    # calculate similarity as modality connections
    connection_matrix = cosine_similarity(mri_matrix, dti_matrix)

    # get sparse and binary connections
    for i in range(roi_num):
        node_connection = connection_matrix[i, :]
        # choose the k closest positions
        position = heapq.nlargest(k_num, range(len(node_connection)), node_connection.__getitem__)
        sparse_connection = np.zeros(roi_num, dtype=np.uint8)
        for j in range(k_num):
            sparse_connection[position[j]] = 1
        connection_matrix[i, :] = sparse_connection

    # complete fusion matrix
    fusion_matrix[0:roi_num, roi_num:2 * roi_num] = connection_matrix
    for i in range(roi_num):
        for j in range(roi_num, 2 * roi_num):
            if fusion_matrix[i, j] == 1:
                fusion_matrix[j, i] = 1

    return fusion_matrix


def get_edge(adjacency_matrix):
    edge = list()
    roi_num = adjacency_matrix.shape[0]

    # save edge by [Source Node, Target Node] from adjacency matrix
    for i in range(roi_num):
        for j in range(roi_num):
            if adjacency_matrix[i, j] == 1:
                edge.append(np.array([i, j]))

    # transpose edge list for graph construction
    edge = np.swapaxes(np.array(edge), axis1=0, axis2=1)

    return edge