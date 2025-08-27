import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'
import torch
from torch.utils.data import DataLoader
import Data
import utils
import ConvNet
import logging
import numpy as np
import shutil
import CodeBook
from ConvNet import Feature_Extraction
from CodeBook import CodeBook
import torch.nn as nn
from Normative_model import NormativeModel



logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

def BrainNetwork_single_modal(modality):
    # experiment settings
    model_path = './trained/CAE'
    data_path = './data'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # data preparation
    kwargs = {'num_workers': 4, 'pin_memory': True} if torch.cuda.is_available() else {}
    dataLoader = DataLoader(Data.Brain_image(data_path, modality), batch_size=1, shuffle=False, **kwargs)

    # network construction
    net = ConvNet.Feature_Extraction(nChannels=16)

    # move the network to GPU/CPU
    net = torch.nn.DataParallel(net)
    net = net.to(device)

    # get trained model
    save_model = torch.load(os.path.join(model_path, 'model_' + modality + '_CAE.pth'))
    model_dict = net.state_dict()
    state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
    model_dict.update(state_dict)
    net.load_state_dict(model_dict)

    # load ROI template
    template_s = np.load('./template/aal90_template_20x24x20.npy')
    template_m = np.load('./template/aal90_template_40x48x40.npy')

    # 加载预计算的脑区中心和模板尺寸
    aal_centers = np.load('./template/aal90_centers.npy')
    aal_template = np.load('./template/aal90_original_template.npy')
    aal_shape = aal_template.shape  # 原始AAL模板尺寸 (W, H, D)

    # define file paths
    node_path = './brain_network/raw/' + modality + '/node_feature'
    adjacency_path = node_path.replace('node_feature', 'adjacency_matrix')
    age_path = node_path.replace('node_feature', 'age')

    # reset folders
    shutil.rmtree(node_path)
    os.mkdir(node_path)
    shutil.rmtree(adjacency_path)
    os.mkdir(adjacency_path)
    shutil.rmtree(age_path)
    os.mkdir(age_path)

    # brain network construction
    net.eval()
    for batch_idx, (image, label, name) in enumerate(dataLoader):
        image = image.to(device)

        # obtain feature maps from network
        with torch.no_grad():
            feature_map_s, feature_map_m = net(image)

        feature_map_s = feature_map_s.cpu().detach().numpy().squeeze()
        feature_map_m = feature_map_m.cpu().detach().numpy().squeeze()

        # 生成距离权重（根据特征图尺寸）
        feat_shape = feature_map_s.shape[1:]  #特征图尺寸 (Wp, Hp, Dp)
        distance_weights = utils.generate_distance_weights(aal_centers, aal_shape, feat_shape)

        # get ROI feature as node features
        roi_feature = utils.get_roi_feature(feature_map_s, feature_map_m, template_s, template_m)
        np.save(os.path.join(node_path, name[0]), roi_feature)

        # get adjacency matrix
        distance_matrix = np.load('./template/aal90_distance_matrix.npy')
        adjacency_matrix = utils.get_adjacency_matrix(roi_feature, distance_matrix, k_num=8)
        np.save(os.path.join(adjacency_path, name[0]), adjacency_matrix)

        # get subject age
        np.save(os.path.join(age_path, name[0]), label[0])

    logging.info('Brain network construction of {} modality is completed.'.format(modality))


def BrainNetwork_multi_modal():
    # define file paths
    mri_path = './brain_network/raw/MRI'
    dti_path = './brain_network/raw/DTI'
    fusion_path = './brain_network/raw/Fusion'

    mri_node_path = os.path.join(mri_path, 'node_feature')
    dti_node_path = os.path.join(dti_path, 'node_feature')
    fusion_node_path = os.path.join(fusion_path, 'node_feature')

    mri_adjacency_path = os.path.join(mri_path, 'adjacency_matrix')
    dti_adjacency_path = os.path.join(dti_path, 'adjacency_matrix')
    fusion_adjacency_path = os.path.join(fusion_path, 'adjacency_matrix')

    mri_age_path = os.path.join(mri_path, 'age')
    dti_age_path = os.path.join(dti_path, 'age')
    fusion_age_path = os.path.join(fusion_path, 'age')

    # reset folders
    shutil.rmtree(fusion_node_path)
    os.mkdir(fusion_node_path)
    shutil.rmtree(fusion_adjacency_path)
    os.mkdir(fusion_adjacency_path)
    shutil.rmtree(fusion_age_path)
    os.mkdir(fusion_age_path)

    # combine node features
    sub_dir = os.listdir(mri_node_path)
    for name in sub_dir:
        mri_node_feature = np.load(os.path.join(mri_node_path, name))
        dti_node_feature = np.load(os.path.join(dti_node_path, name))
        fusion_node_feature = np.concatenate((mri_node_feature, dti_node_feature), axis=0)
        np.save(os.path.join(fusion_node_path, name), fusion_node_feature)

    # combine adjacency matrix
    sub_dir = os.listdir(mri_adjacency_path)
    for name in sub_dir:
        mri_adj_matrix = np.load(os.path.join(mri_adjacency_path, name))
        dti_adj_matrix = np.load(os.path.join(dti_adjacency_path, name))
        fusion_adj_matrix = utils.combine_modality_matrix(mri_adj_matrix, dti_adj_matrix, k_num=8)
        np.save(os.path.join(fusion_adjacency_path, name), fusion_adj_matrix)

    # get subject age
    sub_dir = os.listdir(mri_age_path)
    for name in sub_dir:
        shutil.copy(os.path.join(dti_age_path, name), os.path.join(fusion_age_path, name))

    logging.info('Multimodal brain network construction is completed.')

def extract_brain_features(mri_data_path, save_path, sigma=1.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 加载CAE和CodeBook
    cae = Feature_Extraction(nChannels=16).to(device)
    cae.load_state_dict(torch.load('./trained/CAE/model_MRI_CAE.pth'))
    cae.eval()

    # 投影层：将128维脑区特征降至code_dim（与CodeBook匹配）
    projection = nn.Linear(128, 8).to(device)  # 论文中code_dim=8
    codebook = CodeBook(code_size=8192, code_dim=8).to(device)
    codebook.load_state_dict(torch.load('./trained/CodeBook/codebook.pth'))
    codebook.eval()

    # 2. 加载脑区中心和距离权重
    region_centers = utils.load_brain_region_centers('./template/aal90_centers.npy')
    feature_shape = (6, 7, 6)  # 特征图尺寸
    spatial_weights = utils.calculate_spatial_weights(feature_shape, region_centers, sigma=sigma)
    spatial_weights = torch.tensor(spatial_weights, device=device)

    # 3. 处理每个被试数据
    for subject_id in os.listdir(mri_data_path):
        if not subject_id.endswith('.npy'):
            continue

        # 加载MRI并提取特征图
        mri_data = np.load(os.path.join(mri_data_path, subject_id))
        mri_tensor = torch.tensor(mri_data, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            feature_map = cae.extract_features(mri_tensor)  # (1, 128, 6, 7, 6)

        # 4. 距离权重聚合脑区特征 → (1, 90, 128)
        region_features = utils.align_feature_to_region(feature_map, spatial_weights)  # 你的距离权重聚合逻辑

        # 5. CodeBook量化：128维 → 8维（通过投影层适配码本维度）
        region_features = projection(region_features)  # (1, 90, 8)
        quantized_features, _, indices = codebook(region_features)  # 量化特征

        # 6. 保存量化后的特征（用于后续图Transformer）
        save_file = os.path.join(save_path, f'{subject_id[:-4]}_quantized.npy')
        np.save(save_file, quantized_features.cpu().numpy())

    print(f"量化特征提取完成，保存至{save_path}")

if __name__ == '__main__':
    # brain network construction for MRI
    BrainNetwork_single_modal(modality='MRI')

    # brain network construction for DTI
    BrainNetwork_single_modal(modality='DTI')

    # multimodal brain network construction
    BrainNetwork_multi_modal()
